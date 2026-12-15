"""Unit tests for Phase 4 Ticket L4.1: latent_pool.LatentMemoryPool."""

import copy
import os
import subprocess
import sys

import pytest
import torch
from peft import LoraConfig, PeftModel, TaskType
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import latent_bridge  # noqa: E402
import latent_pool  # noqa: E402
from latent_pool import (  # noqa: E402
    LatentMemoryPool,
    _move_memory,
    recommended_hot_gpu_slots,
)


VOCAB_SIZE = 256


def _make_tiny_qwen3(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        initializer_range=0.1,
        tie_word_embeddings=False,
    )
    return (
        Qwen3ForCausalLM._from_config(copy.deepcopy(cfg), attn_implementation="sdpa")
        .to("cpu", torch.float32)
        .eval()
    )


@pytest.fixture
def tiny_model():
    return _make_tiny_qwen3(seed=0)


# ---------------------------------------------------------------------------
# 1. Lazy import: zero top-level torch / latent.kv overhead
# ---------------------------------------------------------------------------


def test_lazy_import_no_torch_or_kv_at_import():
    pool = LatentMemoryPool()
    assert len(pool) == 0

    code = (
        "import sys; "
        "sys.path.insert(0, %r); "
        "import latent_pool; "
        "assert 'torch' not in sys.modules, 'torch imported at module load'; "
        "assert 'latent.kv' not in sys.modules, 'latent.kv imported at module load'; "
        "p = latent_pool.LatentMemoryPool(); "
        "assert len(p) == 0 and not p.has('x') and not p.release('x')"
    ) % ROOT
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Basic pool operations, overwrite, release, release_children, clear
# ---------------------------------------------------------------------------


def test_put_has_len_overwrite_release_and_clear(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=1024, offload_to_cpu=True)

    # Empty / None puts are no-ops
    pool.put("empty-none", None)
    assert len(pool) == 0
    assert not pool.has("empty-none")

    empty_mem = kv.Memory(kv.build_cache([]), torch.zeros(0, dtype=torch.long), 0)
    pool.put("empty-zero", empty_mem)
    assert len(pool) == 0
    assert pool.stats()["puts"] == 0

    m1, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long))
    m2, _, _ = kv.run(tiny_model, torch.tensor([[7, 8, 9, 10]], dtype=torch.long))

    pool.put("t1", m1, parent_id="p1")
    # Pool stores an independent copy so caller's m1 is not aliased
    assert m1.cache is not None
    assert pool.has("t1")
    assert len(pool) == 1
    st = pool.stats()
    assert st["entries"] == 1
    assert st["cpu_slots"] == 6
    assert st["gpu_slots"] == 0
    assert st["peak_cpu_slots"] == 6
    assert st["puts"] == 1

    pool.put("t2", m2, parent_id="p1")
    assert len(pool) == 2
    assert pool.stats()["cpu_slots"] == 10
    assert pool.stats()["peak_cpu_slots"] == 10

    # Overwrite t1 with a 9-slot memory: old 6 slots must be released first (no double-count)
    # and caller's original m1 must remain intact (no aliasing)
    m1_new, _, _ = kv.run(tiny_model, torch.arange(10, 19, dtype=torch.long)[None])
    pool.put("t1", m1_new, parent_id="p1")
    assert m1.cache is not None
    assert len(pool) == 2
    st = pool.stats()
    assert st["cpu_slots"] == 13  # 9 + 4
    assert st["peak_cpu_slots"] == 13
    assert st["puts"] == 3
    assert st["releases"] == 1

    # release() removes entry and decrements slot counts
    assert pool.release("t2") is True
    assert pool.release("t2") is False
    assert not pool.has("t2")
    assert len(pool) == 1
    assert pool.stats()["cpu_slots"] == 9
    assert pool.stats()["releases"] == 2

    # clear() releases everything and resets slot counters
    cleared = pool.clear()
    assert cleared == 1
    st = pool.stats()
    assert len(pool) == 0
    assert st["entries"] == 0
    assert st["gpu_slots"] == 0
    assert st["cpu_slots"] == 0


def _simulate_gpu_caches(monkeypatch, kv, mems):
    """Simulate CUDA-resident KV caches on CPU so GPU-watermark/offload paths execute on CPU."""
    import weakref

    sim_caches = weakref.WeakSet(m.cache for m in mems if m.cache is not None)
    fake_cuda = torch.device("cuda", 0)
    orig_cache_layers = kv.cache_layers
    orig_move = latent_pool._move_memory

    class _FakeDevTensor:
        def __init__(self, tensor, dev):
            self._t = tensor
            self.device = dev

        def detach(self):
            return self._t.detach()

        def to(self, *args, **kwargs):
            if args and isinstance(args[0], (torch.device, str)) and str(args[0]).startswith("cuda"):
                args = (torch.device("cpu"),) + args[1:]
            return self._t.to(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._t, name)

    def patched_cache_layers(cache):
        layers = orig_cache_layers(cache)
        if cache in sim_caches:
            return [(_FakeDevTensor(k, fake_cuda), _FakeDevTensor(v, fake_cuda)) for k, v in layers]
        return layers

    def patched_move(mem, layer_devices, pos_device):
        cpu_devs = [torch.device("cpu")] * len(layer_devices)
        return orig_move(mem, cpu_devs, torch.device("cpu"))

    monkeypatch.setattr(kv, "cache_layers", patched_cache_layers)
    monkeypatch.setattr(latent_pool, "_move_memory", patched_move)


def test_offload_to_cpu_false_auto_offloads_over_budget(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=8, offload_to_cpu=False)

    m1, _, _ = kv.run(tiny_model, torch.arange(1, 7, dtype=torch.long)[None])  # 6 slots <= 8
    m2, _, _ = kv.run(tiny_model, torch.arange(7, 13, dtype=torch.long)[None])  # +6 > 8
    _simulate_gpu_caches(monkeypatch, kv, [m1, m2])

    pool.put("t1", m1, parent_id="p1")
    st1 = pool.stats()
    assert st1["gpu_slots"] == 6
    assert st1["cpu_slots"] == 0

    pool.put("t2", m2, parent_id="p1")
    st2 = pool.stats()
    assert st2["gpu_slots"] == 6
    assert st2["cpu_slots"] == 6

    pool.clear()
    assert pool.stats()["gpu_slots"] == 0
    assert pool.stats()["cpu_slots"] == 0


# ---------------------------------------------------------------------------
# 3. 3-child fan-in (A1 + A2 + A3 -> B) and non-mutation of pool entries
# ---------------------------------------------------------------------------


def test_three_child_fan_in_matches_manual_join_and_non_mutating(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)

    ids1 = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)
    ids2 = torch.tensor([[71, 72, 73, 74, 75, 76, 77]], dtype=torch.long)
    ids3 = torch.tensor([[81, 82, 83, 84, 85]], dtype=torch.long)
    reader_ids = torch.tensor([[90, 91, 92, 93]], dtype=torch.long)

    a1, _, _ = kv.run(tiny_model, ids1)
    a2, _, _ = kv.run(tiny_model, ids2)
    a3, _, _ = kv.run(tiny_model, ids3)
    expected_slots = a1.slots + a2.slots + a3.slots

    manual_joined = kv.join(tiny_model, kv.join(tiny_model, a1, a2), a3)
    _, manual_logits, _ = kv.run(tiny_model, reader_ids, manual_joined)

    pool.put("t1", a1, parent_id="root")
    pool.put("t2", a2, parent_id="root")
    pool.put("t3", a3, parent_id="root")

    joined = pool.get_joined(
        tiny_model, ["t1", "t2", "t3"], reader_ids, max_slots_per_child=256
    )
    assert joined is not None
    assert joined.slots == expected_slots
    st = pool.stats()
    assert st["joins_performed"] == 2
    assert st["compressions_performed"] == 0
    assert st["peak_gpu_slots"] >= expected_slots

    _, joined_logits, _ = kv.run(tiny_model, reader_ids, joined)
    max_kl = float(kv.kl(manual_logits, joined_logits).max())
    top1 = float((manual_logits.argmax(-1) == joined_logits.argmax(-1)).float().mean())
    assert max_kl < 1e-4
    assert top1 == 1.0

    # Calling get_joined a second time returns identical slots and logits (pool entries unmutated)
    joined_2 = pool.get_joined(
        tiny_model, ["t1", "t2", "t3"], reader_ids.tolist()[0], max_slots_per_child=256
    )
    assert joined_2 is not None
    assert joined_2.slots == expected_slots
    _, joined_logits_2, _ = kv.run(tiny_model, reader_ids, joined_2)
    assert torch.allclose(joined_logits, joined_logits_2, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Compression path (reader_scores, empty reader_ids, OOM fallback, adapter off)
# ---------------------------------------------------------------------------


def test_compression_path_with_reader_scores(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)

    c1, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 30), dtype=torch.long))
    c2, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 30), dtype=torch.long))
    reader_ids = [5, 10, 15, 20]

    pool.put("c1", c1, parent_id="p")
    pool.put("c2", c2, parent_id="p")

    joined = pool.get_joined(
        tiny_model, ["c1", "c2"], reader_ids, max_slots_per_child=12, pool_window=2
    )
    assert joined is not None
    st = pool.stats()
    assert st["compressions_performed"] == 2
    assert st["joins_performed"] == 1
    assert st["oom_fallbacks"] == 0
    assert joined.slots <= 24

    _, lg, _ = kv.run(tiny_model, torch.tensor([reader_ids], dtype=torch.long), joined)
    assert torch.isfinite(lg).all()


def test_compression_empty_reader_ids_and_oom_fallback(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)

    c1, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 20), dtype=torch.long))
    c2, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 20), dtype=torch.long))
    pool.put("c1", c1)
    pool.put("c2", c2)

    # Empty reader_ids skips reader_scores and falls back to pick_last cleanly
    score_calls = []
    orig_reader_scores = kv.reader_scores
    monkeypatch.setattr(
        kv,
        "reader_scores",
        lambda *a, **kw: (score_calls.append(1) or orig_reader_scores(*a, **kw)),
    )
    joined_empty = pool.get_joined(
        tiny_model, ["c1", "c2"], [], max_slots_per_child=10
    )
    assert joined_empty is not None
    assert joined_empty.slots <= 20
    assert len(score_calls) == 0
    assert pool.stats()["compressions_performed"] == 2
    assert pool.stats()["oom_fallbacks"] == 0

    # OOM during reader_scores triggers pick_last fallback and increments oom_fallbacks
    def raise_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(kv, "reader_scores", raise_oom)
    joined_oom = pool.get_joined(
        tiny_model, ["c1"], [1, 2, 3], max_slots_per_child=10
    )
    assert joined_oom is not None
    assert joined_oom.slots <= 10
    assert pool.stats()["oom_fallbacks"] == 1
    assert pool.stats()["compressions_performed"] == 3


def test_compression_runs_with_peft_adapter_disabled():
    kv = latent_bridge._kv()
    base = _make_tiny_qwen3(seed=2)
    peft_model = PeftModel(
        base,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
        ),
    ).eval()

    adapter_states = []
    orig_disable = peft_model.disable_adapter
    orig_forward = peft_model.forward
    inside_off = {"val": False}

    import contextlib

    @contextlib.contextmanager
    def spy_disable():
        prev = inside_off["val"]
        inside_off["val"] = True
        try:
            with orig_disable():
                yield
        finally:
            inside_off["val"] = prev

    def spy_forward(*args, **kwargs):
        adapter_states.append(inside_off["val"])
        return orig_forward(*args, **kwargs)

    peft_model.disable_adapter = spy_disable
    peft_model.forward = spy_forward

    pool = LatentMemoryPool(offload_to_cpu=True)
    m1, _, _ = kv.run(peft_model, torch.randint(0, VOCAB_SIZE, (1, 24), dtype=torch.long))
    adapter_states.clear()
    pool.put("t1", m1)
    joined = pool.get_joined(peft_model, ["t1"], [1, 2, 3], max_slots_per_child=10)
    assert joined is not None and joined.slots <= 10
    assert adapter_states and all(off is True for off in adapter_states)


# ---------------------------------------------------------------------------
# 5. Empty / missing / deduplicated task_ids & exception safety
# ---------------------------------------------------------------------------


def test_empty_missing_and_deduplicated_task_ids(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(offload_to_cpu=True)

    assert pool.get_joined(tiny_model, [], [1, 2]) is None
    assert pool.get_joined(tiny_model, ["missing-1", "missing-2"], [1, 2]) is None

    m1, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
    pool.put("t1", m1)

    joined = pool.get_joined(tiny_model, ["missing", "t1", "t1"], [6, 7])
    assert joined is not None
    assert joined.slots == 5
    assert pool.stats()["joins_performed"] == 0


def test_get_joined_exception_safety(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(offload_to_cpu=True)

    m1, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
    m2, _, _ = kv.run(tiny_model, torch.tensor([[6, 7, 8, 9, 10]], dtype=torch.long))
    pool.put("t1", m1)
    pool.put("t2", m2)

    freed = []
    orig_free = latent_bridge.AgentMemoryBridge.free

    def spy_free(mem, **kwargs):
        if mem is not None:
            freed.append(mem)
        return orig_free(mem, **kwargs)

    monkeypatch.setattr(latent_bridge.AgentMemoryBridge, "free", staticmethod(spy_free))
    monkeypatch.setattr(kv, "join_many", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        pool.get_joined(tiny_model, ["t1", "t2"], [1, 2])

    # Both intermediate child memories were freed, and pool entries remain intact
    assert len(freed) == 2
    assert pool.has("t1") and pool.has("t2")


# ---------------------------------------------------------------------------
# 6. Multi-device restore logic (layer_devices + pos_device preservation)
# ---------------------------------------------------------------------------


def test_multidevice_layer_devices_and_pos_device_preservation(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(offload_to_cpu=True)

    m1, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
    m2, _, _ = kv.run(tiny_model, torch.tensor([[6, 7, 8, 9, 10]], dtype=torch.long))
    pool.put("t1", m1, parent_id="p")
    pool.put("t2", m2, parent_id="p")

    # Simulate entries originally captured from multi-GPU device_map="auto"
    fake_dev0 = torch.device("cuda", 0)
    fake_dev1 = torch.device("cuda", 1)
    pool._entries["t1"].layer_devices = [fake_dev0, fake_dev1]
    pool._entries["t1"].pos_device = fake_dev0
    pool._entries["t2"].layer_devices = [fake_dev0, fake_dev1]
    pool._entries["t2"].pos_device = fake_dev0

    recorded_moves = []
    orig_move = latent_pool._move_memory

    def spy_move(mem, layer_devices, pos_device):
        recorded_moves.append((list(layer_devices), pos_device))
        # Map simulated cuda devices back to cpu so tiny_model can still run kv.join on CPU
        cpu_devs = [torch.device("cpu")] * len(layer_devices)
        return orig_move(mem, cpu_devs, torch.device("cpu"))

    monkeypatch.setattr(latent_pool, "_move_memory", spy_move)

    joined = pool.get_joined(tiny_model, ["t1", "t2"], [11, 12])
    assert joined is not None
    assert joined.slots == 10
    assert recorded_moves == [
        ([fake_dev0, fake_dev1], fake_dev0),
        ([fake_dev0, fake_dev1], fake_dev0),
    ]

    # Also test _move_memory directly on a 2-layer Memory with distinct target specs
    m_direct, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    calls = []
    orig_tensor_to = torch.Tensor.to

    def spy_to(self, *args, **kwargs):
        if args:
            calls.append(args[0])
        return orig_tensor_to(self, torch.device("cpu"), copy=kwargs.get("copy", False))

    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    moved = _move_memory(m_direct, ["cuda:0", "cuda:1"], "cuda:0")
    assert moved.slots == 3
    # 2 layers * (k, v) + pos = 5 .to() calls in exact layer order
    assert calls == ["cuda:0", "cuda:0", "cuda:1", "cuda:1", "cuda:0"]


# ---------------------------------------------------------------------------
# 7. release_children(parent_id) isolation
# ---------------------------------------------------------------------------


def test_release_children_only_releases_target_parent(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(offload_to_cpu=True)

    for tid, pid, length in [
        ("a1", "parent-A", 5),
        ("a2", "parent-A", 7),
        ("b1", "parent-B", 6),
        ("orphan", None, 4),
    ]:
        mem, _, _ = kv.run(tiny_model, torch.arange(1, length + 1, dtype=torch.long)[None])
        pool.put(tid, mem, parent_id=pid)

    assert len(pool) == 4
    assert pool.stats()["cpu_slots"] == 22

    released = pool.release_children("parent-A")
    assert released == 2
    assert not pool.has("a1")
    assert not pool.has("a2")
    assert pool.has("b1")
    assert pool.has("orphan")
    assert len(pool) == 2
    assert pool.stats()["cpu_slots"] == 10

    # Releasing again or for unknown parent returns 0
    assert pool.release_children("parent-A") == 0
    assert pool.release_children("nonexistent") == 0


# ---------------------------------------------------------------------------
# 8. hot_gpu_slots watermark retention, FIFO eviction & mixed join
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offload_to_cpu", [True, False])
def test_hot_gpu_slots_fifo_eviction_and_mixed_join(monkeypatch, tiny_model, offload_to_cpu):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(
        max_total_slots=4096,
        offload_to_cpu=offload_to_cpu,
        hot_gpu_slots=12,
    )

    m1, _, _ = kv.run(tiny_model, torch.arange(1, 7, dtype=torch.long)[None])  # 6 slots
    m2, _, _ = kv.run(tiny_model, torch.arange(7, 13, dtype=torch.long)[None])  # 6 slots
    m3, _, _ = kv.run(tiny_model, torch.arange(13, 19, dtype=torch.long)[None])  # 6 slots
    m_big, _, _ = kv.run(tiny_model, torch.arange(20, 35, dtype=torch.long)[None])  # 15 > 12
    _simulate_gpu_caches(monkeypatch, kv, [m1, m2, m3, m_big])

    pool.put("t1", m1, parent_id="p1")
    pool.put("t2", m2, parent_id="p1")
    assert pool.stats()["gpu_slots"] == 12
    assert pool.stats()["cpu_slots"] == 0
    assert pool._entries["t1"].on_cpu is False
    assert pool._entries["t2"].on_cpu is False

    # Adding t3 (6 slots) exceeds hot_gpu_slots=12 -> oldest GPU entry (t1) evicted FIFO
    pool.put("t3", m3, parent_id="p1")
    st = pool.stats()
    assert st["gpu_slots"] == 12
    assert st["gpu_slots"] <= 12
    assert st["cpu_slots"] == 6
    assert list(pool._entries.keys()) == ["t1", "t2", "t3"]
    assert pool._entries["t1"].on_cpu is True
    assert pool._entries["t2"].on_cpu is False
    assert pool._entries["t3"].on_cpu is False

    # Single entry > hot_gpu_slots offloads directly to CPU without evicting t2/t3
    pool.put("t_big", m_big, parent_id="p1")
    st = pool.stats()
    assert st["gpu_slots"] == 12
    assert st["cpu_slots"] == 21  # 6 + 15
    assert pool._entries["t_big"].on_cpu is True
    assert pool._entries["t2"].on_cpu is False
    assert pool._entries["t3"].on_cpu is False

    # Joining mixed CPU-evicted (t1) + GPU-resident (t2, t3) children succeeds seamlessly
    reader_ids = torch.tensor([[90, 91, 92, 93]], dtype=torch.long)
    joined = pool.get_joined(
        tiny_model, ["t1", "t2", "t3"], reader_ids, max_slots_per_child=256
    )
    assert joined is not None
    assert joined.slots == 18
    _, lg, _ = kv.run(tiny_model, reader_ids, joined)
    assert torch.isfinite(lg).all()

    # Release all children -> zero leftover GPU/CPU slots
    released = pool.release_children("p1")
    assert released == 4
    st_after = pool.stats()
    assert st_after["entries"] == 0
    assert st_after["gpu_slots"] == 0
    assert st_after["cpu_slots"] == 0


# ---------------------------------------------------------------------------
# 9. recommended_hot_gpu_slots() env override and CUDA VRAM detection
# ---------------------------------------------------------------------------


def test_recommended_hot_gpu_slots_env_and_vram(monkeypatch):
    monkeypatch.setenv("HIVE_LATENT_HOT_GPU_SLOTS", "8192")
    assert recommended_hot_gpu_slots() == 8192

    monkeypatch.setenv("HIVE_LATENT_HOT_GPU_SLOTS", " 0 ")
    assert recommended_hot_gpu_slots() == 0

    monkeypatch.setenv("HIVE_LATENT_HOT_GPU_SLOTS", "-5")
    with pytest.raises(ValueError, match="HIVE_LATENT_HOT_GPU_SLOTS"):
        recommended_hot_gpu_slots()

    monkeypatch.setenv("HIVE_LATENT_HOT_GPU_SLOTS", "not-an-int")
    with pytest.raises(ValueError):
        recommended_hot_gpu_slots()

    monkeypatch.delenv("HIVE_LATENT_HOT_GPU_SLOTS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert recommended_hot_gpu_slots() == 0

    class _Props:
        def __init__(self, total_memory):
            self.total_memory = total_memory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: _Props(16 * (1024**3))
    )
    assert recommended_hot_gpu_slots() == 0

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: _Props(24 * (1024**3))
    )
    assert recommended_hot_gpu_slots() == 2048

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: _Props(40 * (1024**3))
    )
    assert recommended_hot_gpu_slots() == 4096


# ---------------------------------------------------------------------------
# 10. Single-shot join_many multi-child fan-in & zero slot leak
# ---------------------------------------------------------------------------


def test_single_shot_join_many_fan_in_and_release_children(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True, hot_gpu_slots=16)

    inputs = [
        torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long),
        torch.tensor([[21, 22, 23, 24, 25, 26]], dtype=torch.long),
        torch.tensor([[31, 32, 33, 34, 35, 36, 37]], dtype=torch.long),
        torch.tensor([[41, 42, 43, 44]], dtype=torch.long),
    ]
    mems = [kv.run(tiny_model, ids)[0] for ids in inputs]
    expected_slots = sum(m.slots for m in mems)
    manual_joined = kv.join_many(tiny_model, mems)
    reader_ids = torch.tensor([[95, 96, 97, 98]], dtype=torch.long)
    _, manual_logits, _ = kv.run(tiny_model, reader_ids, manual_joined)

    for idx, m in enumerate(mems, start=1):
        pool.put(f"c{idx}", m, parent_id="parent-X")

    join_many_calls = []
    join_calls = []
    orig_join_many = kv.join_many
    orig_join = kv.join

    def spy_join_many(model, child_list):
        join_many_calls.append(len(child_list))
        return orig_join_many(model, child_list)

    def spy_join(*args, **kwargs):
        join_calls.append(1)
        return orig_join(*args, **kwargs)

    monkeypatch.setattr(kv, "join_many", spy_join_many)
    monkeypatch.setattr(kv, "join", spy_join)

    joined = pool.get_joined(
        tiny_model, ["c1", "c2", "c3", "c4"], reader_ids, max_slots_per_child=256
    )
    assert joined is not None
    assert joined.slots == expected_slots
    assert join_many_calls == [4]
    assert join_calls == []

    _, joined_logits, _ = kv.run(tiny_model, reader_ids, joined)
    assert float(kv.kl(manual_logits, joined_logits).max()) < 1e-4

    assert pool.release_children("parent-X") == 4
    st = pool.stats()
    assert st["entries"] == 0
    assert st["gpu_slots"] == 0
    assert st["cpu_slots"] == 0


# ---------------------------------------------------------------------------
# 11. Tiered OOM recovery inside reader_scores
# ---------------------------------------------------------------------------


def test_tiered_oom_recovery_retries_tail_64_before_pick_last(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)

    c1, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 30), dtype=torch.long))
    pool.put("c1", c1, parent_id="p")

    long_reader = list(range(1, 101))  # 100 > 64 tokens
    observed_lengths = []
    pick_top_calls = []
    pick_last_calls = []

    orig_reader_scores = kv.reader_scores
    orig_pick_top = kv.pick_top
    orig_pick_last = kv.pick_last

    def flaky_reader_scores(model, mem, b_ids):
        observed_lengths.append(int(b_ids.shape[1]))
        if b_ids.shape[1] > 64:
            raise torch.cuda.OutOfMemoryError("OOM on full reader_tensor")
        return orig_reader_scores(model, mem, b_ids)

    def spy_pick_top(*args, **kwargs):
        pick_top_calls.append(1)
        return orig_pick_top(*args, **kwargs)

    def spy_pick_last(*args, **kwargs):
        pick_last_calls.append(1)
        return orig_pick_last(*args, **kwargs)

    monkeypatch.setattr(kv, "reader_scores", flaky_reader_scores)
    monkeypatch.setattr(kv, "pick_top", spy_pick_top)
    monkeypatch.setattr(kv, "pick_last", spy_pick_last)

    joined = pool.get_joined(tiny_model, ["c1"], long_reader, max_slots_per_child=12)
    assert joined is not None
    assert joined.slots <= 12
    assert observed_lengths == [100, 64]
    assert len(pick_top_calls) == 1
    assert len(pick_last_calls) == 0
    assert pool.stats()["oom_retries"] == 1
    assert pool.stats()["oom_fallbacks"] == 0
    assert pool.stats()["compressions_performed"] == 1

    # If retry with [:, -64:] also raises OOM, fall back to pick_last cleanly
    observed_lengths.clear()
    pick_top_calls.clear()
    pick_last_calls.clear()

    def always_oom(model, mem, b_ids):
        observed_lengths.append(int(b_ids.shape[1]))
        raise torch.cuda.OutOfMemoryError("persistent OOM")

    monkeypatch.setattr(kv, "reader_scores", always_oom)
    joined_fallback = pool.get_joined(
        tiny_model, ["c1"], long_reader, max_slots_per_child=12
    )
    assert joined_fallback is not None
    assert joined_fallback.slots <= 12
    assert observed_lengths == [100, 64]
    assert len(pick_top_calls) == 0
    assert len(pick_last_calls) == 1
    assert pool.stats()["oom_retries"] == 2
    assert pool.stats()["oom_fallbacks"] == 1
    assert pool.stats()["compressions_performed"] == 2


def test_tiered_oom_recovery_short_reader_falls_back_to_pick_last(monkeypatch, tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)

    c1, _, _ = kv.run(tiny_model, torch.randint(0, VOCAB_SIZE, (1, 30), dtype=torch.long))
    pool.put("c1", c1)

    short_reader = [1, 2, 3, 4, 5]  # <= 64 tokens
    attempts = {"count": 0}
    orig_reader_scores = kv.reader_scores

    def oom_once(model, mem, b_ids):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise torch.cuda.OutOfMemoryError("transient OOM")
        return orig_reader_scores(model, mem, b_ids)

    monkeypatch.setattr(kv, "reader_scores", oom_once)
    joined = pool.get_joined(tiny_model, ["c1"], short_reader, max_slots_per_child=20)
    assert joined is not None
    assert attempts["count"] == 1
    assert joined.slots == 20
    assert pool.stats()["oom_retries"] == 0
    assert pool.stats()["oom_fallbacks"] == 1
