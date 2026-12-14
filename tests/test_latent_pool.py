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
from latent_pool import LatentMemoryPool, _move_memory  # noqa: E402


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
    # Input GPU/CPU mem was freed on offload
    assert m1.cache is None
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
    m1_new, _, _ = kv.run(tiny_model, torch.arange(10, 19, dtype=torch.long)[None])
    pool.put("t1", m1_new, parent_id="p1")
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


def test_offload_to_cpu_false_auto_offloads_over_budget(tiny_model):
    kv = latent_bridge._kv()
    pool = LatentMemoryPool(max_total_slots=8, offload_to_cpu=False)

    m1, _, _ = kv.run(tiny_model, torch.arange(1, 7, dtype=torch.long)[None])  # 6 slots <= 8
    m2, _, _ = kv.run(tiny_model, torch.arange(7, 13, dtype=torch.long)[None])  # +6 > 8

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

    def spy_free(mem):
        if mem is not None:
            freed.append(mem)
        return orig_free(mem)

    monkeypatch.setattr(latent_bridge.AgentMemoryBridge, "free", staticmethod(spy_free))
    monkeypatch.setattr(kv, "join", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        pool.get_joined(tiny_model, ["t1", "t2"], [1, 2])

    # Both intermediate acc and child_mem were freed, and pool entries remain intact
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
