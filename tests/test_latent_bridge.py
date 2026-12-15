"""Unit tests for Ticket L3.2: latent_bridge.AgentMemoryBridge integration in agent_node.py."""

import contextlib
import copy
import os
import sys

import pytest
import torch
from peft import LoraConfig, PeftModel, TaskType
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent_node  # noqa: E402
import latent_bridge  # noqa: E402
import serving  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import AgentNode  # noqa: E402
from event_queue import Messenger  # noqa: E402


VOCAB_SIZE = 512


class _TinyStubTokenizer:
    """Deterministic char/special-token tokenizer with all IDs strictly < 512."""

    eos_token_id = 510
    unk_token_id = 506

    def __init__(self):
        self._specials = {
            "<|im_start|>": 507,
            "<think>": 508,
            "</think>": 509,
            "<|im_end|>": 510,
            "<|endoftext|>": 511,
        }
        self._vocab = dict(self._specials)
        self._inv = {v: k for k, v in self._vocab.items()}
        chars = ["\n", "\r", "\t"] + [chr(c) for c in range(32, 127)]
        for idx, ch in enumerate(chars):
            self._vocab[ch] = idx
            self._inv[idx] = ch

    def __len__(self):
        return VOCAB_SIZE

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        ordered_specials = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>")
        while i < len(text):
            matched = False
            for sp in ordered_specials:
                if text.startswith(sp, i):
                    ids.append(self._specials[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                tid = self._vocab.get(ch)
                if tid is None:
                    tid = (ord(ch) % 400) + 100
                ids.append(tid)
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        special_ids = set(self._specials.values())
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in special_ids:
                continue
            out.append(self._inv.get(t, ""))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if not enable_thinking:
                parts.append(serving.EMPTY_THINK_TAIL)
            else:
                parts.append("<think>\n")
        rendered = "".join(parts)
        return self.encode(rendered) if tokenize else rendered

    def __call__(self, text, add_special_tokens=True, return_tensors=None, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            class _Batch(dict):
                def to(self, device):
                    return _Batch({k: v.to(device) for k, v in self.items()})
            return _Batch({
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            })
        return {"input_ids": ids}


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
    return Qwen3ForCausalLM._from_config(
        copy.deepcopy(cfg), attn_implementation="sdpa"
    ).to("cpu", torch.float32).eval()


def _make_agent(model, tok, *, role="verifier", task="Check 2 + 2.", agent_id="a-test"):
    node = AgentNode(
        agent_id=agent_id,
        role=role,
        status="running",
        parent_id="root",
        task=task,
        task_id="t-1",
        generation=1,
    )
    return Agent(tokeniser=tok, model=model, message=Messenger(), node=node)


def _snapshot_kv_tensors(mem):
    kv = latent_bridge._kv()
    return [(k.clone(), v.clone()) for k, v in kv.cache_layers(mem.cache)]


def _assert_mem_unchanged(mem, snap_slots, snap_pos, snap_next_pos, snap_tensors):
    assert mem is not None
    assert mem.slots == snap_slots
    assert mem.next_pos == snap_next_pos
    assert torch.equal(mem.pos, snap_pos)
    kv = latent_bridge._kv()
    cur_layers = kv.cache_layers(mem.cache)
    assert len(cur_layers) == len(snap_tensors)
    for (k_cur, v_cur), (k_old, v_old) in zip(cur_layers, snap_tensors):
        assert torch.equal(k_cur, k_old)
        assert torch.equal(v_cur, v_old)


@pytest.fixture
def tok():
    return _TinyStubTokenizer()


@pytest.fixture
def tiny_model():
    return _make_tiny_qwen3(seed=0)


# ---------------------------------------------------------------------------
# 5. AgentMemoryBridge unit tests
# ---------------------------------------------------------------------------

def test_latent_env_var_validation(monkeypatch):
    monkeypatch.delenv("HIVE_LATENT", raising=False)
    monkeypatch.delenv("HIVE_LATENT_STEPS", raising=False)
    monkeypatch.delenv("HIVE_LATENT_MODE", raising=False)
    monkeypatch.delenv("HIVE_LATENT_TAU", raising=False)

    assert latent_bridge.get_latent_mode() == "off"
    assert not latent_bridge.is_latent_enabled()
    assert latent_bridge.get_latent_steps() == 16
    assert latent_bridge.get_latent_think_mode() == "soft_proj"
    assert latent_bridge.get_latent_tau() == 1.0

    for val in ("off", "KV", " full "):
        monkeypatch.setenv("HIVE_LATENT", val)
        assert latent_bridge.get_latent_mode() == val.strip().lower()
    assert latent_bridge.is_latent_enabled()

    monkeypatch.setenv("HIVE_LATENT", "invalid_mode")
    with pytest.raises(ValueError, match="HIVE_LATENT"):
        latent_bridge.get_latent_mode()

    monkeypatch.setenv("HIVE_LATENT_STEPS", "5")
    assert latent_bridge.get_latent_steps() == 5
    for bad in ("0", "-2"):
        monkeypatch.setenv("HIVE_LATENT_STEPS", bad)
        with pytest.raises(ValueError, match="HIVE_LATENT_STEPS"):
            latent_bridge.get_latent_steps()

    for m in ("raw", "rms_match", "soft_proj", "wa"):
        monkeypatch.setenv("HIVE_LATENT_MODE", m.upper())
        assert latent_bridge.get_latent_think_mode() == m
    monkeypatch.setenv("HIVE_LATENT_MODE", "bad")
    with pytest.raises(ValueError, match="HIVE_LATENT_MODE"):
        latent_bridge.get_latent_think_mode()

    monkeypatch.setenv("HIVE_LATENT_TAU", "0.5")
    assert latent_bridge.get_latent_tau() == 0.5
    for bad in ("0", "-1.0", "nan", "inf"):
        monkeypatch.setenv("HIVE_LATENT_TAU", bad)
        with pytest.raises(ValueError, match="HIVE_LATENT_TAU"):
            latent_bridge.get_latent_tau()


def test_bridge_snapshot_rewind_and_free(tiny_model, tok):
    Bridge = latent_bridge.AgentMemoryBridge
    assert Bridge.snapshot(None) == 0
    assert Bridge.rewind(None, 0) is None
    with pytest.raises(ValueError):
        Bridge.rewind(None, -1)
    Bridge.free(None)  # safe no-op

    mem0, last_h = Bridge.prefill_seed(tiny_model, tok, "Seed prompt.")
    assert mem0.slots > 0
    assert last_h.shape == (1, 1, 64)
    snap0 = Bridge.snapshot(mem0)
    assert snap0 == mem0.slots
    orig_pos = mem0.pos.clone()
    orig_next_pos = mem0.next_pos
    orig_tensors = _snapshot_kv_tensors(mem0)

    mem1, last_h1 = Bridge.append_text(tiny_model, tok, mem0, " Extra context.")
    assert mem1 is not mem0
    assert last_h1 is not None
    assert Bridge.snapshot(mem1) > snap0
    # mem0 was not mutated by append_text
    _assert_mem_unchanged(mem0, snap0, orig_pos, orig_next_pos, orig_tensors)

    # Exactness of rewind
    assert Bridge.rewind(mem0, snap0) is mem0
    rewound = Bridge.rewind(mem1, snap0)
    _assert_mem_unchanged(rewound, snap0, orig_pos, orig_next_pos, orig_tensors)

    with pytest.raises(ValueError):
        Bridge.rewind(mem1, mem1.slots + 1)
    with pytest.raises(ValueError):
        Bridge.rewind(mem1, -1)

    # free() clears cache references
    cache_ref = mem1.cache
    Bridge.free(mem1)
    assert mem1.cache is None
    assert mem1.pos is None
    assert mem1.next_pos == 0
    assert mem1.slots == 0
    for attr in ("layers", "key_cache", "value_cache"):
        seq = getattr(cache_ref, attr, None)
        if isinstance(seq, list):
            assert len(seq) == 0
    Bridge.free(mem0)
    Bridge.free(rewound)


# ---------------------------------------------------------------------------
# 1. HIVE_LATENT=off stays on legacy path
# ---------------------------------------------------------------------------

def test_hive_latent_off_uses_legacy_path(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "off")
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 4)

    decide_called = []
    orig_decide_from_mem = latent_bridge.AgentMemoryBridge.decide_from_memory
    monkeypatch.setattr(
        latent_bridge.AgentMemoryBridge,
        "decide_from_memory",
        staticmethod(lambda *a, **kw: (decide_called.append(1) or orig_decide_from_mem(*a, **kw))),
    )

    gen_calls = []
    orig_generate = tiny_model.generate

    def spy_generate(*args, **kwargs):
        gen_calls.append(kwargs)
        prompt_ids = kwargs["input_ids"]
        reply = tok.encode("\nACTION: REPORT\nPAYLOAD: Done.\n", add_special_tokens=False)
        return torch.cat([prompt_ids, torch.tensor([reply], dtype=torch.long)], dim=1)

    monkeypatch.setattr(tiny_model, "generate", spy_generate)

    agent = _make_agent(tiny_model, tok)
    res = agent.think(available_tools=[], requirements=[])
    assert res == "FORCE_DECIDE"
    assert agent.latent_mem is None
    assert agent.latent_think_steps == 0
    assert agent.KV_Cache is not None
    assert agent.peak_kv_slots >= agent.KV_Cache.get_seq_length() > 0

    action, payload = agent.decide(available_tools=[], requirements=[])
    assert action == "REPORT"
    assert payload == "Done."
    assert len(gen_calls) == 1
    assert len(decide_called) == 0
    assert agent.latent_mem is None

    peak_before_report = agent.peak_kv_slots
    agent.report(payload)
    assert agent.KV_Cache is None
    assert agent.latent_mem is None
    assert agent.peak_kv_slots == peak_before_report and peak_before_report > 0


# ---------------------------------------------------------------------------
# 2. HIVE_LATENT=kv path, retry/rewind non-mutation, and freeing
# ---------------------------------------------------------------------------

def test_hive_latent_kv_think_decide_and_free(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "kv")
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 6)
    torch.manual_seed(42)

    agent = _make_agent(tiny_model, tok)
    res = agent.think(available_tools=[], requirements=[])
    assert res == "FORCE_DECIDE"
    assert agent.latent_mem is not None
    assert agent.KV_Cache is None
    assert agent._total_generated > 0
    assert agent.latent_mem.slots > len(tok.encode(agent._build_thinking_seed([], [])))

    # 2nd think cycle without context change continues cleanly from latent_mem
    slots_after_1 = agent.latent_mem.slots
    res2 = agent.think(available_tools=[], requirements=[])
    assert res2 == "FORCE_DECIDE"
    assert agent.latent_mem is not None
    assert agent.latent_mem.slots >= slots_after_1

    # Context update (tool result) appends onto latent_mem
    slots_before_tool = agent.latent_mem.slots
    agent.receive_tool_result("run_code", "result=99", True)
    agent.think(available_tools=["run_code"], requirements=[])
    assert agent.latent_mem.slots > slots_before_tool

    # Snapshot before decide() and verify non-mutation across a retry
    snap_slots = agent.latent_mem.slots
    snap_pos = agent.latent_mem.pos.clone()
    snap_next_pos = agent.latent_mem.next_pos
    snap_tensors = _snapshot_kv_tensors(agent.latent_mem)

    seen_calls = []
    freed_mems = []
    free_kwargs = []
    orig_decide_from_mem = latent_bridge.AgentMemoryBridge.decide_from_memory
    orig_free = latent_bridge.AgentMemoryBridge.free

    def spy_free(mem, **kw):
        if mem is not None:
            freed_mems.append(mem)
            free_kwargs.append(kw)
        return orig_free(mem, **kw)

    def spy_decide_from_mem(model, t, mem, decide_suffix, **kwargs):
        seen_calls.append(decide_suffix)
        work = mem.clone()
        # First attempt returns degenerate text to force retry; second returns valid REPORT
        if len(seen_calls) == 1:
            return "This sentence is repeated verbatim for testing. " * 6, work
        return "ACTION: REPORT\nPAYLOAD: Final answer is 99.", work

    monkeypatch.setattr(latent_bridge.AgentMemoryBridge, "free", staticmethod(spy_free))
    monkeypatch.setattr(
        latent_bridge.AgentMemoryBridge, "decide_from_memory", staticmethod(spy_decide_from_mem)
    )

    action, payload = agent.decide(available_tools=[], requirements=[])
    assert action == "REPORT"
    assert payload == "Final answer is 99."
    assert len(seen_calls) == 2
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in seen_calls[0]
    assert len(freed_mems) == 2
    _assert_mem_unchanged(agent.latent_mem, snap_slots, snap_pos, snap_next_pos, snap_tensors)

    # report() sets KV_Cache = None which releases latent_mem
    agent.report(payload)
    assert agent.latent_mem is None
    assert agent._latent_last_h is None
    assert len(freed_mems) == 3
    assert free_kwargs[-1].get("empty_cache") is True


def test_hive_latent_kv_degenerate_clears_mem_and_die_frees_mem(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "kv")
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 20)
    monkeypatch.setattr(Agent, "THINK_DEGEN_MIN_TOKENS", 1)
    monkeypatch.setattr(Agent, "THINK_DEGEN_CHECK_EVERY", 2)

    # Degenerate check clears latent_mem in kv mode
    agent = _make_agent(tiny_model, tok)
    monkeypatch.setattr(agent, "_looks_degenerate", lambda text: True)
    agent.think(available_tools=[], requirements=[])
    assert agent.latent_mem is None

    # Non-degenerate think followed by die() frees latent_mem
    monkeypatch.setattr(agent, "_looks_degenerate", lambda text: False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 3)
    agent.think(available_tools=[], requirements=[])
    assert agent.latent_mem is not None
    mem_ref = agent.latent_mem
    agent.die("Cannot proceed")
    assert agent.latent_mem is None
    assert mem_ref.cache is None

    # Setting KV_Cache = None directly also frees latent_mem
    agent.think(available_tools=[], requirements=[])
    assert agent.latent_mem is not None
    mem_ref2 = agent.latent_mem
    agent.KV_Cache = None
    assert agent.latent_mem is None
    assert mem_ref2.cache is None


def test_hive_latent_kv_real_decide_end_to_end(monkeypatch, tiny_model, tok):
    """Run real AgentMemoryBridge.decide_from_memory on tiny Qwen3 without mocking."""
    monkeypatch.setenv("HIVE_LATENT", "kv")
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 3)
    torch.manual_seed(7)

    agent = _make_agent(tiny_model, tok)
    agent.think(available_tools=[], requirements=[])
    assert agent.latent_mem is not None

    snap_slots = agent.latent_mem.slots
    snap_pos = agent.latent_mem.pos.clone()
    snap_next_pos = agent.latent_mem.next_pos
    snap_tensors = _snapshot_kv_tensors(agent.latent_mem)

    # Cap max_new_tokens inside decide_from_memory? No, run real decide() with tiny model;
    # 2-layer hidden_size=64 takes <0.3s even for 400 tokens.
    action, _payload = agent.decide(available_tools=[], requirements=[])
    assert action in ("THINK", "SPAWN", "TOOL", "REPORT", "DIE")
    _assert_mem_unchanged(agent.latent_mem, snap_slots, snap_pos, snap_next_pos, snap_tensors)
    agent.KV_Cache = None
    assert agent.latent_mem is None


# ---------------------------------------------------------------------------
# 3. HIVE_LATENT=full path
# ---------------------------------------------------------------------------

def test_hive_latent_full_think_tool_injection_second_cycle_decide_and_free(
    monkeypatch, tiny_model, tok
):
    steps = 4
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", str(steps))
    monkeypatch.setenv("HIVE_LATENT_MODE", "soft_proj")
    monkeypatch.setenv("HIVE_LATENT_TAU", "1.0")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    agent = _make_agent(tiny_model, tok)
    seed_len = len(tok.encode(agent._build_thinking_seed([], []), add_special_tokens=False))

    # Cycle 1: prefill_seed + `steps` latent vectors, 0 text tokens generated
    res1 = agent.think(available_tools=[], requirements=[])
    assert res1 == "FORCE_DECIDE"
    assert agent._total_generated == 0
    assert agent.latent_think_steps == steps
    assert agent.thought_process == ""
    assert agent.KV_Cache is None
    assert agent.latent_mem is not None
    assert agent.latent_mem.slots == seed_len + steps

    # Cycle 2 with NO updates: reuses _latent_last_h and appends `steps` latent vectors
    slots_before_c2 = agent.latent_mem.slots
    res2 = agent.think(available_tools=[], requirements=[])
    assert res2 == "FORCE_DECIDE"
    assert agent._total_generated == 0
    assert agent.latent_think_steps == 2 * steps
    assert agent.latent_mem.slots == slots_before_c2 + steps

    # Cycle 3 WITH tool-result injection: appends tool update tokens + `steps` latent vectors
    slots_before_c3 = agent.latent_mem.slots
    agent.last_tool_result = "[TOOL RESULT - run_code]: answer=42"
    snap = agent._think_context_snapshot()
    update_text, _ = agent._think_context_update(snap)
    update_len = len(tok.encode(update_text, add_special_tokens=False))
    res3 = agent.think(available_tools=["run_code"], requirements=[])
    assert res3 == "FORCE_DECIDE"
    assert agent._total_generated == 0
    assert agent.latent_think_steps == 3 * steps
    assert agent.latent_mem.slots == slots_before_c3 + update_len + steps

    # decide() reads latent_mem without mutating it
    snap_slots = agent.latent_mem.slots
    snap_pos = agent.latent_mem.pos.clone()
    snap_next_pos = agent.latent_mem.next_pos
    snap_tensors = _snapshot_kv_tensors(agent.latent_mem)

    action, _payload = agent.decide(available_tools=["run_code"], requirements=[])
    assert action in ("THINK", "SPAWN", "TOOL", "REPORT", "DIE")
    _assert_mem_unchanged(agent.latent_mem, snap_slots, snap_pos, snap_next_pos, snap_tensors)

    # report() frees latent_mem
    mem_ref = agent.latent_mem
    agent.report("answer=42")
    assert agent.latent_mem is None
    assert mem_ref.cache is None

    # die() frees latent_mem on a fresh cycle too
    agent.think(available_tools=[], requirements=[])
    assert agent.latent_mem is not None
    mem_ref2 = agent.latent_mem
    agent.die("aborted")
    assert agent.latent_mem is None
    assert mem_ref2.cache is None


# ---------------------------------------------------------------------------
# 4. Watch Tower adapter rule (PeftModel LoRA + spy on forward passes)
# ---------------------------------------------------------------------------

def _attach_adapter_spy(peft_model):
    """Wrap PeftModel.disable_adapter and forward to record adapter state on every call."""
    state = {"off": False, "think_forward_off": [], "decide_forward_off": [], "phase": None}
    orig_disable = peft_model.disable_adapter
    orig_forward = peft_model.forward

    @contextlib.contextmanager
    def tracked_disable_adapter():
        prev = state["off"]
        state["off"] = True
        try:
            with orig_disable():
                yield
        finally:
            state["off"] = prev

    def tracked_forward(*args, **kwargs):
        if state["phase"] == "think":
            state["think_forward_off"].append(state["off"])
        elif state["phase"] == "decide":
            state["decide_forward_off"].append(state["off"])
        return orig_forward(*args, **kwargs)

    peft_model.disable_adapter = tracked_disable_adapter
    peft_model.forward = tracked_forward
    return state


@pytest.mark.parametrize("latent_mode", ["kv", "full"])
@pytest.mark.parametrize("serving_mode", ["legacy", "v2"])
def test_watch_tower_adapter_rule_peft_model(monkeypatch, tok, latent_mode, serving_mode):
    monkeypatch.setenv("HIVE_LATENT", latent_mode)
    monkeypatch.setenv("HIVE_LATENT_STEPS", "3")
    monkeypatch.setenv("HIVE_LATENT_MODE", "soft_proj")
    if serving_mode == "v2":
        monkeypatch.setenv("HIVE_SERVING", "v2")
    else:
        monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 3)

    base = _make_tiny_qwen3(seed=1)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = PeftModel(base, lora_cfg).eval()
    spy = _attach_adapter_spy(peft_model)

    agent = _make_agent(peft_model, tok)

    spy["phase"] = "think"
    agent.think(available_tools=[], requirements=[])
    assert spy["think_forward_off"], "expected forward calls during think()"
    assert all(off is True for off in spy["think_forward_off"]), (
        f"adapter must be OFF during think() in {latent_mode} mode"
    )

    # Cap max_new_tokens in decide_from_memory via a thin wrapper to keep test fast while still running real PeftModel forward
    orig_decide_from_mem = latent_bridge.AgentMemoryBridge.decide_from_memory

    def fast_decide_from_mem(*args, **kwargs):
        kwargs["max_new_tokens"] = 8
        return orig_decide_from_mem(*args, **kwargs)

    monkeypatch.setattr(
        latent_bridge.AgentMemoryBridge, "decide_from_memory", staticmethod(fast_decide_from_mem)
    )

    spy["phase"] = "decide"
    agent.decide(available_tools=[], requirements=[])
    assert spy["decide_forward_off"], "expected forward calls during decide()"
    assert all(off is False for off in spy["decide_forward_off"]), (
        f"adapter must be ON during decide() in {latent_mode} mode"
    )

    agent.KV_Cache = None
    assert agent.latent_mem is None


# ---------------------------------------------------------------------------
# 5. Role budgets, soft_proj top_k/stop_cos, join_many, and ghost_extractor
# ---------------------------------------------------------------------------


def test_latent_role_step_budgets_and_executor_mode(monkeypatch):
    for var in (
        "HIVE_LATENT_STEPS",
        "HIVE_LATENT_STEPS_DECOMPOSER",
        "HIVE_LATENT_STEPS_EXECUTOR",
        "HIVE_LATENT_STEPS_VERIFIER",
        "HIVE_LATENT_STEPS_POST_TOOL",
        "HIVE_LATENT_EXECUTOR_MODE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert latent_bridge.get_latent_steps_for_role("decomposer") == 12
    assert latent_bridge.get_latent_steps_for_role("executor") == 16
    assert latent_bridge.get_latent_steps_for_role("verifier") == 12
    assert latent_bridge.get_latent_steps_for_role("executor", has_tool_result=True) == 6
    assert latent_bridge.get_latent_steps_for_role("decomposer", has_tool_result=True) == 6

    monkeypatch.setenv("HIVE_LATENT_STEPS", "20")
    assert latent_bridge.get_latent_steps_for_role("decomposer") == 20
    assert latent_bridge.get_latent_steps_for_role("executor") == 20

    monkeypatch.setenv("HIVE_LATENT_STEPS_DECOMPOSER", "8")
    assert latent_bridge.get_latent_steps_for_role("decomposer") == 8
    assert latent_bridge.get_latent_steps_for_role("decomposer", has_tool_result=True) == 6

    monkeypatch.setenv("HIVE_LATENT_STEPS_POST_TOOL", "4")
    assert latent_bridge.get_latent_steps_for_role("executor", has_tool_result=True) == 4

    monkeypatch.setenv("HIVE_LATENT", "full")
    assert latent_bridge.get_latent_mode_for_role("executor") == "full"
    assert latent_bridge.get_latent_mode_for_role("decomposer") == "full"

    monkeypatch.setenv("HIVE_LATENT_EXECUTOR_MODE", "kv")
    assert latent_bridge.get_latent_mode_for_role("executor") == "kv"
    assert latent_bridge.get_latent_mode_for_role("decomposer") == "full"
    assert latent_bridge.get_latent_mode_for_role("verifier") == "full"


def test_soft_proj_top_k_stop_cos_and_join_many(tiny_model):
    from latent import kv

    mem, _, _, init_h = kv.run_with_hidden(
        tiny_model, torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    )
    mem_tk, stats_tk = kv.think_latent(
        tiny_model,
        mem,
        init_h,
        steps=8,
        mode="soft_proj",
        top_k=16,
        stop_cos=0.9999,
        min_steps=4,
    )
    assert stats_tk["finite"] is True
    assert 4 <= stats_tk["steps_executed"] <= 8
    assert mem_tk.slots == mem.slots + stats_tk["steps_executed"]

    mem_es, stats_es = kv.think_latent(
        tiny_model,
        mem,
        init_h,
        steps=8,
        mode="soft_proj",
        top_k=16,
        stop_cos=-1.0,
        min_steps=4,
    )
    assert stats_es["finite"] is True
    assert stats_es["steps_executed"] == 4
    assert mem_es.slots == mem.slots + 4

    m1, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    m2, _, _ = kv.run(tiny_model, torch.tensor([[4, 5]], dtype=torch.long))
    m3, _, _ = kv.run(tiny_model, torch.tensor([[6, 7, 8, 9]], dtype=torch.long))
    joined_many = kv.join_many(tiny_model, [m1, m2, m3])
    joined_iter = kv.join(tiny_model, kv.join(tiny_model, m1, m2), m3)
    assert joined_many.slots == joined_iter.slots
    assert joined_many.next_pos == joined_iter.next_pos

    probe = torch.tensor([[10, 11]], dtype=torch.long)
    _, lg_many, _ = kv.run(tiny_model, probe, joined_many)
    _, lg_iter, _ = kv.run(tiny_model, probe, joined_iter)
    max_kl = float(kv.kl(lg_many, lg_iter).max().item())
    assert max_kl < 1e-3


def test_ghost_extractor_dead_full_agent(monkeypatch, tiny_model, tok):
    import ghost_extractor

    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    agent = _make_agent(tiny_model, tok)
    agent.thought_process = ""
    agent.thought_shadow = "some latent shadow representation"
    agent.die("stopped in latent mode")
    agent.last_hidden_state = torch.zeros(1, 64)

    record = ghost_extractor.extract(agent)
    assert "[latent-shadow]" not in record["thought_process"]
    assert record["thought_shadow"] == "some latent shadow representation"
    assert record["last_hidden_state"] is None


def test_has_tool_result_not_sticky_across_subsequent_non_tool_cycles(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", "10")
    monkeypatch.setenv("HIVE_LATENT_STEPS_POST_TOOL", "6")
    monkeypatch.delenv("HIVE_LATENT_STEPS_VERIFIER", raising=False)
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    seen_flags = []
    orig_get_steps = latent_bridge.get_latent_steps_for_role

    def spy_get_steps(role, *, has_tool_result=False):
        seen_flags.append(has_tool_result)
        return orig_get_steps(role, has_tool_result=has_tool_result)

    monkeypatch.setattr(latent_bridge, "get_latent_steps_for_role", spy_get_steps)

    agent = _make_agent(tiny_model, tok, role="verifier")
    # Cycle 1: initial think -> no tool result
    agent.think(available_tools=["run_code"], requirements=[])
    assert agent.latent_think_steps == 10

    # Cycle 2: fresh tool result arrives -> uses post-tool budget (6)
    agent.last_tool_result = "[TOOL RESULT - run_code]: value=7"
    agent.think(available_tools=["run_code"], requirements=[])
    assert agent.latent_think_steps == 16

    # Cycle 3: no new tool result (last_tool_result unchanged) -> must NOT stay sticky
    agent.think(available_tools=["run_code"], requirements=[])
    assert agent.latent_think_steps == 26
    assert seen_flags == [False, True, False]
    agent.KV_Cache = None


def test_decide_from_memory_raises_on_nonfinite_logits(monkeypatch, tiny_model, tok):
    kv = latent_bridge._kv()
    mem, _ = latent_bridge.AgentMemoryBridge.prefill_seed(tiny_model, tok, "hello world")

    orig_run = kv.run

    def _nan_run(model, ids, mem_arg=None, **kw):
        out_mem, lg, h = orig_run(model, ids, mem_arg, **kw)
        bad_lg = lg.clone()
        bad_lg[0, 0] = float("nan")
        return out_mem, bad_lg, h

    monkeypatch.setattr(kv, "run", _nan_run)
    before = latent_bridge.NONFINITE_LOGIT_EVENTS
    with pytest.raises(RuntimeError, match="Non-finite logits"):
        latent_bridge.AgentMemoryBridge.decide_from_memory(
            tiny_model, tok, mem, "decide:", max_new_tokens=4
        )
    assert latent_bridge.NONFINITE_LOGIT_EVENTS == before + 1


def test_decide_from_memory_top_p_sampling_path(tiny_model, tok):
    mem, _ = latent_bridge.AgentMemoryBridge.prefill_seed(tiny_model, tok, "hello world")
    torch.manual_seed(0)
    text, work_mem = latent_bridge.AgentMemoryBridge.decide_from_memory(
        tiny_model,
        tok,
        mem,
        "decide:",
        max_new_tokens=5,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
    )
    assert isinstance(text, str)
    assert work_mem is not None
    latent_bridge.AgentMemoryBridge.free(work_mem)

