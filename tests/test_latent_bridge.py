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

    action, payload = agent.decide(available_tools=[], requirements=[])
    assert action == "REPORT"
    assert payload == "Done."
    assert len(gen_calls) == 1
    assert len(decide_called) == 0
    assert agent.latent_mem is None

    agent.report(payload)
    assert agent.KV_Cache is None
    assert agent.latent_mem is None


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
    orig_decide_from_mem = latent_bridge.AgentMemoryBridge.decide_from_memory
    orig_free = latent_bridge.AgentMemoryBridge.free

    def spy_free(mem):
        if mem is not None:
            freed_mems.append(mem)
        return orig_free(mem)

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

    # Cycle 2 with NO updates: appends "\n" + `steps` latent vectors cleanly
    slots_before_c2 = agent.latent_mem.slots
    nl_len = len(tok.encode("\n", add_special_tokens=False))
    res2 = agent.think(available_tools=[], requirements=[])
    assert res2 == "FORCE_DECIDE"
    assert agent._total_generated == 0
    assert agent.latent_think_steps == 2 * steps
    assert agent.latent_mem.slots == slots_before_c2 + nl_len + steps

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
