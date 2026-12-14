"""Integration tests for Phase 4 Ticket L4.2: LatentMemoryPool handoff in Orchestrator and Agent."""

import copy
import os
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import latent_bridge  # noqa: E402
import serving  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402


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
        ordered_specials = (
            "<|im_end|>",
            "<|endoftext|>",
            "<|im_start|>",
            "<think>",
            "</think>",
        )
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

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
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

            return _Batch(
                {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            )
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
    return (
        Qwen3ForCausalLM._from_config(copy.deepcopy(cfg), attn_implementation="sdpa")
        .to("cpu", torch.float32)
        .eval()
    )


@pytest.fixture
def tok():
    return _TinyStubTokenizer()


@pytest.fixture
def tiny_model():
    return _make_tiny_qwen3(seed=0)


def _assert_mem_finite(mem):
    assert mem is not None
    assert mem.slots > 0
    kv = latent_bridge._kv()
    for k, v in kv.cache_layers(mem.cache):
        assert torch.isfinite(k).all()
        assert torch.isfinite(v).all()


def _make_orchestrator(model, tok, *, root_task_id="t-root"):
    colony = ColonyState(initial_budget=1000, goal_embedding=None)
    graph = TaskGraph()
    messenger = Messenger()
    root_node = TaskNode(
        task_id=root_task_id,
        description="Solve multi-part problem.",
        required_role="decomposer",
        status=0,
    )
    graph.add_task(root_node)
    orch = Orchestrator(
        colony_state=colony,
        task_graph=graph,
        messenger=messenger,
        model=model,
        tokeniser=tok,
    )
    orch.root_task_id = root_task_id
    return orch


def _drain_messenger_events(orch):
    """Process queued completion_request and parent_notification events via Orchestrator."""
    while orch.messenger.peek() > 0:
        for ev in orch.messenger.drain():
            if ev.type == "completion_request":
                orch.handle_completion(ev)
            elif ev.type == "parent_notification":
                orch.handle_parent_notification(ev)


# ---------------------------------------------------------------------------
# 1. HIVE_LATENT=off -> zero pool overhead
# ---------------------------------------------------------------------------


def test_hive_latent_off_has_no_memory_pool(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "off")
    orch = _make_orchestrator(tiny_model, tok)
    assert orch.memory_pool is None

    aid = orch.spawn_agent("decomposer", "t-root")
    assert aid is not None
    live = orch.live_agents[aid]
    assert live.latent_pool is None
    assert live.pending_latent_task_ids == []


# ---------------------------------------------------------------------------
# 2. 3-child fan-in (A1, A2, A3 -> Parent) + cleanup
# ---------------------------------------------------------------------------


def test_three_child_fan_in_and_cleanup(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", "3")
    monkeypatch.setenv("HIVE_LATENT_MODE", "soft_proj")
    monkeypatch.setenv("HIVE_LATENT_TAU", "1.0")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    orch = _make_orchestrator(tiny_model, tok)
    assert orch.memory_pool is not None

    parent_id = orch.spawn_agent("decomposer", "t-root")
    parent = orch.live_agents[parent_id]
    assert parent.latent_pool is orch.memory_pool

    # Parent thinks once before spawning children
    parent.think(available_tools=[], requirements=[])
    _assert_mem_finite(parent.latent_mem)
    parent_slots_before = parent.latent_mem.slots
    parent.awaiting = "children"

    child_task_ids = ["t-1", "t-2", "t-3"]
    child_agents = {}
    for cid in child_task_ids:
        orch.task_graph.add_task(
            TaskNode(
                task_id=cid,
                description=f"Subtask {cid}: compute intermediate value.",
                required_role="executor",
                parent_task_id="t-root",
                status=0,
            )
        )
        aid = orch.spawn_agent("executor", cid, parent_id=parent_id)
        assert aid is not None
        child_agents[cid] = orch.live_agents[aid]

    # Each child runs _think_latent_full, reports, and is promoted by Orchestrator
    for cid in child_task_ids:
        child = child_agents[cid]
        child.think(available_tools=[], requirements=[])
        _assert_mem_finite(child.latent_mem)
        child.report(f"Answer for {cid} is 42.")
        _drain_messenger_events(orch)

        # Child's KV_Cache was cleared during promotion without corrupting pool entry
        assert child.KV_Cache is None
        assert child.latent_mem is None
        assert orch.memory_pool.has(cid)
        _assert_mem_finite(orch.memory_pool._entries[cid].mem)

    assert len(orch.memory_pool) == 3
    assert parent.awaiting is None
    assert parent.pending_latent_task_ids == child_task_ids

    # Parent wakes up and thinks -> consumes joined child memories
    parent.think(available_tools=[], requirements=[])
    assert orch.memory_pool.stats()["joins_performed"] == 2
    assert parent.pending_latent_task_ids == []
    _assert_mem_finite(parent.latent_mem)
    assert parent.latent_mem.slots > parent_slots_before

    # Parent completes root -> pool is cleared and freed
    parent.report("Final combined answer.")
    _drain_messenger_events(orch)
    assert len(orch.memory_pool) == 0
    assert orch.memory_pool.stats()["gpu_slots"] == 0
    assert orch.memory_pool.stats()["cpu_slots"] == 0

    orch.terminate()
    assert len(orch.memory_pool) == 0
    assert orch.memory_pool.stats()["gpu_slots"] == 0
    assert orch.memory_pool.stats()["cpu_slots"] == 0


# ---------------------------------------------------------------------------
# 3. Dependent sibling handoff (Executor A -> Executor B)
# ---------------------------------------------------------------------------


def test_dependent_sibling_handoff(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", "3")
    monkeypatch.setenv("HIVE_LATENT_MODE", "soft_proj")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    orch = _make_orchestrator(tiny_model, tok)
    parent_id = orch.spawn_agent("decomposer", "t-root")

    task_a = TaskNode(
        task_id="t-a",
        description="Compute base value X.",
        required_role="executor",
        parent_task_id="t-root",
        status=0,
    )
    task_b = TaskNode(
        task_id="t-b",
        description="Use base value X to compute Y.",
        required_role="executor",
        parent_task_id="t-root",
        dependencies=["t-a"],
        status=0,
    )
    orch.task_graph.add_task(task_a)
    orch.task_graph.add_task(task_b)

    aid_a = orch.spawn_agent("executor", "t-a", parent_id=parent_id)
    aid_b = orch.spawn_agent("executor", "t-b", parent_id=parent_id)
    agent_a = orch.live_agents[aid_a]
    agent_b = orch.live_agents[aid_b]
    assert task_b.in_degree == 1
    assert agent_b.pending_latent_task_ids == []

    # A thinks and completes
    agent_a.think(available_tools=[], requirements=[])
    _assert_mem_finite(agent_a.latent_mem)
    a_slots = agent_a.latent_mem.slots
    agent_a.report("X equals 10.")
    _drain_messenger_events(orch)

    # B is unblocked and received pending_latent_task_ids = ["t-a"]
    assert task_b.in_degree == 0
    assert agent_b.latent_pool is orch.memory_pool
    assert agent_b.pending_latent_task_ids == ["t-a"]

    # B runs _think_latent_full -> seeded with A's KV + B's seed prompt + latent steps
    agent_b.think(available_tools=[], requirements=[])
    assert agent_b.pending_latent_task_ids == []
    _assert_mem_finite(agent_b.latent_mem)
    assert agent_b.latent_mem.slots > a_slots

    orch.terminate()
    assert len(orch.memory_pool) == 0
    assert orch.memory_pool.stats()["gpu_slots"] == 0
    assert orch.memory_pool.stats()["cpu_slots"] == 0


# ---------------------------------------------------------------------------
# 4. _think_latent_kv wake-up handoff
# ---------------------------------------------------------------------------


def test_think_latent_kv_wakeup_handoff(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "kv")
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 3)

    orch = _make_orchestrator(tiny_model, tok)
    parent_id = orch.spawn_agent("decomposer", "t-root")
    parent = orch.live_agents[parent_id]

    # Parent thinks in kv mode first
    parent.think(available_tools=[], requirements=[])
    _assert_mem_finite(parent.latent_mem)
    slots_before_wakeup = parent.latent_mem.slots
    parent.awaiting = "children"

    orch.task_graph.add_task(
        TaskNode(
            task_id="t-c1",
            description="Find component one.",
            required_role="executor",
            parent_task_id="t-root",
            status=0,
        )
    )
    cid = orch.spawn_agent("executor", "t-c1", parent_id=parent_id)
    child = orch.live_agents[cid]

    child.think(available_tools=[], requirements=[])
    _assert_mem_finite(child.latent_mem)
    child.report("Component one is 7.")
    _drain_messenger_events(orch)

    assert parent.awaiting is None
    assert parent.pending_latent_task_ids == ["t-c1"]

    # Even if snap had no text diff (e.g., cleared/same key), wake-up must not crash
    # on `_latent_last_h is None` after consuming child memory.
    parent.think(available_tools=[], requirements=[])
    assert parent.pending_latent_task_ids == []
    _assert_mem_finite(parent.latent_mem)
    assert parent.latent_mem.slots > slots_before_wakeup
    assert parent._total_generated > 0

    orch.terminate()
    assert len(orch.memory_pool) == 0
    assert orch.memory_pool.stats()["gpu_slots"] == 0
    assert orch.memory_pool.stats()["cpu_slots"] == 0
