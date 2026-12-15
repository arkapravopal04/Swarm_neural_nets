"""Tests for Phase 5 Ticket L5.1: Judge isolation, Energy Ledger LATENT EXECUTION telemetry, and A5 fixes."""

import copy
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import latent_bridge  # noqa: E402
import serving  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from latent import kv  # noqa: E402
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


class _NullMemoryStore:
    def query_ghosts(self, *a, **kw):
        return []

    def get_success_cache(self, *a, **kw):
        return SimpleNamespace(hit=None, negative_count=0, cross_task_below_threshold=0)

    def write(self, *a, **kw):
        pass

    def save_ghosts(self):
        pass


def _drain_events(orch: Orchestrator) -> None:
    while True:
        events = orch.messenger.drain()
        if not events:
            break
        orch._route_events(events)


def _make_orchestrator(tiny_model, tok, *, judge=None, energy_trace_path=None):
    colony = ColonyState(initial_budget=500, goal_embedding=None)
    tg = TaskGraph()
    msg = Messenger()
    orch = Orchestrator(
        colony_state=colony,
        task_graph=tg,
        messenger=msg,
        judge=judge,
        memory_store=_NullMemoryStore(),
        model=tiny_model,
        tokeniser=tok,
        energy_trace_path=energy_trace_path,
    )
    orch.spec = {"goal": "Solve the test goal", "raw_text": "Solve the test goal", "supplies_data": False}
    root = TaskNode(
        task_id="t-root",
        description="Solve the test goal",
        required_role="decomposer",
        status=0,
    )
    tg.add_task(root)
    orch.root_task_id = "t-root"
    return orch


@pytest.fixture
def tok():
    return _TinyStubTokenizer()


@pytest.fixture
def tiny_model():
    return _make_tiny_qwen3(seed=0)


# ---------------------------------------------------------------------------
# 1. Judge Isolation Guard
# ---------------------------------------------------------------------------


def test_judge_isolation_guard_rejects_kv_memory_objects():
    duck_mem = SimpleNamespace(cache=object(), next_pos=12)
    dummy_agent = SimpleNamespace(role="executor", warning_count=0, fail_reason="", task="Compute 2+2")
    judge = Judge(llm_call_fn=lambda prompt: "VERDICT: accept")

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.decide(dummy_agent, duck_mem, "text", needs_deep_check=True)

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique(duck_mem, "Compute 2+2")

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique("4", "Compute 2+2", built_on=[duck_mem])

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.decide(dummy_agent, "4", "text", tool_output=duck_mem, needs_deep_check=True)


def test_judge_isolation_guard_rejects_real_kv_memory_and_stays_torch_free(tiny_model):
    import judge as judge_mod

    assert "torch" not in sys.modules or "torch" not in judge_mod.__dict__
    assert "latent" not in judge_mod.__dict__

    mem, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    judge = Judge(llm_call_fn=lambda prompt: "VERDICT: accept")

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique(mem, "Compute x")

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique("42", "Compute x", tool_output=mem.cache)


# ---------------------------------------------------------------------------
# 2. End-to-End Judge Isolation with Real Tiny Qwen3 latent_mem
# ---------------------------------------------------------------------------


def test_orchestrator_handle_completion_passes_only_plain_text_to_judge_fn(
    monkeypatch, tiny_model, tok
):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", "2")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    judge_calls = []

    def judge_fn(*args, **kwargs):
        judge_calls.append((args, kwargs))
        return "VERDICT: accept\nVerified."

    orch = _make_orchestrator(tiny_model, tok, judge=Judge(llm_call_fn=judge_fn))
    parent_id = orch.spawn_agent("decomposer", "t-root")

    child_task = TaskNode(
        task_id="t-child",
        description="Compute 6 * 7.",
        required_role="executor",
        parent_task_id="t-root",
        status=0,
    )
    orch.task_graph.add_task(child_task)
    child_id = orch.spawn_agent("executor", "t-child", parent_id=parent_id)
    child = orch.live_agents[child_id]

    child.think(available_tools=[], requirements=[])
    assert child.latent_mem is not None
    assert child.latent_think_steps == 2

    child.report("6 * 7 equals 42.")
    _drain_events(orch)

    assert len(judge_calls) == 1
    args, kwargs = judge_calls[0]
    assert kwargs == {}
    assert len(args) == 1
    assert isinstance(args[0], str)
    assert "6 * 7 equals 42." in args[0]
    assert child.latent_mem is None
    assert orch.memory_pool.has("t-child")

    orch.terminate()


# ---------------------------------------------------------------------------
# 3. Energy Ledger LATENT EXECUTION & hive_energy_trace.jsonl Telemetry
# ---------------------------------------------------------------------------


def test_energy_ledger_and_trace_latent_full_mode(
    monkeypatch, tiny_model, tok, tmp_path, capsys
):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_STEPS", "3")
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.setattr(Agent, "_get_role_cap", lambda self: 3)

    verdict_replies = ["VERDICT: accept\nOk.", "VERDICT: reject\nWrong."]

    def judge_fn(prompt):
        return verdict_replies.pop(0) if verdict_replies else "VERDICT: accept\nOk."

    trace_path = tmp_path / "hive_energy_trace.jsonl"
    orch = _make_orchestrator(
        tiny_model,
        tok,
        judge=Judge(llm_call_fn=judge_fn),
        energy_trace_path=str(trace_path),
    )

    parent_id = orch.spawn_agent("decomposer", "t-root")
    parent = orch.live_agents[parent_id]
    parent.think(available_tools=[], requirements=[])
    parent.awaiting = "children"

    for cid in ("t-c1", "t-c2"):
        orch.task_graph.add_task(
            TaskNode(
                task_id=cid,
                description=f"Solve {cid}.",
                required_role="executor",
                parent_task_id="t-root",
                status=0,
            )
        )

    aid1 = orch.spawn_agent("executor", "t-c1", parent_id=parent_id)
    c1 = orch.live_agents[aid1]
    c1.think(available_tools=[], requirements=[])
    c1.report("Result one is 10.")
    _drain_events(orch)

    aid2 = orch.spawn_agent("executor", "t-c2", parent_id=parent_id)
    c2 = orch.live_agents[aid2]
    c2.think(available_tools=[], requirements=[])
    c2.report("Result two is wrong.")
    _drain_events(orch)  # rejected -> respawned (think stats recorded once)

    # Parent wakes up when c1 is done and c2 is still open? Only if c2 completes;
    # let's complete c2's respawn so parent joins t-c1 and t-c2.
    c2_respawn_id = orch.task_graph.tasks["t-c2"].agent_id
    c2_respawn = orch.live_agents[c2_respawn_id]
    c2_respawn.think(available_tools=[], requirements=[])
    c2_respawn.report("Result two is 20.")
    _drain_events(orch)

    # Parent joins both children on wake-up think
    assert parent.awaiting is None
    assert set(parent.pending_latent_task_ids) == {"t-c1", "t-c2"}
    parent.think(available_tools=[], requirements=[])

    capsys.readouterr()
    orch.terminate()
    out = capsys.readouterr().out

    telemetry = orch._build_latent_telemetry()
    assert telemetry["mode"] == "full"
    # parent (2 thinks * 3) + c1 (3) + c2 (3) + c2_respawn (3) = 15 steps
    assert telemetry["latent_steps_total"] == 15
    assert telemetry["kv_joins"] == 1
    assert telemetry["peak_kv_slots_cpu"] > 0
    assert telemetry["tier3_accept_rate"] == pytest.approx(2 / 3)

    assert "LATENT EXECUTION" in out
    assert "[OK] ledger reconciles with the remaining budget." in out
    assert "mode                      : full" in out
    assert "latent_steps_total        : 15" in out

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["latent"] == telemetry


def test_energy_ledger_omits_latent_section_in_off_mode(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("HIVE_LATENT", "off")
    trace_path = tmp_path / "hive_energy_trace.jsonl"
    colony = ColonyState(initial_budget=500, goal_embedding=None)
    orch = Orchestrator(
        colony_state=colony,
        task_graph=TaskGraph(),
        messenger=Messenger(),
        memory_store=_NullMemoryStore(),
        energy_trace_path=str(trace_path),
    )
    orch.initialize_colony("Plan a small event")
    capsys.readouterr()
    orch.terminate()
    out = capsys.readouterr().out

    assert "LATENT EXECUTION" not in out
    assert "[OK] ledger reconciles with the remaining budget." in out

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["latent"]["mode"] == "off"
    assert records[0]["latent"]["latent_steps_total"] == 0


# ---------------------------------------------------------------------------
# 4. Phase 4 Minor Backlog (A5) in orchestrator.py
# ---------------------------------------------------------------------------


def test_a5_stale_and_missing_task_completion_releases_sender_latent_mem(
    monkeypatch, tiny_model, tok
):
    monkeypatch.setenv("HIVE_LATENT", "full")
    orch = _make_orchestrator(tiny_model, tok)
    orch.task_graph.add_task(
        TaskNode(task_id="t-1", description="Work", required_role="executor", status=0)
    )
    aid = orch.spawn_agent("executor", "t-1")
    agent = orch.live_agents[aid]
    agent.latent_mem, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))

    # Missing task_id in handle_completion frees latent_mem
    orch.messenger.push_event("completion_request", aid, {"result": "done"})
    _drain_events(orch)
    assert agent.latent_mem is None

    # Stale/abandoned task_id dropped in _route_events frees latent_mem
    agent.latent_mem, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    orch.abandoned_tasks.add("t-1")
    orch.messenger.push_event("completion_request", aid, {"task_id": "t-1", "result": "done"})
    _drain_events(orch)
    assert agent.latent_mem is None
    orch.terminate()


def test_a5_handle_completion_frees_zero_slot_or_failing_pool_put(
    monkeypatch, tiny_model, tok
):
    monkeypatch.setenv("HIVE_LATENT", "full")
    orch = _make_orchestrator(tiny_model, tok)
    orch.task_graph.add_task(
        TaskNode(
            task_id="t-1",
            description="Work",
            required_role="executor",
            parent_task_id="t-root",
            status=0,
        )
    )
    aid = orch.spawn_agent("executor", "t-1")
    agent = orch.live_agents[aid]
    mem, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    agent.latent_mem = mem

    freed = []
    monkeypatch.setattr(
        latent_bridge.AgentMemoryBridge,
        "free",
        staticmethod(lambda m: freed.append(m)),
    )

    def _boom(*a, **kw):
        raise RuntimeError("pool full")

    monkeypatch.setattr(orch.memory_pool, "put", _boom)

    orch.messenger.push_event("completion_request", aid, {"task_id": "t-1", "result": "42"})
    _drain_events(orch)
    assert freed == [mem]
    orch.terminate()


def test_a5_cache_hit_releases_children_and_parent_notification_includes_borrowed(
    monkeypatch, tiny_model, tok
):
    monkeypatch.setenv("HIVE_LATENT", "full")
    orch = _make_orchestrator(tiny_model, tok)
    parent_id = orch.spawn_agent("decomposer", "t-root")
    parent = orch.live_agents[parent_id]

    for tid in ("t-sub", "t-borrowed", "t-orphan"):
        orch.task_graph.add_task(
            TaskNode(
                task_id=tid,
                description=f"Task {tid}",
                required_role="executor",
                parent_task_id="t-root" if tid != "t-orphan" else "t-sub",
                status=0,
            )
        )

    mem_borrowed, _, _ = kv.run(tiny_model, torch.tensor([[1, 2]], dtype=torch.long))
    mem_orphan, _, _ = kv.run(tiny_model, torch.tensor([[3, 4]], dtype=torch.long))
    orch.memory_pool.put("t-borrowed", mem_borrowed, parent_id="other-parent")
    orch.memory_pool.put("t-orphan", mem_orphan, parent_id="t-sub")
    orch.borrowed_tasks["t-root"] = ["t-borrowed"]

    # Cache hit on t-sub releases t-orphan from memory_pool and notifies parent
    class _HitStore(_NullMemoryStore):
        def get_success_cache(self, *a, **kw):
            return SimpleNamespace(
                hit={"outcome": "accepted", "result": "cached sub", "task_id": "t-donor"},
                hit_score=0.99,
                negative_count=0,
                cross_task_below_threshold=0,
            )

    orch.memory_store = _HitStore()
    sub_aid = orch.spawn_agent("executor", "t-sub", parent_id=parent_id)
    orch.task_graph.complete_task("t-borrowed")
    orch._kill_and_respawn(sub_aid, "t-sub", "executor", parent_id)
    assert not orch.memory_pool.has("t-orphan")

    _drain_events(orch)
    assert "t-borrowed" in parent.pending_latent_task_ids
    orch.terminate()


def test_missing_request_entity_note_school_trip():
    task_desc = (
        "A school trip has 45 students and 5 teachers. "
        "Train tickets cost 900 per person. Calculate the total train cost."
    )
    request_labels = ["45 students", "5 teachers", "900 per person"]

    note_missing = Orchestrator._missing_request_entity_note(
        "Total cost: 45 * 900 = 40,500.",
        task_desc,
        request_labels,
    )
    assert "5 teachers" in note_missing

    note_with_sum = Orchestrator._missing_request_entity_note(
        "Total cost: 50 * 900 = 45,000.",
        task_desc,
        request_labels,
    )
    assert note_with_sum == ""

    note_with_both = Orchestrator._missing_request_entity_note(
        "For 45 students and 5 teachers, total cost is 50 * 900 = 45,000.",
        task_desc,
        request_labels,
    )
    assert note_with_both == ""

    hospital_subtask = {
        "description": "Choose the cheaper transport between 3 cold-box vans and 2 refrigerated trucks.",
        "parent_task_id": "t-root",
    }
    hospital_labels = ["4 villages", "3 cold-box vans", "2 refrigerated trucks", "28,000 rupees per van"]
    note_hospital = Orchestrator._missing_request_entity_note(
        "3 cold-box vans cost 3 * 28,000 = 84,000 rupees.",
        hospital_subtask,
        hospital_labels,
    )
    assert note_hospital == ""


def test_judge_rejects_kv_in_code_note(tiny_model):
    mem, _, _ = kv.run(tiny_model, torch.tensor([[1, 2, 3]], dtype=torch.long))
    dummy_agent = SimpleNamespace(
        role="executor", warning_count=0, fail_reason="", task="Compute 2+2"
    )
    judge = Judge(llm_call_fn=lambda prompt: "VERDICT: accept")

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.decide(dummy_agent, "4", "text", code_note=mem, needs_deep_check=True)

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.decide(dummy_agent, "4", "text", code_note=mem.cache, needs_deep_check=True)

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique("4", "Compute 2+2", code_note=mem)

    with pytest.raises(TypeError, match="Judge isolation violation"):
        judge.deep_critique("4", "Compute 2+2", code_note=mem.cache)


def test_latent_step_energy_billing_and_telemetry(monkeypatch, tiny_model, tok):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    orch = _make_orchestrator(tiny_model, tok)
    aid = orch.spawn_agent("decomposer", "t-root")
    agent = orch.live_agents[aid]
    monkeypatch.setattr(agent, "decide", lambda *a, **kw: ("THINK", None))

    # Tick 1: 20 latent steps -> 20 // 16 = 1 marginal energy, remainder=4, total cost = 1 + 1 = 2
    monkeypatch.setenv("HIVE_LATENT_STEPS_DECOMPOSER", "20")
    orch._run_live_agents()
    assert orch._latent_step_energy_rem[aid] == 4
    assert orch.colony.energy_ledger["think_tick"] == 2

    # Tick 2: +35 latent steps -> cumulative 39 steps -> 39 // 16 = 2 marginal energy, remainder=7, cost = 1 + 2 = 3 (total 5)
    monkeypatch.setenv("HIVE_LATENT_STEPS_DECOMPOSER", "35")
    orch._run_live_agents()
    assert orch._latent_step_energy_rem[aid] == 7
    assert orch.colony.energy_ledger["think_tick"] == 5

    telemetry = orch._build_latent_telemetry()
    assert telemetry["forward_passes_total"] > 0
    assert telemetry["latent_steps_total"] == 55
    orch.terminate()



# --- baseline protection (re-audit 2026-12-15) -------------------------------

def test_entity_note_is_off_by_default(monkeypatch):
    monkeypatch.delenv("HIVE_ENTITY_NOTE", raising=False)
    assert Orchestrator._entity_note_enabled() is False
    monkeypatch.setenv("HIVE_ENTITY_NOTE", "0")
    assert Orchestrator._entity_note_enabled() is False
    monkeypatch.setenv("HIVE_ENTITY_NOTE", "1")
    assert Orchestrator._entity_note_enabled() is True


def test_entity_note_call_site_is_behind_the_flag():
    import inspect
    src = inspect.getsource(Orchestrator)
    call = src.index("entity_note = self._missing_request_entity_note(")
    guard = src.rfind("self._entity_note_enabled()", 0, call)
    assert guard != -1 and call - guard < 1500, "the note must only be built behind the flag"
    assert src.count("_missing_request_entity_note(") == 2   # the def and the one guarded call


def _lift_resolve_load_dtype():
    """main._resolve_load_dtype lifted from source: importing main.py pulls
    sentence_transformers / faiss and caches modules other tests rely on."""
    import ast
    import types
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")
    keep = [n for n in ast.parse(src).body
            if isinstance(n, ast.FunctionDef) and n.name == "_resolve_load_dtype"]
    assert len(keep) == 1, "main.py lost _resolve_load_dtype"
    ns = {"os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "main.py", "exec"), ns)
    return types.SimpleNamespace(**ns)


def test_dtype_defaults_to_fp16_and_auto_follows_the_gpu(monkeypatch):
    main = _lift_resolve_load_dtype()
    monkeypatch.delenv("HIVE_DTYPE", raising=False)
    assert main._resolve_load_dtype(torch)[0] is torch.float16
    monkeypatch.setenv("HIVE_DTYPE", "bf16")
    assert main._resolve_load_dtype(torch)[0] is torch.bfloat16
    monkeypatch.setenv("HIVE_DTYPE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main._resolve_load_dtype(torch)[0] is torch.float16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)
    assert main._resolve_load_dtype(torch)[0] is torch.float16          # T4: no native bf16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    assert main._resolve_load_dtype(torch)[0] is torch.bfloat16         # A100
    monkeypatch.delenv("HIVE_DTYPE")
    assert main._resolve_load_dtype(torch)[0] is torch.float16          # unset stays fp16 on an A100

    def old_torch(**kw):   # torch without the including_emulation kwarg
        if kw:
            raise TypeError("unexpected kwarg")
        return True
    monkeypatch.setenv("HIVE_DTYPE", "auto")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", old_torch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    assert main._resolve_load_dtype(torch)[0] is torch.float16
    monkeypatch.setenv("HIVE_DTYPE", "fp32")
    with pytest.raises(ValueError):
        main._resolve_load_dtype(torch)


def test_telemetry_reports_executor_mode_and_this_colonys_nonfinite_events(tiny_model, tok, monkeypatch):
    monkeypatch.setenv("HIVE_LATENT", "full")
    monkeypatch.setenv("HIVE_LATENT_EXECUTOR_MODE", "off")
    monkeypatch.setattr(latent_bridge, "NONFINITE_LOGIT_EVENTS", 5)
    orch = _make_orchestrator(tiny_model, tok)
    latent_bridge.NONFINITE_LOGIT_EVENTS += 2
    tel = orch._build_latent_telemetry()
    assert tel["mode"] == "full"
    assert tel["executor_latent_mode"] == "off"
    assert tel["nonfinite_logit_events"] == 2
    orch.terminate()


def test_ghost_tool_result_fallback_only_for_latent_thinkers():
    import ghost_extractor

    def agent(**kw):
        base = dict(agent_id="a1", role="executor", task="t", fail_reason="x", warning_count=0,
                    thought_process="", last_tool_result="TOOL OUTPUT 42", latent_think_steps=0,
                    latent_mem=None, thought_shadow="")
        base.update(kw)
        return SimpleNamespace(**base)

    text_ghost = ghost_extractor.extract(agent())
    assert "TOOL OUTPUT" not in str(text_ghost.get("thought_process") or "")
    assert "thought_shadow" not in text_ghost
    latent_ghost = ghost_extractor.extract(agent(latent_think_steps=12, thought_shadow="the cost"))
    assert "TOOL OUTPUT 42" in latent_ghost["thought_process"]
    assert latent_ghost["thought_shadow"] == "the cost"


def test_copy_check_tolerates_one_near_tie_flip_but_not_two_in_twenty():
    from latent import checks
    assert checks.COPY_TOP1_MIN == 0.95 and checks.TOP1_MIN == 0.99
    assert 19 / 20 >= checks.COPY_TOP1_MIN and 18 / 20 < checks.COPY_TOP1_MIN
