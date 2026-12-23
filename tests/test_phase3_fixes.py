"""Regression tests covering all Phase 3 audit items:
A1-A28, B12, B13, B20, C5, C6, C7, C12, C13, C17.
"""
import importlib
import json
import os
import pickle
import sys
import tempfile
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ghost_extractor
import tools
from _helpers import install_fake_ml_modules as _install_fake_ml_modules
from colony_state import AgentNode, ColonyState
from event_queue import Event, Messenger
from orchestrator import Orchestrator, TaskReservation
from task_graph import TaskGraph, TaskNode


class _NullMemoryStore:
    def write(self, record_type, text, metadata):
        return 1

    def get_success_cache(self, description, task_id=None):
        return None


def _make_orch(budget=1000, root_role="decomposer", spec=None):
    colony = ColonyState(initial_budget=budget, goal_embedding=np.ones(8, dtype=np.float32))
    graph = TaskGraph()
    msg = Messenger()
    orch = Orchestrator(colony, graph, msg, memory_store=_NullMemoryStore(), root_role=root_role)
    if spec is not None:
        orch.spec = spec
    return orch


def _make_live_agent(agent_id, task_id, role="executor", parent_id=None, task="Compute x"):
    return SimpleNamespace(
        agent_id=agent_id,
        task_id=task_id,
        role=role,
        parent_id=parent_id,
        task=task,
        warning_count=0,
        awaiting=None,
        spawn_closed=False,
        non_terminal_cycles=0,
        cycles_capped=False,
        thought_process="",
        fail_reason=None,
        forced_report_reason=None,
        last_tool_args=None,
        last_tool_result=None,
        ghost_context=None,
        KV_Cache=None,
        last_hidden_state=None,
        receive_tool_result=lambda tool, summary, ok: None,
    )


def _register_task_and_agent(orch, task_id, agent_id, description="Compute x",
                             role="executor", parent_id=None, parent_task_id=None,
                             status=1):
    t = TaskNode(
        task_id=task_id,
        description=description,
        parent_task_id=parent_task_id,
        required_role=role,
        status=status,
        agent_id=agent_id,
    )
    orch.task_graph.add_task(t)
    ag = AgentNode(
        agent_id=agent_id,
        role=role,
        status="running",
        parent_id=parent_id,
        task=description,
        task_id=task_id,
    )
    orch.colony.register_agent(ag)
    live = _make_live_agent(agent_id, task_id, role=role, parent_id=parent_id)
    orch.live_agents[agent_id] = live
    return t, ag, live


# ------------------------------------------------------------------ A1, A2, A4

def test_a1_executor_root_uses_executor_reservation():
    orch = _make_orch(budget=100, root_role="executor")
    orch.root_task_id = "root_0"
    _register_task_and_agent(orch, "root_0", "agent_root", role="executor")
    res = orch._reservation("root_0")
    assert res.kind == "executor"
    assert orch.task_energy_ceiling("root_0") == int(orch.TASK_CEILING_ATTEMPTS * orch.RESERVE_EXECUTOR)


def test_a2_task_too_large_checks_pre_conversion_ceiling_and_rolls_back():
    orch = _make_orch(budget=1000)
    orch.ADMISSION_CONTROL = True
    t, ag, live = _register_task_and_agent(orch, "t_big", "ag_big", role="executor")
    # Exceed pre-conversion ceiling (108): conversion must NOT run.
    orch.colony.task_energy_spent["t_big"] = 200
    ev = Event(
        type="failure_request",
        from_agent="ag_big",
        payload={"task_id": "t_big", "role": "executor", "parent_id": None,
                 "result": "TASK TOO LARGE: need to split"},
    )
    orch.handle_failure(ev)
    assert "t_big" in orch.abandoned_tasks
    assert "t_big" not in orch._admitted_conversions
    assert orch._reservation("t_big").kind == "executor"

    # When pre-conversion is OK, if spawn_agent fails after conversion, rollback!
    orch2 = _make_orch(budget=500)
    orch2.ADMISSION_CONTROL = True
    _register_task_and_agent(orch2, "t_rb", "ag_rb", role="executor")
    orch2.colony.task_energy_spent["t_rb"] = 10
    orig_spawn = orch2.spawn_agent
    orch2.spawn_agent = lambda *a, **kw: None
    orch2._last_spawn_refusal_reason = "admission"
    try:
        orch2.handle_failure(Event(
            type="failure_request",
            from_agent="ag_rb",
            payload={"task_id": "t_rb", "role": "executor", "parent_id": None,
                     "result": "TASK TOO LARGE: split"},
        ))
    finally:
        orch2.spawn_agent = orig_spawn
    assert "t_rb" not in orch2._admitted_conversions
    assert orch2._reservation("t_rb").kind == "executor"
    assert orch2.abandon_reasons["t_rb"] == "no energy to respawn"


def test_a4_admit_spawn_batch_accumulates_k():
    orch = _make_orch(budget=1000)
    orch.ADMISSION_CONTROL = True
    _register_task_and_agent(orch, "root_0", "ag_root", role="decomposer")
    res = orch._reservation("root_0")
    k1 = orch._admit_spawn_batch("root_0", ["executor", "executor"])
    assert k1 == 2 and res.k == 2 and res.spawned is True
    k2 = orch._admit_spawn_batch("root_0", ["executor"])
    assert k2 == 1 and res.k == 3


# ------------------------------------------------------------------ A3, A10, A22

def test_a3_topo_sort_prevents_overflow_forward_dependency_deadlock():
    orch = _make_orch(budget=2000)
    orch.MAX_SUBTASKS_ROOT = 2
    orch.root_task_id = "root_0"
    _register_task_and_agent(orch, "root_0", "ag_root", role="decomposer")
    # Batch size 3 exceeds cap=2, and item 0 depends on item 2 (which would have overflowed!)
    ev = Event(
        type="spawn_request",
        from_agent="ag_root",
        payload={
            "parent_id": "ag_root",
            "subtasks": [
                {"label": "first", "role": "executor", "task": "Summarize phase output",
                 "dependencies": ["prep"]},
                {"label": "mid", "role": "executor", "task": "Compute baseline check",
                 "dependencies": []},
                {"label": "prep", "role": "executor", "task": "Load initial raw inputs",
                 "dependencies": []},
            ],
        },
    )
    assert orch._handle_spawn_request(ev) is True
    # 'first' must be pushed to pending_overflow after 'prep' and 'mid' were spawned
    overflow = orch.pending_overflow.get("ag_root", [])
    assert len(overflow) == 1
    assert overflow[0]["label"] == "first"
    spawned_labels = {t.label for tid, t in orch.task_graph.tasks.items() if tid != "root_0"}
    assert spawned_labels == {"prep", "mid"}


def test_a3_deadlock_recovery_skips_abandoned_root_and_unsticks_cycles():
    orch = _make_orch(budget=1000)
    orch.root_task_id = "root_0"
    t_root, _, _ = _register_task_and_agent(orch, "root_0", "ag_root", role="decomposer", status=3)
    # Abandoned root must not trigger watchdog recovery
    orph = TaskNode(task_id="orph", description="blocked", status=0)
    orch.task_graph.add_task(orph)
    orph.in_degree = 1
    orch.handle_deadlock()
    assert orch.task_graph.tasks["orph"].status == 0

    # Active root with stale awaiting gate, then cyclic blocked pending task
    t_root.status = 1
    orch.colony.get_agent("ag_root").last_active = orch.tick_count
    orch.colony.get_agent("ag_root").awaiting = "children"
    orch.live_agents["ag_root"].awaiting = "children"
    orch.handle_deadlock()
    assert orch.live_agents["ag_root"].awaiting is None
    orch.handle_deadlock()
    assert orch.task_graph.tasks["orph"].status == 3
    assert orch.abandon_reasons["orph"] == "deadlock"


def test_a10_a22_single_spawn_validated_and_bad_deps_safe():
    orch = _make_orch(budget=1000, spec={"raw_text": "Part A. Part B.", "goal": "Goal"})
    orch.root_task_id = "root_0"
    _register_task_and_agent(orch, "root_0", "ag_root", role="decomposer")
    # Non-string task inside batch is safely skipped, string dep "step_missing" is not char-split
    ev = Event(
        type="spawn_request",
        from_agent="ag_root",
        payload={
            "parent_id": "ag_root",
            "subtasks": [
                {"role": "executor", "task": 12345, "dependencies": "abc"},
                {"role": "executor", "task": "Real single subtask", "dependencies": "nonexistent_label"},
            ],
        },
    )
    assert orch._handle_spawn_request(ev) is True
    # Also single-subtask payload runs through the unified pipeline (non-string ignored cleanly)
    ev2 = Event(
        type="spawn_request",
        from_agent="ag_root",
        payload={"parent_id": "ag_root", "task": {"bad": 1}, "dependencies": 999},
    )
    assert orch._handle_spawn_request(ev2) is True


# ------------------------------------------------------------------ A5, A6, A7, A8

def test_a5_route_events_drops_stale_and_wrong_owner():
    orch = _make_orch(budget=1000)
    t, _, _ = _register_task_and_agent(orch, "t1", "ag_new", role="executor", status=2)
    t.result = "keep me"
    calls = []
    orch.handle_completion = lambda e: calls.append(("comp", e))
    orch.handle_failure = lambda e: calls.append(("fail", e))
    orch._route_events([
        Event(type="completion_request", from_agent="ag_new", payload={"task_id": "t1", "result": "bad"}),
        Event(type="failure_request", from_agent="ag_old", payload={"task_id": "t1", "result": "DIE"}),
    ])
    assert calls == []
    assert t.status == 2 and t.result == "keep me"


def test_a6_task_graph_never_resurrects_or_overwrites_completed():
    tg = TaskGraph()
    done_parent = TaskNode(task_id="p", description="done", status=2)
    tg.add_task(done_parent)
    child = TaskNode(task_id="c", description="c", dependencies=["p"])
    tg.add_task(child)
    assert "c" not in done_parent.dependents

    tg2 = TaskGraph()
    a = TaskNode(task_id="a", description="a", status=1)
    b = TaskNode(task_id="b", description="b", status=2, dependencies=["a"])
    tg2.add_task(a)
    tg2.add_task(b)
    assert tg2.complete_task("b") == []
    tg2.fail_task("a")
    assert b.status == 2  # not overwritten by cascade fail


def test_a7_all_reused_spawn_delivers_parent_notification_before_unwaiting():
    orch = _make_orch(budget=1000)
    orch.root_task_id = "root_0"
    _register_task_and_agent(orch, "root_0", "ag_root", role="decomposer")
    done = TaskNode(task_id="done_1", description="Compute total revenue across 12 months",
                    parent_task_id="other_branch", status=2, result="Total revenue = 12000")
    orch.task_graph.add_task(done)
    orch.embed_model = SimpleNamespace(encode=lambda text, **kw: np.ones(8, dtype=np.float32))
    done.description_embedding = np.ones(8, dtype=np.float32)

    orch.live_agents["ag_root"].awaiting = "children"
    ev = Event(
        type="spawn_request",
        from_agent="ag_root",
        payload={"parent_id": "ag_root",
                 "subtasks": [{"role": "executor",
                               "task": "Compute total revenue across 12 months"}]},
    )
    orch.handle_spawn(ev)
    assert orch.live_agents["ag_root"].awaiting is None
    assert "Total revenue = 12000" in orch.live_agents["ag_root"].thought_process
    assert all(e.type != "parent_notification" for e in orch.messenger._events)
    # A27: repeated reuse of already-borrowed task does not queue a duplicate notification
    orch._reuse_existing_task("done_1", "root_0", "ag_root")
    assert all(e.type != "parent_notification" for e in orch.messenger._events)


def test_a8_watchdog_sets_fail_reason_and_unblock_refreshes_last_active():
    orch = _make_orch(budget=1000)
    orch.root_task_id = "root_0"
    t, ag, _ = _register_task_and_agent(orch, "root_0", "ag_root", role="executor", status=1)
    orch.tick_count = 50
    ag.last_active = 1
    orch.handle_deadlock()
    assert ag.fail_reason and "Deadlock watchdog" in ag.fail_reason

    # _refresh_unblocked_agents updates last_active
    ag.last_active = 1
    t_dep = TaskNode(task_id="d", description="dep", status=1, agent_id="ag_root")
    orch._refresh_unblocked_agents([t_dep])
    assert ag.last_active == 50


# ------------------------------------------------------------------ A9, A11, A20, A24

def test_a9_a11_a20_a24_math_grounding_and_critique():
    orch = _make_orch(
        budget=1000,
        spec={"raw_text": "1) Find fee. 2) Find schedule. Base is 45.", "supplies_data": True},
    )
    assert orch._claim_matches(5, 4) is False
    assert orch._claim_matches(2.7, 1.7) is False
    assert orch._claim_matches(0.3, 0.1 + 0.2) is True
    assert orch._claim_matches(150.0, 150.4) is True

    # A20: Leading parenthesis
    claims = orch._arith_claims("(45 + 5) * 900 = 45,000")
    assert claims and any(orch._claim_matches(claims[0][1], v) for v in claims[0][3])

    # A11: tool output & child grounding reach _critique_unfounded
    orch.root_task_id = "root_0"
    t_root = TaskNode(task_id="root_0", description="Root", status=1)
    t_child = TaskNode(task_id="c1", description="1) Find fee.", parent_task_id="root_0",
                       status=2, result="Fee is 750")
    t_b = TaskNode(task_id="b1", description="2) Find schedule.", parent_task_id="other",
                   status=2, result="Schedule uses 30 days")
    orch.task_graph.add_task(t_root)
    orch.task_graph.add_task(t_child)
    orch.task_graph.add_task(t_b)
    orch.borrowed_tasks["root_0"] = ["b1"]
    note = orch._critique_unfounded("750 * 2 = 1500 is wrong", "Result uses computed values",
                                    task_id="root_0", tool_output="Output: 888")
    assert note is None

    # A24: 0/1 excluded from pool; hedging checked before built; a == b allowed
    spec = {"raw_text": "We have 10 plots at 500 each.", "supplies_data": True}
    orch2 = _make_orch(budget=1000, spec=spec)
    orch2.task_graph.add_task(TaskNode(task_id="t1", description="Cost per plot", status=1))
    estimates = []
    ungrounded = orch2._ungrounded_figures(
        "Maybe ~11 as a rough estimate. Doubling gives 100 and 250000.",
        "t1",
        estimates_out=estimates,
    )
    assert 11 not in ungrounded and any("11" in str(e) for e in estimates)
    assert 100 not in ungrounded  # 10 * 10 = 100 allowed


# ------------------------------------------------------------------ A12-A19, A21, A23, A25-A28


def test_a12_a13_main_env_and_profile(monkeypatch, tmp_path):
    env_at_import = []
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK", raising=False)
    _install_fake_ml_modules(monkeypatch, env_log=env_at_import)
    monkeypatch.delitem(sys.modules, "main", raising=False)

    # Trigger module execution cleanly with fake heavy deps
    main_module = importlib.import_module("main")
    try:
        assert env_at_import and all(x == ("1", "1") for x in env_at_import)
        assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
        assert os.environ.get("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK") == "1"
        assert not hasattr(main_module, "LOCAL_MODEL_DIR")
        assert not hasattr(main_module, "_ensure_local_model")
        monkeypatch.setenv("HIVE_BASE_REVISION", "  ")
        assert main_module._base_revision_from_env() is None
        monkeypatch.setenv("HIVE_ADAPTER_PATH", "  ")
        assert os.path.basename(main_module._adapter_path_from_env()) == "adapter"
        bad_meta = tmp_path / "adapter_meta.json"
        bad_meta.write_text("{broken json", encoding="utf-8")
        # Must not raise on corrupt adapter_meta.json
        main_module._check_serving_profile(str(tmp_path), SimpleNamespace())
    finally:
        monkeypatch.delitem(sys.modules, "main", raising=False)


def test_a14_a15_merge_and_respawn_rollback():
    orch = _make_orch(budget=1000)
    assert orch.merge_agents() == []

    t, ag, _ = _register_task_and_agent(orch, "t_a15", "ag_1", description="orig task", role="executor")
    orch.spawn_agent = lambda *a, **kw: None
    orch._last_spawn_refusal_reason = "admission"
    orch._kill_and_respawn("ag_1", "t_a15", "executor", None)
    assert "t_a15" not in orch.respawn_counts
    assert t.description == "orig task"
    assert orch.abandon_reasons["t_a15"] == "no energy to respawn"


def test_a16_a17_tool_role_and_injection_debit():
    orch = _make_orch(budget=1000)
    _, _, live_d = _register_task_and_agent(orch, "t_d", "ag_d", role="decomposer")
    ev_tool = Event(type="tool_request", from_agent="ag_d",
                    payload={"tool_name": "run_code", "args": {"code_string": "print(1)"}})
    assert orch._tool_request_allowed(ev_tool) is False
    assert live_d.non_terminal_cycles == 1

    orch = _make_orch(budget=1000)
    _, _, live_e = _register_task_and_agent(orch, "t_e", "ag_e", role="executor")
    live_e.receive_tool_result = lambda name, summ, ok: setattr(
        live_e, "thought_process", live_e.thought_process + ("x" * 250))
    orch.handle_tool_request(Event(
        type="tool_request", from_agent="ag_e",
        payload={"tool_name": "verify_math", "args": {"expression": "2 + 2 == 4"}},
    ))
    assert orch.colony.energy_ledger.get("tool_injection", 0) >= 2
    assert all(e.type != "tool_response" for e in orch.messenger._events)


def test_a21_a23_mark_replaced_children():
    orch = _make_orch(budget=1000)
    rows = [
        {"task": "Calculate annual water volume", "status": "completed", "label": "water", "reused": False},
        {"task": "Calculate annual water volume", "status": "abandoned", "label": "water", "reused": True},
    ]
    orch._mark_replaced_children(rows)
    assert rows[1]["status"] == "replaced"


def test_a25_a26_a28_budget_terminate_messenger_and_colony_snapshot():
    orch = _make_orch(budget=250)
    orch.phaser = SimpleNamespace(
        parse_problem=lambda spec_str, goal_only=False: {
            "colony_budget": 0, "goal": "Solve X", "raw_text": spec_str,
            "requirements": [], "constraints": [],
        },
        estimate_complexity=lambda spec: spec,
    )
    orch.initialize_colony("Solve X")
    assert orch.colony.starting_budget == 250
    assert not hasattr(orch, "energy_map")

    orch2 = _make_orch(budget=500, root_role="executor")
    orch2.root_task_id = "r0"
    t_r, _, _ = _register_task_and_agent(orch2, "r0", "ag_r", role="executor", status=3)
    t_r.result = "[ABANDONED after 1 attempt(s)]"
    orch2.abandoned_tasks.add("r0")
    orch2.abandon_reasons["r0"] = "attempt cap"
    orch2.hit_tick_ceiling = True
    ans = orch2.terminate()
    assert "reached the" in ans and "[ABANDONED" not in ans

    m = Messenger()
    m.push_event("tool_request", "ag_1", {"tool_name": "run_code"})
    ev = m.drain()[0]
    assert "requirements" in ev.payload and ev.payload["tool_name"] == "run_code"

    cs = ColonyState(initial_budget=100, goal_embedding=[1, 2, 3])
    snap = cs.get_snapshot()
    assert snap["goal_shape"] is None
    p = AgentNode(agent_id="p", role="decomposer", status="running", parent_id=None, task="root")
    d = AgentNode(agent_id="d", role="decomposer", status="running", parent_id="p", task="child", children=["c1", "c1"])
    p.children.append("c1")
    cs.register_agent(p)
    cs.register_agent(d)
    cs.unregister_agent("d")
    assert p.children.count("c1") == 1


# ------------------------------------------------------------------ B12, B13, B20

def test_b12_b13_b20_memory_store_and_ghost_extractor(monkeypatch, tmp_path):
    _install_fake_ml_modules(monkeypatch)
    monkeypatch.delitem(sys.modules, "memory_state", raising=False)
    memory_state = importlib.import_module("memory_state")
    try:
        class FakeEmbed:
            def encode(self, text, **kwargs):
                return np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)

        store = memory_state.MemoryStore(
            ghost_persist_path=str(tmp_path / "ghosts"),
            embedding_dim=4,
            embed_model=FakeEmbed(),
        )
        vec = store._embed("hello")
        assert vec.shape == (1, 4) and abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5

        before = len(store.ghost_metadata)
        with pytest.raises(TypeError):
            store.write("ghost", "bad", {"bad_obj": object()})
        assert len(store.ghost_metadata) == before

        assert store.write("ghost", "good task", {"reason": "x"}) == 0
        hits = store.query("good task", "ghost", top_k=None)
        assert len(hits) == 1
        hits[0]["metadata"]["reason"] = "mutated"
        assert store.ghost_metadata[0]["reason"] == "x"

        store.save_ghosts()
        reloaded = memory_state.MemoryStore(
            ghost_persist_path=str(tmp_path / "ghosts"),
            embedding_dim=4,
            embed_model=FakeEmbed(),
        )
        assert reloaded._ghost_next_id >= 1
        assert len(reloaded.ghost_metadata) == 1
    finally:
        monkeypatch.delitem(sys.modules, "memory_state", raising=False)

    # B13 + B20: ghost_extractor SEMANTIC_DRIFT & fallbacks
    dead = SimpleNamespace(
        agent_id="ag_z",
        task_id="t_z",
        role="executor",
        task=None,
        thought_process="Step 1\nStep 2",
        warning_count=3,
        fail_reason="fell off topic " * 50,
    )
    rec = ghost_extractor.extract(dead, verdict={"verdict": "execute", "tier": 2})
    assert rec["failure_type"] == ghost_extractor.SEMANTIC_DRIFT
    assert len(rec["failure_reason"]) <= 400
    assert rec["task"] == ""


# ------------------------------------------------------------------ C5, C6, C7, C12, C13, C17

def test_c_tools_hardening(tmp_path, monkeypatch):
    # C5/C12: _validate_int_arg rejects bool and fractional float
    with pytest.raises(ValueError, match="got bool"):
        tools._validate_int_arg("n", True, 0, 100, 10)
    with pytest.raises(ValueError, match="non-integer float"):
        tools._validate_int_arg("n", 1.5, 0, 100, 10)
    assert tools._validate_int_arg("n", 2.0, 0, 100, 10) == 2

    # C17: verify_math close float equality
    res_math = tools.ToolRegistry.execute(
        "verify_math", {"expression": "0.1 + 0.2 == 0.3"}, domain="Science"
    )
    assert res_math["status"] == "success" and "TRUE" in str(res_math["data"]).upper()

    # C12: write_file reserved Windows name rejected even if extension added
    monkeypatch.setattr(tools, "SAFE_WRITE_ROOT", str(tmp_path))
    res_dev = tools.ToolRegistry.write_file("CON.txt", "hello")
    assert res_dev["status"] == "error"

    # C5/C6/C17: run_code blocked internally when called directly on restricted sub-domain
    res_blk = tools.ToolRegistry.run_code(
        "print(1)", domain="Legal & Compliance Analysis > Corporate Law (Focus: Contracts)"
    )
    assert res_blk["status"] == "error" and "not permitted" in res_blk.get("message", "").lower()

    # C12/C6: query_dataframe summary runs inside sandbox and returns shape=(2, 2)
    monkeypatch.setattr(tools, "SAFE_READ_ROOT", str(tmp_path))
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,10\n2,20\n", encoding="utf-8")
    res_df = tools.ToolRegistry.query_dataframe(str(csv_file), action="summary")
    assert res_df["status"] == "success" and res_df["data"]["shape"] == (2, 2)
