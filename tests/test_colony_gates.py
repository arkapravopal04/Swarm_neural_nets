"""Colony gate harness (TRAINING_SPEC §10 G4-G6): the executor-root option
G4 runs on, and the P1 root-split count the bench summary records."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bench_runner  # noqa: E402
from colony_state import ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402


def _orch(**kw):
    return Orchestrator(ColonyState(initial_budget=500, goal_embedding=None), TaskGraph(), Messenger(), **kw)


@pytest.mark.parametrize("role", ["decomposer", "executor"])
def test_root_role_sets_the_root_task_and_its_agent(role):
    orch = _orch(root_role=role)
    orch.initialize_colony("A 230 V heater draws 10 A. What is its power in watts?")
    root = orch.task_graph.tasks[orch.root_task_id]
    assert root.required_role == role
    agent = orch.colony.get_agent(root.agent_id)
    assert agent is not None and agent.role == role and agent.generation == 0


def test_default_root_is_still_a_decomposer():
    assert _orch().root_role == "decomposer"


def test_unknown_root_role_is_refused():
    with pytest.raises(ValueError):
        _orch(root_role="verifier")


def test_summary_counts_the_roots_children():
    graph = TaskGraph()
    graph.add_task(TaskNode(task_id="root", description="q", required_role="decomposer"))
    graph.add_task(TaskNode(task_id="a", description="part a", required_role="executor", parent_task_id="root"))
    graph.add_task(TaskNode(task_id="b", description="part b", required_role="decomposer", parent_task_id="root"))
    graph.add_task(TaskNode(task_id="c", description="part of b", required_role="executor", parent_task_id="b"))
    orch = SimpleNamespace(task_graph=graph, root_task_id="root", colony=None, spec={})
    row = bench_runner._summary({"id": "T3-01", "tier": 3}, orch, "ok", 1.0, None)
    assert row["root_children"] == ["executor", "decomposer"]


def test_summary_survives_a_colony_that_never_built():
    row = bench_runner._summary({"id": "T3-01"}, None, "error", 0.0, None, error="boom")
    assert row["root_children"] == []


def test_school_check_finds_all_four_parts_in_a_right_answer():
    import colony_gates
    right = ("Take the bus: 40,000 rupees against 900 x 50 = 45,000 for the train. Meals cost about "
             "12,500 rupees a day, under the 15,000 limit. Make 5 groups of 9 students, one teacher each. "
             "If a student falls ill, a teacher takes them to a doctor and calls the parents.")
    assert all(f(right) for f in colony_gates.SCHOOL_CHECKS.values())


def test_school_check_flags_the_wrong_transport_and_groups():
    import colony_gates
    wrong = ("Take the train: 900 x 45 = 40,500 rupees. Meals cost 16,000 rupees a day. "
             "Make 9 groups of 5. If a student is ill, call a doctor.")
    flags = {k: bool(f(wrong)) for k, f in colony_gates.SCHOOL_CHECKS.items()}
    assert not flags["transport: the bus"] and not flags["groups: 5 groups of 9"]
    assert not flags["meals: a daily figure under 15,000"]


class _NoChildrenSynth:
    """What Synthesizer.run returns for a root with no children."""
    def run(self, *a, **k):
        return "No subtask results were produced -- there is nothing to synthesize."


def _executor_root():
    # Stand-in model and tokeniser: the orchestrator only builds live agents when it has both.
    orch = _orch(root_role="executor", synthesizer=_NoChildrenSynth(), model=object(), tokeniser=object())
    orch.initialize_colony("A 230 V heater draws 10 A. What is its power in watts?")
    agent_id = orch.task_graph.tasks[orch.root_task_id].agent_id
    return orch, orch.live_agents[agent_id]


def test_a_promoted_executor_root_returns_its_own_report():
    orch, agent = _executor_root()
    agent.report("The power is 230 x 10 = 2300 W.")
    orch._route_events(orch.messenger.drain())
    assert orch.colony.results.get("final_spec") == "The power is 230 x 10 = 2300 W."


def test_an_executor_root_is_respawned_not_converted_on_task_too_large():
    orch, agent = _executor_root()
    agent.die("TASK TOO LARGE: it mixes 2 separate tasks (power, cost).")
    orch._route_events(orch.messenger.drain())
    root = orch.task_graph.tasks[orch.root_task_id]
    assert root.required_role == "executor"
    assert orch.colony.verdict_counts.get("executor_root_conversion_refused") == 1
    assert not [t for t in orch.task_graph.tasks.values() if t.parent_task_id == orch.root_task_id]


def test_an_executor_root_is_not_offered_task_too_large():
    orch, agent = _executor_root()
    assert "TASK TOO LARGE" not in agent._build_prompt(["decomposer", "executor"], ["run_code"], [])


def test_built_on_results_are_the_tasks_dependencies_and_children():
    orch = _orch()
    g = orch.task_graph
    g.add_task(TaskNode(task_id="root", description="plan", required_role="decomposer"))
    g.add_task(TaskNode(task_id="a", description="count badges", status=2, result="246 badges", parent_task_id="root"))
    g.add_task(TaskNode(task_id="b", description="split rooms", status=1, parent_task_id="root"))  # not accepted
    g.add_task(TaskNode(task_id="x", description="elsewhere", status=2, result="99", parent_task_id="a"))  # grandchild
    assert orch._built_on_results("root") == ["count badges: 246 badges"]


def test_an_abandoned_executor_root_returns_its_last_report_without_the_banner():
    orch, agent = _executor_root()
    orch.last_partial_result[orch.root_task_id] = "The power is 2300 W."
    orch.abandoned_tasks.add(orch.root_task_id) if isinstance(orch.abandoned_tasks, set) \
        else orch.abandoned_tasks.append(orch.root_task_id)
    orch.task_graph.tasks[orch.root_task_id].result = "[ABANDONED after 4 attempt(s) -- attempt cap.]"
    answer = str(orch.terminate())
    assert "The power is 2300 W." in answer and "ABANDONED" not in answer


T3_01 = ("Minimize f(x,y) = (x-2)^2 + 4(y-1)^2 subject to x+y = 1 and x,y >= 0. Return the "
         "minimum function value, not the minimizing coordinates.")


def _t3_01(monkeypatch, serving_mode, tool_result):
    if serving_mode:
        monkeypatch.setenv("HIVE_SERVING", serving_mode)
    else:
        monkeypatch.delenv("HIVE_SERVING", raising=False)
    orch = _orch()
    orch.spec = {"raw_text": T3_01, "supplies_data": True}
    orch.task_graph.add_task(TaskNode(task_id="q", description=T3_01, agent_id="a", status=1))
    node = SimpleNamespace(last_tool_result=tool_result)
    return orch._ungrounded_figures("The minimum function value is 3.2.", "q",
                                    tool_output=orch._clean_tool_output(node))


def test_v2_a_figure_the_agents_own_code_printed_is_grounded(monkeypatch):
    # Gate run T3-01: scipy printed 3.2, the REPORT said 3.2, and it was listed
    # as "from nowhere" three times.
    assert _t3_01(monkeypatch, "v2", "[TOOL RESULT - run_code]: SUCCESS: 3.2") == []


def test_v2_a_failed_tool_call_grounds_nothing(monkeypatch):
    crash = "[TOOL RESULT - run_code]: ERROR (script_crash): CRASH VERDICT: TypeError: 3.2"
    assert _t3_01(monkeypatch, "v2", crash) == ["3.2"]


def test_legacy_still_keeps_tool_output_out_of_the_grounding(monkeypatch):
    assert _t3_01(monkeypatch, None, "[TOOL RESULT - run_code]: SUCCESS: 3.2") == ["3.2"]


def test_v2_report_wiring_reads_the_live_agents_tool_output(monkeypatch):
    # The orchestrator must take the printout from the LIVE agent: the colony's
    # registry record has no last_tool_result (gate run T3-01, second try).
    monkeypatch.setenv("HIVE_SERVING", "v2")
    from judge import Judge
    prompts = []
    orch = _orch(root_role="executor", synthesizer=_NoChildrenSynth(), model=object(),
                 tokeniser=object(),
                 judge=Judge(llm_call_fn=lambda p: prompts.append(p) or " VERDICT: accept"))
    orch.initialize_colony(T3_01)
    orch.spec = {"raw_text": T3_01, "supplies_data": True}
    agent = orch.live_agents[orch.task_graph.tasks[orch.root_task_id].agent_id]
    agent.last_tool_result = "[TOOL RESULT - run_code]: SUCCESS: 3.2"
    agent.last_tool_args = {"code_string": "print(3.2)"}
    agent.report("The minimum function value is 3.2.")
    orch._route_events(orch.messenger.drain())
    assert prompts, "the REPORT never reached the critique"
    assert "FIGURES TO CHECK" not in prompts[-1]
    assert "CODE THE AGENT RAN PRINTED: SUCCESS: 3.2" in prompts[-1]
    assert "THAT CODE:\nprint(3.2)" in prompts[-1]


def test_a_failed_call_shows_no_code(monkeypatch):
    orch, agent = _executor_root()
    agent.last_tool_result = "[TOOL RESULT - run_code]: ERROR (script_crash): CRASH VERDICT: x"
    agent.last_tool_args = {"code_string": "print(1/0)"}
    assert orch._tool_code_for_critique(agent) is None


def _tool_event(agent_id, code):
    from event_queue import Event
    ev = Event(type="tool_request", from_agent=agent_id)
    ev.payload.update({"agent_id": agent_id, "tool_name": "run_code", "args": {"code_string": code}})
    return ev


def test_the_code_is_recorded_with_its_result_not_at_dispatch(monkeypatch):
    import orchestrator as orch_mod
    orch, agent = _executor_root()
    monkeypatch.setattr(orch_mod.ToolRegistry, "execute",
                        staticmethod(lambda *a, **k: {"status": "success", "output": "0.24"}))
    orch.handle_tool_request(_tool_event(agent.agent_id, "print(F(3, 5) * F(2, 5))"))
    assert agent.last_tool_args == {"code_string": "print(F(3, 5) * F(2, 5))"}
    # Reviewer case: a corrected call the energy ceiling skips never ran, so
    # the critique must keep seeing the code that printed 0.24.
    monkeypatch.setattr(orch, "_tool_round_would_cross_ceiling", lambda *a: True)
    orch.handle_tool_request(_tool_event(agent.agent_id, "print(F(3, 5) * F(2, 4))"))
    assert agent.last_tool_args == {"code_string": "print(F(3, 5) * F(2, 5))"}


def test_a_call_without_code_shows_no_code():
    orch, agent = _executor_root()
    agent.last_tool_result = "[TOOL RESULT - verify_math]: SUCCESS: True"
    agent.last_tool_args = {"expression": "2 + 2 = 4", "mode": "computational"}
    assert orch._tool_code_for_critique(agent) is None


# --- Phase 3 (Tickets T3.1 + T3.2): latent_ab & watch_tower_gate -----------

def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(__import__("json").dumps(row) + "\n")


def _default_mode(run_dir):
    name = Path(run_dir).name
    return "off" if name.startswith(("off", "base")) else "full"


def _make_ab_run(run_dir, items):
    summary_rows = []
    answer_rows = []
    for it in items:
        summary_rows.append({
            "id": it["id"],
            "status": it.get("status", "ok"),
            "forward_passes_total": it.get("forward_passes_total", 10),
            "peak_vram_mb": it.get("peak_vram_mb"),
            "peak_agent_kv_slots": it.get("peak_agent_kv_slots", 0),
            "oom_fallbacks": it.get("oom_fallbacks", 0),
            "latent_steps_total": it.get("latent_steps_total", 0),
            "text_think_tokens_total": it.get("text_think_tokens_total", 0),
            "tier3_accept": it.get("tier3_accept", 1),
            "tier3_reject": it.get("tier3_reject", 0),
            **({"nonfinite_logit_events": it["nonfinite_logit_events"]} if "nonfinite_logit_events" in it else {}),
            **({"telemetry_error": it["telemetry_error"]} if "telemetry_error" in it else {}),
            "latent_mode": it.get("latent_mode", _default_mode(run_dir)),
        })
        answer_rows.append({"id": it["id"], "answer": it["answer"]})
    _write_jsonl(run_dir / "summary.jsonl", summary_rows)
    _write_jsonl(run_dir / "answers.jsonl", answer_rows)


def _stub_ab_grader(responses):
    return {r["id"]: float(r["answer"]) for r in responses}


def test_evaluate_latent_ab_pass(tmp_path):
    import colony_gates

    arm_dir = tmp_path / "full"
    base_dir = tmp_path / "off"
    _make_ab_run(arm_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 10, "peak_vram_mb": 0.0,
         "peak_agent_kv_slots": 400, "oom_fallbacks": 0,
         "latent_steps_total": 32, "text_think_tokens_total": 0, "tier3_accept": 2, "tier3_reject": 0},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 12, "peak_vram_mb": 0.0,
         "peak_agent_kv_slots": 400, "oom_fallbacks": 0,
         "latent_steps_total": 28, "text_think_tokens_total": 0, "tier3_accept": 1, "tier3_reject": 1},
    ])
    _make_ab_run(base_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 24, "peak_vram_mb": 0.0,
         "peak_agent_kv_slots": 1000, "oom_fallbacks": 0,
         "latent_steps_total": 0, "text_think_tokens_total": 400, "tier3_accept": 1, "tier3_reject": 1},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 26, "peak_vram_mb": 0.0,
         "peak_agent_kv_slots": 1000, "oom_fallbacks": 0,
         "latent_steps_total": 0, "text_think_tokens_total": 450, "tier3_accept": 1, "tier3_reject": 1},
    ])

    res = colony_gates.evaluate_latent_ab([arm_dir], [base_dir], grader=_stub_ab_grader)
    assert res["passed"] is True
    assert res["checks"] == {
        "items_matched": True,
        "coverage": True,
        "latent_mode": True,
        "error_rows": True,
        "nonfinite_logits": True,
        "telemetry_ok": True,
        "score": True,
        "fwd_ratio": True,
        "vram_ratio": True,
        "oom_fallbacks": True,
    }
    assert res["score_diff_pp"] == pytest.approx(0.0)
    assert res["fwd_ratio"] == pytest.approx(11.0 / 25.0)
    assert res["arm"]["latent_steps_total"] == pytest.approx(30.0)
    assert res["base"]["text_think_tokens_total"] == pytest.approx(425.0)
    assert res["arm"]["tier3_accept_rate"] == pytest.approx(0.75)


def test_evaluate_latent_ab_fail_score_drop(tmp_path):
    import colony_gates

    arm_dir = tmp_path / "full"
    base_dir = tmp_path / "off"
    _make_ab_run(arm_dir, [
        {"id": "q1", "answer": "0.0", "forward_passes_total": 10},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 10},
    ])
    _make_ab_run(base_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 25},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 25},
    ])

    res = colony_gates.evaluate_latent_ab([arm_dir], [base_dir], grader=_stub_ab_grader)
    assert res["passed"] is False
    assert res["checks"]["score"] is False
    assert res["score_diff_pp"] == pytest.approx(-50.0)
    assert res["checks"]["fwd_ratio"] is True


def test_evaluate_latent_ab_fail_fwd_ratio(tmp_path):
    import colony_gates

    arm_dir = tmp_path / "full"
    base_dir = tmp_path / "off"
    _make_ab_run(arm_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 20},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 20},
    ])
    _make_ab_run(base_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 25},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 25},
    ])

    res = colony_gates.evaluate_latent_ab([arm_dir], [base_dir], grader=_stub_ab_grader)
    assert res["passed"] is False
    assert res["checks"]["fwd_ratio"] is False
    assert res["fwd_ratio"] == pytest.approx(0.80)
    assert res["checks"]["score"] is True


def test_evaluate_latent_ab_fail_oom_and_cli_exit_codes(tmp_path, monkeypatch, capsys):
    import colony_gates

    arm_dir = tmp_path / "full"
    base_dir = tmp_path / "off"
    _make_ab_run(arm_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 10, "peak_agent_kv_slots": 400, "oom_fallbacks": 1},
    ])
    _make_ab_run(base_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 25, "peak_agent_kv_slots": 1000, "oom_fallbacks": 0},
    ])

    res = colony_gates.evaluate_latent_ab([arm_dir], [base_dir], grader=_stub_ab_grader)
    assert res["passed"] is False
    assert res["checks"]["oom_fallbacks"] is False
    assert res["oom_fallbacks"] == 1

    # CLI exit code check: 1 on FAIL, 0 on PASS
    monkeypatch.setattr(colony_gates, "grade", _stub_ab_grader)
    rc_fail = colony_gates.main(["latent_ab", "--arm", str(arm_dir), "--base", str(base_dir)])
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "Condition 1 GATE: FAIL" in out_fail

    _make_ab_run(arm_dir, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 10, "peak_agent_kv_slots": 400, "oom_fallbacks": 0},
    ])
    rc_pass = colony_gates.main(["latent_ab", "--arm", str(arm_dir), "--base", str(base_dir)])
    assert rc_pass == 0
    out_pass = capsys.readouterr().out
    assert "Condition 1 GATE: PASS" in out_pass


def _tiny_cpu_qwen3(seed=0):
    import copy
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=512,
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


class _TinyGateTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [(ord(ch) % 400) + 16 for ch in text]


_GOOD_SCHOOL_ANSWER = (
    "Take the bus: 40,000 rupees beats 900 x 50 = 45,000 for the train. "
    "Meals cost 12,500 rupees per day, staying under 15,000. "
    "Split into 5 groups of 9 students with one teacher each. "
    "If a student falls ill, a teacher takes them to a doctor and notifies parents."
)


def test_watch_tower_gate_pass_and_json_output(tmp_path, monkeypatch):
    import json
    from latent import watch_tower_gate

    monkeypatch.setenv("HIVE_LATENT", "off")
    monkeypatch.setenv("HIVE_SERVING", "legacy")
    model = _tiny_cpu_qwen3(seed=0)
    tok = _TinyGateTokenizer()
    seen_env = {}

    def fake_canaries(items, out_dir):
        seen_env["latent"] = os.environ.get("HIVE_LATENT")
        seen_env["serving"] = os.environ.get("HIVE_SERVING")
        seen_env["ids"] = [it["id"] for it in items]
        return [
            {"id": "canary-school", "status": "ok", "oom_fallbacks": 0, "answer": _GOOD_SCHOOL_ANSWER},
            {"id": "canary-garden", "status": "ok", "oom_fallbacks": 0, "answer": "Allocate 12 plots fairly."},
        ]

    out_json = tmp_path / "gate_pass.json"
    verdict = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=out_json,
        fast=False,
        run_canaries_fn=fake_canaries,
    )
    assert verdict["passed"] is True
    assert verdict["stage_a"]["passed"] is True
    assert verdict["stage_b"]["passed"] is True
    assert verdict["stage_c"]["passed"] is True
    assert seen_env == {
        "latent": "full",
        "serving": "v2",
        "ids": ["canary-school", "canary-garden"],
    }
    # Env restored after Stage C
    assert os.environ.get("HIVE_LATENT") == "off"
    assert os.environ.get("HIVE_SERVING") == "legacy"
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
    assert set(["passed", "stage_a", "stage_b", "stage_c", "elapsed_s"]).issubset(loaded.keys())


def test_watch_tower_gate_fail_school_check_and_oom(tmp_path):
    import json
    from latent import watch_tower_gate

    model = _tiny_cpu_qwen3(seed=1)
    tok = _TinyGateTokenizer()

    # 1. Fail on school check (chose train, wrong groups, over meal limit)
    bad_school_json = tmp_path / "gate_fail_school.json"
    verdict_school = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=bad_school_json,
        fast=True,
        run_canaries_fn=lambda items, out_dir: [
            {"id": "canary-school", "status": "ok", "oom_fallbacks": 0,
             "answer": "Take the train for 40,500. Meals 16,000 a day. Make 9 groups of 5."}
        ],
    )
    assert verdict_school["passed"] is False
    assert verdict_school["stage_a"]["passed"] is True
    assert verdict_school["stage_b"]["passed"] is True
    assert verdict_school["stage_c"]["passed"] is False
    assert verdict_school["stage_c"]["items"]["canary-school"]["school_passed"] is False
    assert json.loads(bad_school_json.read_text(encoding="utf-8"))["passed"] is False

    # 2. Fail on oom_fallbacks > 0
    bad_oom_json = tmp_path / "gate_fail_oom.json"
    verdict_oom = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=bad_oom_json,
        fast=True,
        run_canaries_fn=lambda items, out_dir: [
            {"id": "canary-school", "status": "ok", "oom_fallbacks": 2, "answer": _GOOD_SCHOOL_ANSWER}
        ],
    )
    assert verdict_oom["passed"] is False
    assert verdict_oom["stage_c"]["passed"] is False
    assert verdict_oom["stage_c"]["items"]["canary-school"]["oom_fallbacks"] == 2
    assert json.loads(bad_oom_json.read_text(encoding="utf-8"))["passed"] is False


def test_watch_tower_gate_fail_merged_adapter_short_circuits(tmp_path):
    from latent import watch_tower_gate

    model = _tiny_cpu_qwen3(seed=2)
    model.merged = True
    tok = _TinyGateTokenizer()
    called = []

    out_json = tmp_path / "gate_fail_merged.json"
    verdict = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=out_json,
        fast=True,
        run_canaries_fn=lambda items, out_dir: called.append(items) or [],
    )
    assert verdict["passed"] is False
    assert verdict["stage_a"]["passed"] is False
    assert verdict["stage_a"]["adapter_unmerged"] is False
    assert verdict["stage_b"]["skipped"] is True
    assert verdict["stage_c"]["skipped"] is True
    assert called == []
    assert out_json.exists()


def test_evaluate_latent_ab_skips_canaries_and_t5_and_uses_kv_slots_ratio(tmp_path, monkeypatch):
    import colony_gates

    arm_dir = tmp_path / "full"
    base_dir = tmp_path / "off"
    _make_ab_run(arm_dir, [
        {"id": "T1-01", "answer": "1.0", "forward_passes_total": 10,
         "peak_vram_mb": 8500.0, "peak_agent_kv_slots": 120},
        {"id": "T5-01", "answer": "rubric prose", "forward_passes_total": 10,
         "peak_vram_mb": 8500.0, "peak_agent_kv_slots": 120},
        {"id": "canary-school", "answer": _GOOD_SCHOOL_ANSWER, "forward_passes_total": 10,
         "peak_vram_mb": 8500.0, "peak_agent_kv_slots": 120},
        {"id": "canary-garden", "answer": "Allocate 12 plots fairly.", "forward_passes_total": 10,
         "peak_vram_mb": 8500.0, "peak_agent_kv_slots": 120},
    ])
    _make_ab_run(base_dir, [
        {"id": "T1-01", "answer": "1.0", "forward_passes_total": 25,
         "peak_vram_mb": 8600.0, "peak_agent_kv_slots": 400},
        {"id": "T5-01", "answer": "rubric prose", "forward_passes_total": 25,
         "peak_vram_mb": 8600.0, "peak_agent_kv_slots": 400},
        {"id": "canary-school", "answer": _GOOD_SCHOOL_ANSWER, "forward_passes_total": 25,
         "peak_vram_mb": 8600.0, "peak_agent_kv_slots": 400},
        {"id": "canary-garden", "answer": "Allocate 12 plots fairly.", "forward_passes_total": 25,
         "peak_vram_mb": 8600.0, "peak_agent_kv_slots": 400},
    ])

    seen_ids = []

    def strict_grade(responses):
        for r in responses:
            seen_ids.append(r["id"])
            if r["id"].startswith("canary-") or r["id"].startswith("T5-"):
                raise AssertionError(f"ungraded id leaked to grader: {r['id']}")
        return {r["id"]: float(r["answer"]) for r in responses}

    monkeypatch.setattr(colony_gates, "grade", strict_grade)
    res = colony_gates.evaluate_latent_ab([arm_dir], [base_dir])
    assert res["passed"] is True
    assert res["n_items"] == 1
    assert res["skipped_ungraded_ids"] == ["T5-01", "canary-garden", "canary-school"]
    assert set(seen_ids) == {"T1-01"}
    assert res["kv_vram_ratio"] == pytest.approx(120.0 / 400.0)
    assert res["vram_ratio"] == pytest.approx(120.0 / 400.0)
    assert res["peak_vram_mb_ratio"] == pytest.approx(8500.0 / 8600.0)
    assert res["checks"]["vram_ratio"] is True

    # High peak_agent_kv_slots ratio (> 0.60) fails Condition-1 even if peak_vram_mb is small
    _make_ab_run(arm_dir, [
        {"id": "T1-01", "answer": "1.0", "forward_passes_total": 10,
         "peak_vram_mb": 4000.0, "peak_agent_kv_slots": 300},
    ])
    _make_ab_run(base_dir, [
        {"id": "T1-01", "answer": "1.0", "forward_passes_total": 25,
         "peak_vram_mb": 8600.0, "peak_agent_kv_slots": 400},
    ])
    res_fail = colony_gates.evaluate_latent_ab([arm_dir], [base_dir])
    assert res_fail["passed"] is False
    assert res_fail["checks"]["vram_ratio"] is False
    assert res_fail["kv_vram_ratio"] == pytest.approx(0.75)


def test_watch_tower_gate_fail_blank_garden_canary(tmp_path):
    from latent import watch_tower_gate

    model = _tiny_cpu_qwen3(seed=3)
    tok = _TinyGateTokenizer()
    out_json = tmp_path / "gate_fail_garden.json"
    verdict = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=out_json,
        fast=False,
        run_canaries_fn=lambda items, out_dir: [
            {"id": "canary-school", "status": "ok", "oom_fallbacks": 0, "answer": _GOOD_SCHOOL_ANSWER},
            {"id": "canary-garden", "status": "ok", "oom_fallbacks": 0, "answer": "   "},
        ],
    )
    assert verdict["passed"] is False
    assert verdict["stage_c"]["passed"] is False
    assert verdict["stage_c"]["items"]["canary-garden"]["answer_nonempty"] is False
    assert verdict["stage_c"]["items"]["canary-garden"]["passed"] is False


def test_evaluate_latent_ab_fails_on_missing_telemetry_and_mismatched_items(tmp_path):
    import colony_gates

    # 1. Missing KV slots and 0 forward passes must NOT pass vacuously
    arm_missing = tmp_path / "arm_missing"
    base_missing = tmp_path / "base_missing"
    _make_ab_run(arm_missing, [{"id": "q1", "answer": "1.0", "forward_passes_total": 0, "oom_fallbacks": 0}])
    _make_ab_run(base_missing, [{"id": "q1", "answer": "1.0", "forward_passes_total": 0, "oom_fallbacks": 0}])
    res_missing = colony_gates.evaluate_latent_ab([arm_missing], [base_missing], grader=_stub_ab_grader)
    assert res_missing["passed"] is False
    assert res_missing["checks"]["fwd_ratio"] is False
    assert res_missing["checks"]["vram_ratio"] is False

    # 2. Telemetry error must fail closed
    arm_err = tmp_path / "arm_err"
    base_ok = tmp_path / "base_ok"
    _make_ab_run(arm_err, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 10, "peak_agent_kv_slots": 400,
         "oom_fallbacks": 0, "telemetry_error": "RuntimeError: broken"},
    ])
    _make_ab_run(base_ok, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 25, "peak_agent_kv_slots": 1000, "oom_fallbacks": 0},
    ])
    res_err = colony_gates.evaluate_latent_ab([arm_err], [base_ok], grader=_stub_ab_grader)
    assert res_err["passed"] is False
    assert res_err["checks"]["telemetry_ok"] is False

    # 3. Mismatched item sets (arm timed out halfway) must fail closed
    arm_half = tmp_path / "arm_half"
    base_full = tmp_path / "base_full"
    _make_ab_run(arm_half, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 10, "peak_agent_kv_slots": 400, "oom_fallbacks": 0},
    ])
    _make_ab_run(base_full, [
        {"id": "q1", "answer": "1.0", "forward_passes_total": 25, "peak_agent_kv_slots": 1000, "oom_fallbacks": 0},
        {"id": "q2", "answer": "1.0", "forward_passes_total": 25, "peak_agent_kv_slots": 1000, "oom_fallbacks": 0},
    ])
    res_mismatch = colony_gates.evaluate_latent_ab([arm_half], [base_full], grader=_stub_ab_grader)
    assert res_mismatch["passed"] is False
    assert res_mismatch["checks"]["items_matched"] is False
    assert res_mismatch["missing_from_arm"] == ["q2"]


def test_watch_tower_gate_fails_on_missing_oom_telemetry(tmp_path):
    from latent import watch_tower_gate

    model = _tiny_cpu_qwen3(seed=4)
    tok = _TinyGateTokenizer()
    verdict = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        out_path=tmp_path / "gate_missing_oom.json",
        fast=True,
        run_canaries_fn=lambda items, out_dir: [
            {"id": "canary-school", "status": "ok", "answer": _GOOD_SCHOOL_ANSWER},
        ],
    )
    assert verdict["passed"] is False
    assert verdict["stage_c"]["passed"] is False
    assert verdict["stage_c"]["items"]["canary-school"]["oom_fallbacks"] is None
    assert verdict["stage_c"]["items"]["canary-school"]["passed"] is False





# --- run-level fail-closed wiring (re-audit 2026-12-15) ---------------------

def _ab_item(iid, fwd, kv=400, **extra):
    return {"id": iid, "answer": "1.0", "forward_passes_total": fwd,
            "peak_agent_kv_slots": kv, "oom_fallbacks": 0, **extra}


def _passing_pair(tmp_path, ids=("q1", "q2")):
    arm, base = tmp_path / "full", tmp_path / "off"
    _make_ab_run(arm, [_ab_item(i, 10) for i in ids])
    _make_ab_run(base, [_ab_item(i, 30, kv=1000) for i in ids])
    return arm, base


def test_latent_ab_baseline_pair_passes(tmp_path):
    import colony_gates
    arm, base = _passing_pair(tmp_path)
    res = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader)
    assert res["passed"] is True, res["checks"]


def test_latent_ab_fails_on_uneven_seed_dirs(tmp_path):
    import colony_gates
    arm0, base0 = tmp_path / "s0" / "full", tmp_path / "s0" / "off"
    arm1, base1 = tmp_path / "s1" / "full", tmp_path / "s1" / "off"
    _make_ab_run(arm0, [_ab_item("q1", 10), _ab_item("q2", 10)])
    _make_ab_run(arm1, [_ab_item("q1", 10)])            # seed 1 crashed after q1
    _make_ab_run(base0, [_ab_item(i, 30, kv=1000) for i in ("q1", "q2")])
    _make_ab_run(base1, [_ab_item(i, 30, kv=1000) for i in ("q1", "q2")])
    res = colony_gates.evaluate_latent_ab([arm0, arm1], [base0, base1], grader=_stub_ab_grader)
    assert res["checks"]["items_matched"] is True
    assert res["checks"]["coverage"] is False
    assert str(arm1) in res["uneven_seed_dirs"]
    assert res["passed"] is False


def test_latent_ab_fails_when_expected_items_are_missing_from_both(tmp_path):
    import colony_gates
    arm, base = _passing_pair(tmp_path, ids=("q1",))     # both stopped after q1
    res = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader,
                                          expected_ids=["q1", "q2", "canary-school"])
    assert res["expected_missing"] == ["q2"]
    assert res["passed"] is False
    ok = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader,
                                         expected_ids=["q1", "canary-school"])
    assert ok["passed"] is True


def test_latent_ab_fails_when_rows_ran_in_the_wrong_mode(tmp_path):
    import colony_gates
    arm, base = tmp_path / "full", tmp_path / "off"
    _make_ab_run(arm, [_ab_item("q1", 10), _ab_item("q2", 10, latent_mode="off")])  # stale resumed row
    _make_ab_run(base, [_ab_item(i, 30, kv=1000) for i in ("q1", "q2")])
    res = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader)
    assert res["checks"]["latent_mode"] is False and res["passed"] is False

    arm2 = tmp_path / "full2"
    _make_ab_run(arm2, [_ab_item(i, 10, latent_mode="kv") for i in ("q1", "q2")])
    assert colony_gates.evaluate_latent_ab([arm2], [base], grader=_stub_ab_grader)["passed"] is True
    res_full = colony_gates.evaluate_latent_ab([arm2], [base], grader=_stub_ab_grader, arm_mode="full")
    assert res_full["checks"]["latent_mode"] is False


def test_latent_ab_fails_on_error_rows_that_lower_the_arm_cost(tmp_path):
    import colony_gates
    arm, base = tmp_path / "full", tmp_path / "off"
    _make_ab_run(arm, [_ab_item("q1", 10), _ab_item("q2", 1, status="error", answer="0.0")])
    _make_ab_run(base, [_ab_item("q1", 30, kv=1000), _ab_item("q2", 30, kv=1000, answer="0.0")])
    res = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader)
    assert res["arm"]["error_rows"] == 1
    assert res["checks"]["error_rows"] is False and res["passed"] is False
    allowed = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader, max_error_rows=1)
    assert allowed["checks"]["error_rows"] is True


def test_apply_grader_ignores_defaulted_params():
    import colony_gates
    rows = [{"id": "q1", "answer": "1"}, {"id": "q2", "answer": "0"}]

    def batch(responses, strict=False):
        return {r["id"]: float(r["answer"]) for r in responses}

    def per_item(item_id, answer):
        return float(answer)

    assert colony_gates._apply_grader(batch, rows) == {"q1": 1.0, "q2": 0.0}
    assert colony_gates._apply_grader(per_item, rows) == {"q1": 1.0, "q2": 0.0}


def _tiny_peft(seed=0, *, live=True):
    import torch
    from peft import LoraConfig, PeftModel, TaskType
    base = _tiny_cpu_qwen3(seed=seed)
    peft_model = PeftModel(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8,
                                            target_modules=["q_proj", "v_proj"])).eval()
    if live:   # a fresh LoRA has B = 0, i.e. no effect; give it one
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return peft_model


def _school_ok(items, out_dir):
    return [{"id": "canary-school", "status": "ok", "oom_fallbacks": 0, "answer": _GOOD_SCHOOL_ANSWER}]


def test_watch_tower_toggle_passes_a_live_adapter_and_fails_a_dead_one(tmp_path):
    from latent import watch_tower_gate

    tok = _TinyGateTokenizer()
    live = watch_tower_gate.run_watch_tower_gate(
        _tiny_peft(0, live=True), tok, adapter_path="some/adapter", out_path=tmp_path / "live.json",
        fast=True, run_canaries_fn=_school_ok)
    toggle = live["stage_a"]["adapter_toggle"]
    assert toggle["passed"] is True, toggle
    assert toggle["adapter_effect_max_kl"] > 0 and toggle["off_restore_max_kl"] < 1e-5
    assert live["passed"] is True and live["promotable"] is True

    dead = watch_tower_gate.run_watch_tower_gate(
        _tiny_peft(0, live=False), tok, adapter_path="some/adapter", out_path=tmp_path / "dead.json",
        fast=True, run_canaries_fn=_school_ok)
    assert dead["stage_a"]["adapter_toggle"]["passed"] is False
    assert dead["passed"] is False


def test_watch_tower_requires_an_adapter_when_a_path_is_given(tmp_path):
    from latent import watch_tower_gate
    verdict = watch_tower_gate.run_watch_tower_gate(
        _tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(), adapter_path="some/adapter",
        out_path=tmp_path / "v.json", fast=True, run_canaries_fn=_school_ok)
    assert verdict["stage_a"]["passed"] is False
    assert verdict["passed"] is False


def test_watch_tower_skip_canary_is_never_promotable(tmp_path):
    import json
    from latent import watch_tower_gate
    out = tmp_path / "skip.json"
    verdict = watch_tower_gate.run_watch_tower_gate(
        _tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(), out_path=out, skip_canary=True)
    assert verdict["stage_a"]["passed"] and verdict["stage_b"]["passed"]
    assert verdict["stage_c"]["reason"] == "skip_canary"
    assert verdict["passed"] is False and verdict["promotable"] is False
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is False


def test_watch_tower_stage_c_exception_still_writes_a_failed_verdict(tmp_path):
    import json
    from latent import watch_tower_gate

    def boom(items, out_dir):
        raise RuntimeError("CUDA out of memory (simulated)")

    out = tmp_path / "err.json"
    verdict = watch_tower_gate.run_watch_tower_gate(
        _tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(), out_path=out, fast=True, run_canaries_fn=boom)
    assert verdict["passed"] is False
    assert verdict["error"]["stage"] == "stage_c"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["passed"] is False and "simulated" in saved["error"]["detail"]


def test_watch_tower_stage_c_keeps_evidence_in_stage_c_dir(tmp_path):
    from latent import watch_tower_gate
    keep = tmp_path / "stage_c"

    def write_and_return(items, out_dir):
        (Path(out_dir) / "marker.txt").write_text("kept", encoding="utf-8")
        return _school_ok(items, out_dir)

    verdict = watch_tower_gate.run_watch_tower_gate(
        _tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(), out_path=tmp_path / "v.json", fast=True,
        run_canaries_fn=write_and_return, stage_c_dir=keep)
    assert verdict["passed"] is True
    assert (keep / "marker.txt").read_text(encoding="utf-8") == "kept"


def test_watch_tower_checks_a_carried_adapter_even_without_a_path(tmp_path):
    from latent import watch_tower_gate
    dead = watch_tower_gate.run_watch_tower_gate(
        _tiny_peft(0, live=False), _TinyGateTokenizer(), adapter_path=None,
        out_path=tmp_path / "v.json", fast=True, run_canaries_fn=_school_ok)
    assert dead["stage_a"]["adapter_required"] is True
    assert dead["stage_a"]["adapter_toggle"]["passed"] is False
    assert dead["passed"] is False and dead["promotable"] is False


def test_adapter_toggle_fails_when_disable_does_not_restore(monkeypatch):
    import contextlib
    import torch
    import serving
    from latent import checks

    model = _tiny_peft(0, live=True)
    calls = {"n": 0}

    @contextlib.contextmanager
    def leaky_off(m, force=False):
        calls["n"] += 1
        if calls["n"] == 1:            # first OFF really disables
            with m.disable_adapter():
                yield
        else:                          # second OFF leaks: adapter stays on, slightly scaled
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if "lora_B" in name:
                        p.mul_(1.01)
            yield

    monkeypatch.setattr(serving, "adapter_off", leaky_off)
    res = checks.check_adapter_toggle(model, torch.randint(16, 400, (1, 12)))
    assert res["adapter_on_finite"] is True
    assert res["off_restore_max_kl"] >= res["restore_kl_max"]
    assert res["passed"] is False


def test_adapter_toggle_tolerance_follows_dtype():
    import torch
    from latent import checks

    class M:
        def __init__(self, dt):
            self.p = torch.zeros(1, dtype=dt)

        def parameters(self):
            return iter([self.p])

    assert checks._toggle_restore_kl(M(torch.float32)) == 1e-5
    assert checks._toggle_restore_kl(M(torch.float16)) == 1e-4
    assert checks._toggle_restore_kl(M(torch.bfloat16)) == 2e-3


def test_watch_tower_stage_a_and_b_exceptions_write_failed_verdicts(tmp_path, monkeypatch):
    import json
    from latent import watch_tower_gate

    def boom(*a, **kw):
        raise RuntimeError("simulated")

    monkeypatch.setattr(watch_tower_gate, "_run_stage_a", boom)
    v = watch_tower_gate.run_watch_tower_gate(_tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(),
                                              out_path=tmp_path / "a.json", fast=True, run_canaries_fn=_school_ok)
    assert v["error"]["stage"] == "stage_a" and v["promotable"] is False
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["passed"] is False
    monkeypatch.undo()
    monkeypatch.setattr(watch_tower_gate, "_run_stage_b", boom)
    v = watch_tower_gate.run_watch_tower_gate(_tiny_cpu_qwen3(seed=0), _TinyGateTokenizer(),
                                              out_path=tmp_path / "b.json", fast=True, run_canaries_fn=_school_ok)
    assert v["error"]["stage"] == "stage_b" and v["stage_a"]["passed"] is True


def test_stage_a_failure_verdict_is_not_promotable(tmp_path):
    from latent import watch_tower_gate
    model = _tiny_cpu_qwen3(seed=2)
    model.merged = True
    v = watch_tower_gate.run_watch_tower_gate(model, _TinyGateTokenizer(), out_path=tmp_path / "m.json",
                                              fast=True, run_canaries_fn=_school_ok)
    assert v["promotable"] is False


def test_latent_ab_error_rows_stay_out_of_cost_and_nonfinite_fails(tmp_path):
    import colony_gates
    arm, base = tmp_path / "full", tmp_path / "off"
    # q2 raised before its colony existed: no telemetry at all on that row
    _make_ab_run(arm, [_ab_item("q1", 10), _ab_item("q2", 10, answer="0.0")])
    _write_jsonl(arm / "summary.jsonl", [
        {"id": "q1", "status": "ok", "forward_passes_total": 10, "peak_agent_kv_slots": 400,
         "oom_fallbacks": 0, "latent_mode": "full"},
        {"id": "q2", "status": "error"},
    ])
    _make_ab_run(base, [_ab_item(i, 30, kv=1000) for i in ("q1", "q2")])
    res = colony_gates.evaluate_latent_ab([arm], [base], grader=_stub_ab_grader, max_error_rows=1)
    assert res["arm"]["error_rows"] == 1 and res["arm"]["missing_fwd_rows"] == 0
    assert res["checks"]["fwd_ratio"] is True and res["checks"]["oom_fallbacks"] is True

    arm2 = tmp_path / "full2"
    _make_ab_run(arm2, [_ab_item(i, 10, nonfinite_logit_events=1 if i == "q1" else 0) for i in ("q1", "q2")])
    res2 = colony_gates.evaluate_latent_ab([arm2], [base], grader=_stub_ab_grader)
    assert res2["checks"]["nonfinite_logits"] is False and res2["passed"] is False
