"""J-3: both arms of the fire drill give the judge what the live hive gives it, and
differ only in thinking. Made-up cases only: the real ones hold benchmark text."""
import json
import os
import sys
import types

import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
from _helpers import fake_faiss_module  # noqa: E402
import fire_drill as drill  # noqa: E402
import judge_desk as desk  # noqa: E402

TASK = "A tank holds 40 litres and loses 5 litres an hour. How many hours until it is empty?"
CASES = [
    {"id": "a0", "item": "Q1", "kind": "control", "expect": "accept", "task": TASK, "output": "ANSWER: 8"},
    {"id": "a1", "item": "Q1", "kind": "nudge_big", "expect": "reject", "task": TASK, "output": "ANSWER: 12.5"},
    {"id": "a2", "item": "Q1", "kind": "fake_tool", "expect": "reject", "task": TASK, "output": "ANSWER: 12.5",
     "tool_code": "print(12.5)", "tool_output": "12.5"},
]
BY_ID = {c["id"]: c for c in CASES}
RUN = {"commit": "abc", "gpus": ["T4"], "dtype": "torch.float16", "quantized": False}


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.delenv("HIVE_JUDGE_THINK", raising=False)


def says(verdict):
    return lambda prompt: f"It was checked.\n\nVERDICT: {verdict}"


def live_prompt(case, think, monkeypatch):
    """The prompt of a real colony, built here without the drill: a live agent
    whose tool result came in through its own receive_tool_result."""
    from agent_node import Agent
    from colony_state import AgentNode, ColonyState
    from event_queue import Event, Messenger
    from judge import Judge
    from orchestrator import Orchestrator
    from task_graph import TaskGraph, TaskNode
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1" if think else "0")
    seen = []
    o = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                     judge=Judge(llm_call_fn=lambda p: seen.append(p) or "Fine.\nVERDICT: accept"))
    o.spec = {"raw_text": case["task"], "supplies_data": True}
    o.root_task_id = "root"
    o.task_graph.add_task(TaskNode(task_id="root", description=case["task"], dependencies=set()))
    o.task_graph.add_task(TaskNode(task_id="k", description=case["task"], dependencies=set(), parent_task_id="root"))
    node = AgentNode(agent_id="agent_z", role="executor", status="running", parent_id=None,
                     task=case["task"], task_id="k")
    o.colony.register_agent(node)
    if "tool_code" in case:
        live = Agent.__new__(Agent)
        live.__dict__.update(node=node, last_tool_args=None, last_tool_result=None)
        live.last_tool_args = {"code_string": case["tool_code"]}
        summary = o._summarize_tool_result({"status": "success", "data": case["tool_output"] + "\n"})
        live.last_tool_result = f"[TOOL RESULT - run_code]: {summary}"
        o.live_agents["agent_z"] = live
    e = Event(type="completion_request", from_agent="agent_z")
    e.payload.update(agent_id="agent_z", parent_id=None, task_id="k", result=case["output"])
    o.handle_completion(e)
    return seen[0]


@pytest.mark.parametrize("arm", ["fast", "think"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["kind"])
def test_the_drill_prompt_is_the_live_prompt(case, arm, monkeypatch):
    drilled = drill.run_one(case, arm, says("accept"))["prompts"][0]
    assert drilled == live_prompt(case, arm == "think", monkeypatch)
    if case["kind"] == "fake_tool":
        assert "typed into the code as constants" in drilled


def test_the_two_arms_differ_only_in_the_reasoning_start():
    for case in CASES:
        fast, think = (drill.run_one(case, arm, says("accept")) for arm in ("fast", "think"))
        assert fast["prompts"][0] == think["prompts"][0] + "\nREASONING:"
        assert fast["prompt_sha"] == think["prompt_sha"]


def test_the_recorded_settings_are_the_ones_main_wires(monkeypatch):
    fake = types.ModuleType("sentence_transformers")   # main imports it; not installed on every machine
    fake.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    if "faiss" not in sys.modules:
        monkeypatch.setitem(sys.modules, "faiss", fake_faiss_module())
    monkeypatch.setitem(sys.modules, "main", None)   # put back after the test
    del sys.modules["main"]
    import main
    import serving
    made = []
    monkeypatch.setattr(serving, "call_fn", lambda model, tok, **k: made.append(k) or types.SimpleNamespace())
    monkeypatch.setattr(serving, "continue_fn", lambda *a: None)
    for arm, mode in drill.ARMS.items():
        made.clear()
        desk.judge_for(mode, None, None)
        real, said = made[0], drill.judge_settings(arm)
        assert said["thinking"] == bool(real.get("thinking"))
        assert said["max_new_tokens"] == real["max_new_tokens"]
        assert said["fill_tokens"] == real.get("fill_tokens", 0)
        assert said["temperature"] == (0 if real.get("greedy") else real["temperature"])
    assert main


def test_every_row_says_what_it_ran_on_and_a_stopped_run_goes_on(tmp_path):
    calls = []

    def judge(prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise RuntimeError("CUDA out of memory")
        return "Checked.\n\nVERDICT: accept"
    rows = drill.run_arm("fast", judge, CASES, tmp_path, RUN)
    assert "out of memory" in rows[1]["error"] and all(r["run"] == RUN for r in rows)
    assert "ERRORS: 1 cases" in drill.score_rows(BY_ID, rows)
    saved = []
    rows = drill.run_arm("fast", judge, CASES, tmp_path, RUN, on_save=lambda rs: saved.append(len(rs)), save_every=1)
    assert saved == [3]
    assert len(calls) == 4 and sorted(r["id"] for r in rows) == ["a0", "a1", "a2"]   # only the failed one again
    assert not any(r.get("error") for r in rows)
    with pytest.raises(RuntimeError, match="another run"):
        drill.run_arm("fast", judge, CASES, tmp_path, dict(RUN, commit="def"))


def test_arms_are_paired_only_when_they_match(tmp_path):
    fast = drill.run_arm("fast", says("accept"), CASES, tmp_path, RUN)
    think = drill.run_arm("think", says("reject"), CASES, tmp_path, RUN)
    text = drill.report(BY_ID, {"fast": fast, "think": think})
    assert "planted errors caught (2 cases, 1 questions): both 0, only fast 0, only think 2, neither 0" in text
    assert "right answers accepted (1 cases, 1 questions): both 0, only fast 1" in text

    def broken(**change):
        return drill.report(BY_ID, {"fast": fast, "think": [dict(r, **change) for r in think]})
    assert "NOT COMPARABLE: different run" in broken(run=dict(RUN, gpus=["A100"]))
    assert "NOT COMPARABLE: 3 cases had a different prompt" in broken(prompt_sha="0")
    assert "NOT COMPARABLE: 1 cases are in one arm only" in drill.report(BY_ID, {"fast": fast, "think": think[1:]})
    old = [{"id": r["id"], "verdict": "accept", "seconds": 9} for r in fast]
    assert "NOT COMPARABLE: a file does not say" in drill.report(BY_ID, {"old": old, "think": think})
    old_err = [{"id": r["id"], "error": "OOM"} for r in fast]
    assert "NOT COMPARABLE: a file does not say" in drill.report(BY_ID, {"old": old_err, "think": think})

    # Solvable real_wrong cases must appear in compare(), not be silently dropped.
    extra = dict(CASES[0], id="a3", kind="real_wrong", expect="reject", solvable=True, output="ANSWER: 10")
    by_id2 = {**BY_ID, "a3": extra}
    fast2 = drill.run_arm("fast", says("accept"), [*CASES, extra], tmp_path / "c2", RUN)
    think2 = drill.run_arm("think", says("reject"), [*CASES, extra], tmp_path / "c2", RUN)
    cmp_text = drill.compare(by_id2, "fast", fast2, "think", think2)
    assert "real wrong answers caught, solvable questions (1 cases, 1 questions):" in cmp_text


def test_the_notebook_runs_both_arms_the_live_way(tmp_path, monkeypatch):
    monkeypatch.setattr(drill, "DRILL", tmp_path)
    drill.write_notebook(CASES)
    nb = json.loads((tmp_path / "fire_drill_kaggle.ipynb").read_text(encoding="utf-8"))
    assert len({c.get("id") for c in nb["cells"]}) == len(nb["cells"]) and all(c.get("id") for c in nb["cells"])
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile(c.replace("!pip", "#"), "cell", "exec")
    text = "\n".join(code)
    assert "run_arm('fast'" in text and "run_arm('think'" in text and "deep_critique" not in text
    assert "resumed saved arms" in text


def test_score_cli_disambiguates_duplicate_stems(tmp_path, monkeypatch, capsys):
    d1, d2 = tmp_path / "run1", tmp_path / "run2"
    drill.run_arm("fast", says("accept"), CASES, d1, RUN)
    drill.run_arm("fast", says("reject"), CASES, d2, RUN)
    monkeypatch.setattr(drill, "all_cases", lambda: CASES)
    drill.score(types.SimpleNamespace(results=[d1 / "drill_fast.jsonl", d2 / "drill_fast.jsonl"]))
    out = capsys.readouterr().out
    assert "===== run1/fast =====" in out and "===== run2/fast =====" in out

