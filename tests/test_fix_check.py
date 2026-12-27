"""fix_check.py must say FAIL when a fix is missing, not only PASS when it is there."""
import json

import pytest

from test_h1246_root_causes import ROOT, _Words  # noqa: E402  (puts the tree under test on sys.path)

import fix_check  # noqa: E402
import usage  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph  # noqa: E402

FIRST, SECOND = "Count the valves on the drawing", "Name the pump maker for the plant"


@pytest.fixture
def make(monkeypatch):
    """Colonies whose root asks for the refused subtask again and again."""
    def think(agent, roles=None, tools=None, requirements=None):
        agent._build_thinking_seed(requirements or [], [])
        usage.tokens(3, 1)
        agent.thought_process += "Work it out. "
        return "FORCE_DECIDE"

    def decide(agent, roles=None, tools=None, requirements=None):
        agent._build_prompt(roles or ["executor"], [], requirements or [])
        usage.tokens(3, 1)
        if agent.role == "decomposer" and not agent.spawn_closed and agent.node.batches:
            return "SPAWN", {"subtasks": agent.node.batches.pop(0)}
        return "REPORT", f"The value asked for by {agent.task[:20]} is 12. The answer is 12."
    monkeypatch.setattr(Agent, "think", think)
    monkeypatch.setattr(Agent, "decide", decide)

    def judge(prompt):
        usage.tokens(3, 1)
        return "VERDICT: ACCEPT\nREASONING: It follows."

    def build():
        orch = Orchestrator(ColonyState(initial_budget=3000, goal_embedding=None), TaskGraph(), Messenger(),
                            judge=Judge(llm_call_fn=judge),
                            model=object(), tokeniser=object(), embed_model=_Words(), root_role="decomposer")
        spawn, again = orch.spawn_agent, {"label": "1", "task": FIRST, "role": "executor", "dependencies": []}
        batches = [[again, {"label": "2", "task": SECOND, "role": "executor", "dependencies": []}],
                   [again], [again], [again]]

        def spawn_agent(*a, **k):
            aid = spawn(*a, **k)
            if aid and orch.colony.get_agent(aid) is not None:
                orch.colony.get_agent(aid).batches = batches
            return aid
        orch.spawn_agent = spawn_agent
        return orch
    return build


def _lines(text):
    return {l.split()[0]: l.split(None, 1)[1] for l in text.splitlines() if l.startswith(("H-", "PARTS", "RESULTS", "REPEATS", "GAPS", "J-"))}


def _all(make, out):
    return [fix_check.run_one(n, "Count the valves and name the pump maker.", make, out) for n in fix_check.RUNS]


def test_the_fixed_colony_passes_and_the_refused_run_reaches_the_retry_code(make, tmp_path):
    runs = _all(make, tmp_path)
    text = fix_check.report(runs, expected=["12"])
    got = _lines(text)
    assert "FAIL" not in text.replace("PASS: came up", ""), text
    for fix in ("H-1", "H-3", "H-5", "H-6", "H-7", "H-9", "H-13"):
        assert got[fix].startswith("PASS"), text
    assert got["H-4"].startswith("NOT SEEN")
    # Two agents, both refused: the second handed in the same REPORT, so the judge was not asked again (J-10).
    assert runs[2]["watch"].refusals == 1
    assert runs[2]["watch"].orch.colony.verdict_counts["tier3_same_report"] == 1
    assert runs[0]["row"]["abandoned"] == 0
    assert (tmp_path / "refuse" / "logs" / "prompt.log").exists()
    assert len((tmp_path / "normal" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()) > 3


def test_missing_fixes_are_called_out(make, tmp_path, monkeypatch):
    monkeypatch.setattr(Orchestrator, "_given_up_on", lambda *a: None)
    monkeypatch.setattr(Orchestrator, "_stop_open_descendants", lambda *a: None)

    def old_build():
        orch = make()
        orch.MAX_TASK_ATTEMPTS = 3
        return orch
    got = _lines(fix_check.report([fix_check.run_one("refuse", "Count the valves and name the pump maker.",
                                                     old_build, tmp_path)]))
    assert got["H-5"].startswith("FAIL") and got["H-7"].startswith("FAIL"), got


@pytest.mark.parametrize("given, status", [
    (["Find the gauges on line 4, line 5 and line 6.", "List the pump makers for the plant."], "PASS"),
    (["Find the gauges on line 4.", "List the pump makers for the plant."], "FAIL"),      # cut at the comma
    (["Find the gauges on line 4, line 5 and line 6."], "FAIL")])                          # one part left out
def test_the_parts_row_sees_a_cut_or_missing_part(make, tmp_path, given, status):
    run = fix_check.run_one("normal", "Count the valves.", make, tmp_path)
    orch = run["watch"].orch
    orch.spec["raw_text"] = "Find the gauges on line 4, line 5 and line 6. List the pump makers for the plant."
    children = [t for t in orch.task_graph.tasks.values() if t.task_id != orch.root_task_id]
    for i, task in enumerate(children):
        task.description = given[i % len(given)]
    assert fix_check._judge_one(run)["PARTS"][0] == status


@pytest.mark.parametrize("shown, status", [("The pump is 12 kg.", "PASS"), ("The pump is 1...", "FAIL")])
def test_the_results_row_sees_a_cut_result(make, tmp_path, shown, status):
    run = fix_check.run_one("normal", "Count the valves.", make, tmp_path)
    run["watch"].prompts = [f'- a "Weigh the pump": completed -- {shown}\n[END OF YOUR SUBTASKS]']
    assert fix_check._judge_one(run)["RESULTS"][0] == status


def test_two_different_runs_fail_h3():
    class W:
        def __init__(self, p): self.prompts = p
    a = {"watch": W(["x", "y"]), "answer": "1", "row": {}}
    assert fix_check.compare(a, {"watch": W(["x", "z"]), "answer": "1", "row": {}})[0] == "FAIL"
    assert fix_check.compare(a, {"watch": W(["x", "y"]), "answer": "2", "row": {}})[0] == "FAIL"
    assert fix_check.compare(a, a)[0] == "PASS"


def test_an_answered_folder_is_not_reused(make, tmp_path):
    fix_check.run_one("normal", "Count the valves.", make, tmp_path)
    with pytest.raises(RuntimeError, match="new folder"):
        fix_check.run_one("normal", "Count the valves.", make, tmp_path)


def test_the_notebook_code_is_valid_and_uses_the_shared_colony():
    nb = json.loads((ROOT / "fix_check_kaggle.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        if not cell.startswith("!"):
            compile(cell, "cell", "exec")
    whole = "\n".join(code)
    assert len({c.get("id") for c in nb["cells"]}) == len(nb["cells"])
    assert "is_torchao_available" not in whole
    assert "colony_factory(" in whole and "fix_check.run_one(" in whole
    assert "for name in fix_check.RUNS" in whole
    for mode in __import__("judge_desk").MODES:
        assert f"'{mode}'" in whole


def test_the_repeats_and_gaps_rows_see_their_bug(make, tmp_path):
    run = fix_check.run_one("normal", "Count the valves.", make, tmp_path)
    orch = run["watch"].orch
    a, b = [t for t in orch.task_graph.tasks.values() if t.task_id != orch.root_task_id][:2]
    a.description, a.status = "The plant has 3 pumps. Find the total weight of the blue pumps.", 2
    b.description, b.parent_task_id = "First, find the total weight of the blue pumps.", a.parent_task_id
    assert fix_check._judge_one(run)["REPEATS"][0] == "FAIL"
    b.description, b.status = "Name the maker of the green crane.", 3
    orch.abandoned_tasks.add(b.task_id)
    for prompt, status in (("PROBLEM: Name the maker of the green crane.", "FAIL"), ("PROBLEM: Weigh it.", "PASS")):
        run["watch"].final_prompts = [prompt]
        assert fix_check._judge_one(run)["GAPS"][0] == status


def test_j6_counts_asked_critiques_per_critique_and_leftovers_and_sort_are_safe(make, tmp_path, monkeypatch):
    import builtins
    run = fix_check.run_one("normal", "Count the valves.", make, tmp_path)
    run["watch"].rulings = [{
        "critiques": [
            {"asked_again": True, "verdict": "reject", "critique": "Partial critique 1"},
            {"asked_again": True, "verdict": "accept", "critique": "Partial critique 2"},
        ],
        "recheck_note": None,
        "prompts": [""],
    }]
    run["watch"].orch.colony.verdict_counts["tier3_asked_again"] = 2
    assert fix_check._judge_one(run)["J-6"][0] == "PASS"

    real_import = builtins.__import__
    def no_psutil(name, *a, **k):
        if name == "psutil":
            raise ImportError("no psutil")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_psutil)
    lines_out, pids = fix_check.leftovers()
    assert isinstance(lines_out, list) and pids == set()
    monkeypatch.undo()

    orig_judge_one = fix_check._judge_one
    monkeypatch.setattr(
        fix_check, "_judge_one",
        lambda r: {**orig_judge_one(r), "X": ("PASS", "short key"), "X-1": ("PASS", "unknown prefix")},
    )
    out = fix_check.report([run])
    rows = [l.split()[0] for l in out.splitlines() if l.startswith(("H-", "J-", "X"))]
    assert rows.index("H-1") < rows.index("J-6") < rows.index("X-1")
