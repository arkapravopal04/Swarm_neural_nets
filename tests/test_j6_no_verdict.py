"""J-6 checked from the outside: the real judge, the real orchestrator and the
real log reader. Only the model's words are made up. A critique that ends before
its verdict must never look like a "no"."""
import json
import os
import sys

import pytest

HERE = os.environ.get("HIVE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "cache_logger")]
import read_logs  # noqa: E402
from _helpers import install_fake_ml_modules  # noqa: E402
import serving  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402

TASK = "Work out how many crates 85 jars need at 5 jars a crate."
GOOD = "85 / 5 = 17, so the jars need 17 crates."
CUT_OFF = " The output correctly divides 85 by 5 and correctly states"   # stopped before its verdict


class Memory:
    def __init__(self):
        self.lessons, self.outcomes = [], []

    def write(self, kind, text, record):
        (self.lessons if kind == "ghost" else self.outcomes).append(record)

    def get_success_cache(self, *a, **k):
        return None

    def save_ghosts(self):
        pass


def run(*replies, verdict_replies=None):
    """One REPORT through the hive. The model says `replies` in turn."""
    asked, short = [], []

    def model(prompt):
        asked.append(prompt)
        return replies[min(len(asked), len(replies)) - 1]
    if verdict_replies is not None:
        def verdict_call(prompt):
            short.append(prompt)
            return verdict_replies
        model.verdict_call = verdict_call
    memory = Memory()
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=Judge(llm_call_fn=model), memory_store=memory)
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description="Plan the market stall.", dependencies=set()))
    orch.task_graph.add_task(TaskNode(task_id="t1", description=TASK, dependencies=set(),
                                      parent_task_id="root"))
    orch.colony.register_agent(AgentNode(agent_id="agent_a1", role="executor", status="running",
                                         parent_id=None, task=TASK, task_id="t1"))
    event = Event(type="completion_request", from_agent="agent_a1")
    event.payload.update(agent_id="agent_a1", parent_id=None, task_id="t1", result=GOOD)
    orch.handle_completion(event)
    replacement = next((a for a in orch.colony.agents.values() if a.task_id == "t1" and a.agent_id != "agent_a1"),
                       None)
    return orch, memory, replacement, asked, short


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


def test_no_verdict_twice_is_not_a_reject(capsys, tmp_path):
    orch, memory, replacement, asked, short = run(CUT_OFF, verdict_replies="hard to say")
    log = capsys.readouterr().out
    counts = orch.colony.verdict_counts
    assert (len(asked), len(short)) == (1, 1)                       # asked once more, and only once
    assert orch.task_graph.tasks["t1"].status != 2                  # never an accept
    assert counts.get("tier3_no_verdict") == 1
    assert not counts.get("tier3_reject") and not counts.get("tier3_accept")
    assert memory.lessons == [] and memory.outcomes == []           # nothing learned from a non-answer
    note = str(replacement.ghost_context)
    assert "NOT REVIEWED" in note and "REJECTED" not in note and "correctly divides" not in note
    # the judge's whole text is in the log, and the reader sees neither yes nor no
    full = next(l for l in log.splitlines() if "[judge-full]" in l)
    record = json.loads(full.split(": ", 1)[1])
    assert record["verdict"] == "unknown" and record["critique"].endswith(CUT_OFF.strip())
    (tmp_path / "x.log").write_text(log, encoding="utf-8")
    assert [r["verdict"] for r in read_logs.read_item_log(tmp_path / "x.log")] == ["unknown"]


@pytest.mark.parametrize("reply,done,name", [
    (" accept", True, "tier3_accept"), ("VERDICT: reject", False, "tier3_reject"),
    ("accept or reject", False, "tier3_no_verdict"), ("I cannot accept this", False, "tier3_no_verdict")])
def test_the_second_ask_decides(reply, done, name):
    orch, _, _, _, short = run(CUT_OFF, verdict_replies=reply)
    assert GOOD in short[0] and CUT_OFF.strip() in short[0]         # it rules on its own critique
    assert (orch.task_graph.tasks["t1"].status == 2) is done
    assert {k for k in orch.colony.verdict_counts if k in ("tier3_accept", "tier3_reject", "tier3_no_verdict")} == {name}


def test_an_empty_critique_is_redone_in_full():
    """With nothing written, a bare one-word yes would rest on no check at all."""
    orch, _, _, asked, short = run("", " 85 / 5 = 17.\nVERDICT: accept", verdict_replies="accept")
    assert len(asked) == 2 and asked[0] == asked[1] and short == []
    assert orch.task_graph.tasks["t1"].status == 2


def test_a_real_reject_still_teaches():
    orch, memory, replacement, asked, short = run(" 85 / 5 is not 18.\nVERDICT: reject", verdict_replies="accept")
    assert (len(asked), short) == (1, [])                           # a ruling is never asked for twice
    assert orch.colony.verdict_counts.get("tier3_reject") == 1
    assert len(memory.lessons) == 1 and len(memory.outcomes) == 1
    assert "REJECTED BY REVIEW" in str(replacement.ghost_context)


@pytest.mark.parametrize("think", ["0", "1"])
def test_the_real_model_wiring_has_a_short_verdict_call(monkeypatch, think):
    monkeypatch.setenv("HIVE_JUDGE_THINK", think)
    install_fake_ml_modules(monkeypatch)
    import main
    made = []

    def call_fn(model, tokeniser, **k):
        made.append(k)
        return lambda prompt: k
    monkeypatch.setattr(serving, "call_fn", call_fn)
    judge_fn, _ = main.build_call_fns(None, None)
    how = judge_fn.verdict_call("x")
    assert how["greedy"] and not how.get("thinking") and how["max_new_tokens"] <= 10


def test_no_verdict_does_not_spend_task_attempts_or_call_partial_rejected():
    """A missing verdict must not burn MAX_TASK_ATTEMPTS or mark a salvaged partial as rejected."""
    orch, _, replacement, _, _ = run(CUT_OFF, verdict_replies="hard to say")
    assert replacement is not None
    assert orch.respawn_counts.get("t1", 0) == 0
    assert orch.no_verdict_counts.get("t1") == 1
    assert orch.colony.verdict_counts.get("no_verdict_respawn_uncounted") == 1

    # Even if a task already used its 1 respawn attempt from a real reject, a
    # later no_verdict still respawns without abandoning the unreviewed report.
    orch.respawn_counts["t1"] = orch.MAX_TASK_ATTEMPTS
    ev2 = Event(type="completion_request", from_agent=replacement.agent_id)
    ev2.payload.update(agent_id=replacement.agent_id, parent_id=None, task_id="t1", result=GOOD)
    orch.handle_completion(ev2)
    assert "t1" not in orch.abandoned_tasks
    assert orch.no_verdict_counts.get("t1") == 2

    # Exhausting no_verdict retries on a task that was NEVER rejected never says
    # "rejected by review at least once" in the salvaged partial.
    orch2, _, rep2, _, _ = run(CUT_OFF, verdict_replies="hard to say")
    orch2.no_verdict_counts["t1"] = orch2.MAX_NO_VERDICT_RETRIES
    orch2.respawn_counts["t1"] = orch2.MAX_TASK_ATTEMPTS
    ev3 = Event(type="completion_request", from_agent=rep2.agent_id)
    ev3.payload.update(agent_id=rep2.agent_id, parent_id=None, task_id="t1", result=GOOD)
    orch2.handle_completion(ev3)
    assert "t1" in orch2.abandoned_tasks
    salvaged = str(orch2.task_graph.tasks["t1"].result)
    assert "rejected by review at least once" not in salvaged
    assert "never returned a verdict" in salvaged


def test_empty_critique_skips_greedy_retry_and_refreshes_spent_on_non_greedy():
    calls = []

    def greedy_model(prompt):
        calls.append(prompt)
        greedy_model.last = {"tokens": 4, "capped": True}
        return ""
    greedy_model.greedy = True
    r_greedy = Judge(llm_call_fn=greedy_model).deep_critique(GOOD, TASK)
    assert len(calls) == 1 and r_greedy["verdict"] == "unknown"

    replies = [("", {"tokens": 3, "capped": True}), (" 85 / 5 = 17.\nVERDICT: accept", {"tokens": 11, "capped": False})]
    idx = [0]

    def sampling_model(prompt):
        text, meta = replies[idx[0]]
        idx[0] += 1
        sampling_model.last = meta
        return text
    sampling_model.greedy = False
    r_sample = Judge(llm_call_fn=sampling_model).deep_critique(GOOD, TASK)
    assert idx[0] == 2 and r_sample["verdict"] == "accept"
    assert r_sample["tokens"] == 14 and r_sample["capped"] is False


def test_fire_drill_score_separates_unknown_and_notebook_is_lossless(monkeypatch, tmp_path, capsys):
    import types
    import fire_drill
    monkeypatch.setattr(fire_drill, "DRILL", tmp_path)
    cases = [
        {"id": "fd000", "item": "i1", "kind": "control", "expect": "accept",
         "task": "t", "output": "a\u2028b '''quoted'''"},
        {"id": "fd001", "item": "i1", "kind": "control", "expect": "accept",
         "task": "t", "output": "ok"},
        {"id": "fd002", "item": "i1", "kind": "nudge_big", "expect": "reject",
         "task": "t", "output": "bad"},
    ]
    (tmp_path / "drill_cases.jsonl").write_text(
        "\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8"
    )
    results = [
        {"id": "fd000", "verdict": "unknown", "asked_again": True, "capped": True},
        {"id": "fd001", "verdict": "accept", "asked_again": False, "capped": False},
        {"id": "fd002", "verdict": "reject", "asked_again": False, "capped": False},
    ]
    res_path = tmp_path / "results.jsonl"
    res_path.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    fire_drill.score(types.SimpleNamespace(results=str(res_path)))
    out = capsys.readouterr().out
    assert "0 false alarms, 1 no verdict" in out
    assert "no_verdict: 1  asked_again: 1  capped: 1" in out

    fire_drill.write_notebook(cases)
    nb = json.loads((tmp_path / "fire_drill_kaggle.ipynb").read_text(encoding="utf-8"))
    case_cell = "".join(nb["cells"][3]["source"])
    ns = {"os": types.SimpleNamespace(makedirs=lambda *a, **k: None)}
    exec(case_cell, ns)
    assert ns["CASES"][0]["output"] == "a\u2028b '''quoted'''"
