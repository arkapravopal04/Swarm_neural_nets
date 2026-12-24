"""J-1 and J-7 checked from the outside: made-up run folders on disk, the real
grader, the real command line, and only the written files are read back. Nothing
inside read_logs is called or replaced except where the answer key is loaded."""
import csv
import json
import os
import sys

import pytest

HERE = os.environ.get("HIVE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "cache_logger")]
import read_logs  # noqa: E402

# Made-up questions: the right answers are 250 W, 60 km and 17 crates.
KEY = {i: dict(id=i, split="main", tier=t, domain="Made up", domain_multiplier=1, title=i, text=i,
               answer_type="numeric", answer=a, tolerance=0.01, tolerance_type="absolute", unit=u)
       for i, t, a, u in [("HEAT", 3, 250.0, "W"), ("ROAD", 3, 60, "km"), ("BOXES", 4, 17, "crates")]}


def turn(agent, task, verdict, said, read=None, check_line=True):
    """One REPORT and its verdict, laid out as the hive prints them."""
    out = [f"  [execute()] agent=agent_{agent} role=executor action='REPORT' payload={said!r}"]
    if check_line:
        out.append("  [judge-bypass-check] word_count=9 threshold=12 looks_like_code=False "
                   f"will_skip_tier2=True result={(read or said)!r}")
    out.append(f"  [judge tier-3 cost] agent=agent_{agent} deep_critique debited 4 energy (previously untracked).")
    if verdict == "accept":
        out.append(f'SUBTASK COMPLETE: agent_{agent}/{task} -- "a made-up task" -- verdict=promote (VERDICT: accept')
    else:
        out.append(f"Judge EXECUTE on agent_{agent}/{task}: VERDICT: reject")
    return out + ["", "Some reasoning on its own line.)"]


@pytest.fixture
def score(tmp_path, monkeypatch):
    monkeypatch.setattr(read_logs.hive_grader, "load_problems", lambda *a, **k: KEY)

    def go(logs, shipped):
        run, out = tmp_path / "myrun", tmp_path / "out"
        (run / "logs").mkdir(parents=True)
        for item, turns in logs.items():
            (run / "logs" / f"{item}.log").write_text("\n".join(sum(turns, [])), encoding="utf-8")
        (run / "answers.jsonl").write_text(
            "\n".join(json.dumps(dict(id=i, answer=a)) for i, a in shipped.items()), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["read_logs.py", str(run), "--out", str(out)])
        read_logs.main()
        with open(out / "history.csv", newline="", encoding="utf-8") as f:
            row = list(csv.DictReader(f))[-1]
        lines = (out / "myrun" / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        return row, [json.loads(l) for l in lines]
    return go


def test_j1_retries_do_not_add_votes(score):
    """One question caught five times and two missed once is 1 of 3, not 5 of 7."""
    row, rows = score({"HEAT": [turn("a", "root_task_0", "reject", f"The rate is {n} W.") for n in range(1, 6)],
                       "ROAD": [turn("b", "root_task_0", "accept", "It is 90 km.")],
                       "BOXES": [turn("c", "root_task_0", "accept", "It needs 12 crates.")]},
                      {"HEAT": "5 W", "ROAD": "90 km", "BOXES": "12 crates"})
    assert len(rows) == 7
    assert (row["caught"], row["final_wrong"], row["catch_rate"]) == ("1", "3", "0.333")
    assert (row["t3_caught"], row["t4_caught"]) == ("1/2", "0/1")


def test_j1_repeated_false_alarms_are_one_too(score):
    row, _ = score({"ROAD": [turn("a", "root_task_0", "reject", "It is 60 km.")] * 3,
                    "BOXES": [turn("b", "root_task_0", "accept", "It needs 17 crates.")]},
                   {"ROAD": "60 km", "BOXES": "17 crates"})
    assert (row["false_alarms"], row["final_right"], row["false_alarm_rate"]) == ("1", "2", "0.5")


def test_j7_the_shipped_answer_does_not_mark_the_judge(score):
    """Right text accepted and spoiled later; wrong text accepted and repaired later."""
    row, rows = score({"HEAT": [turn("a", "root_task_0", "accept", "The rate is 250 W.")],
                       "ROAD": [turn("b", "root_task_0", "accept", "It is 90 km.")]},
                      {"HEAT": "The rate is 23.2 W.", "ROAD": "It is 60 km."})
    assert {r["item"]: r["truth"] for r in rows} == {"HEAT": "right", "ROAD": "wrong"}
    assert (row["final_wrong"], row["final_right"], row["caught"]) == ("1", "1", "0")


def test_j7_a_verdict_never_borrows_another_agents_text(score):
    """A check with no verdict after it must not leave its text for the next agent."""
    stray = turn("a", "task_1", "accept", "It is 60 km.")[:2]
    _, rows = score({"ROAD": [stray, turn("b", "root_task_0", "accept", "It is 90 km.", check_line=False)]},
                    {"ROAD": "90 km"})
    assert [(r["answer"], r["truth"]) for r in rows] == [("It is 90 km.", "wrong")]


def test_j7_subtask_verdicts_stay_out_of_the_score(score):
    row, rows = score({"ROAD": [turn("a", "task_1", "reject", "It is 60 km."),
                                turn("b", "root_task_0", "accept", "It is 60 km.")]}, {"ROAD": "60 km"})
    assert [r["truth"] for r in rows] == ["none", "right"]
    assert (row["false_alarms"], row["final_right"]) == ("0", "1")
