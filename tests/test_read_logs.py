"""The judge's ruler (audit J-1, J-7): count questions, not verdicts, and grade the
text the judge read, not the answer shipped after it."""
import json
import os
import sys

import pytest

HERE = os.environ.get("HIVE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "cache_logger")]
import read_logs  # noqa: E402

KEY = {"id": "Q", "tier": 3}


def _report(text, judged=None, agent="agent_1"):
    lines = [f"  [execute()] agent={agent} role=decomposer action='REPORT' payload={text!r}"]
    if judged is not None:
        lines.append(f"  [judge-bypass-check] word_count=3 threshold=12 looks_like_code=False "
                     f"will_skip_tier2=False result={judged!r}")
    return lines


def _no(task="root_task_0"):
    return [f"Judge EXECUTE on agent_1/{task}: REASONING: it is wrong. VERDICT: reject"]


def _yes(task="root_task_0"):
    return [f'SUBTASK COMPLETE: agent_1/{task} -- "Q" -- verdict=promote (REASONING: fine. VERDICT: accept)']


@pytest.fixture
def read(tmp_path, monkeypatch):
    monkeypatch.setattr(read_logs.hive_grader, "grade_detail",
                        lambda p, text: {"score": 1.0 if "42" in text else 0.0})

    def go(lines, shipped=0.0):
        run = tmp_path / "run"
        (run / "logs").mkdir(parents=True, exist_ok=True)
        (run / "logs" / "Q.log").write_text("\n".join(lines), encoding="utf-8")
        monkeypatch.setattr(read_logs, "grade_run", lambda d: ({"Q": shipped}, {"Q": KEY}))
        summary = read_logs.read_run(run, "text", tmp_path / "out")
        with open(tmp_path / "out" / "run" / "verdicts.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh]
        return summary, rows
    return go


def test_four_rejects_of_one_question_are_one_catch(read):
    s, rows = read((_report("7", "7") + _no()) * 4)
    assert len(rows) == 4 and (s["caught"], s["final_wrong"], s["t3_caught"]) == (1, 1, "1/1")


def test_a_right_text_broken_by_the_rewrite_is_not_the_judges_miss(read):
    s, _ = read(_report("42", "42") + _yes(), shipped=0.0)
    assert (s["final_wrong"], s["final_right"], s["rewrite_broke"]) == (0, 1, 1)


def test_a_wrong_text_fixed_by_the_rewrite_is_still_the_judges_miss(read):
    s, _ = read(_report("7", "7") + _yes(), shipped=1.0)
    assert (s["caught"], s["final_wrong"], s["rewrite_fixed"]) == (0, 1, 1)


def test_a_reject_that_led_to_a_right_answer_is_a_rescue(read):
    s, _ = read(_report("7", "7") + _no() + _report("42", "42") + _yes(), shipped=1.0)
    assert (s["rescued"], s["caught"], s["false_alarms"]) == (1, 1, 0)
    s, _ = read(_report("42", "42") + _no() + _report("42", "42") + _yes(), shipped=1.0)
    assert (s["rescued"], s["false_alarms"]) == (0, 1)


def test_the_text_graded_is_the_one_the_judge_read(read):
    _, rows = read(_report("Work first. The answer is 42.", "Work first.") + _no())
    assert rows[0]["answer"] == "Work first." and rows[0]["truth"] == "wrong"
    _, rows = read(_report("It is 42.") + _yes())              # no trimmed copy in the log: the REPORT
    assert rows[0]["truth"] == "right"


def test_a_subtask_is_never_scored_only_marked(read):
    s, rows = read(_report("42", "42") + _no("task_9"))
    assert rows[0]["truth"] == "none" and rows[0]["matches_key"] is True
    assert (s["final_checks"], s["false_alarms"]) == (0, 0)


def test_stale_judged_and_interleaved_agents_do_not_bleed(read):
    # Agent 1 gets a tier-2 WARN after [judge-bypass-check]; Agent 2 later gets a
    # tier-3 accept without its own [judge-bypass-check] -> must read Agent 2's REPORT, not Agent 1's!
    lines = [
        "  [execute()] agent=agent_1 role=executor action='REPORT' payload='wrong 7'",
        "  [judge-bypass-check] agent=agent_1 word_count=2 threshold=12 looks_like_code=False will_skip_tier2=False result='wrong 7'",
        "Judge WARN on agent_1/task_1: drifted",
        "  [execute()] agent=agent_2 role=decomposer action='REPORT' payload='42'",
        'SUBTASK COMPLETE: agent_2/root_task_0 -- "Q" -- verdict=promote (**VERDICT:** ACCEPT)',
    ]
    s, rows = read(lines, shipped=1.0)
    assert len(rows) == 1
    assert rows[0]["agent"] == "agent_2" and rows[0]["answer"] == "42" and rows[0]["truth"] == "right"


def test_no_verdict_reason_is_clean_and_does_not_distort_denominators(read):
    lines = _report("7", "7") + ["Judge NO VERDICT on agent_1/root_task_0: stopped before ruling"]
    s, rows = read(lines, shipped=0.0)
    assert len(rows) == 1
    assert rows[0]["verdict"] == "unknown"
    assert rows[0]["reason"] == "stopped before ruling"
    assert s["no_verdict"] == 1
    assert (s["final_wrong"], s["final_right"], s["catch_rate"], s["false_alarm_rate"]) == (0, 0, "", "")
