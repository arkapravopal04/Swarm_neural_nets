"""The Kaggle check of J-10, J-11 and J-15: a scripted judge through the real path. Made-up cases only."""
import json
import os
import sys

import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
import retry_check as rc  # noqa: E402

ASK = "A tank holds 40 litres and loses 5 litres an hour. How many hours until it is empty?"
CASE = {"id": "a1", "item": "Q1", "kind": "nudge_big", "expect": "reject", "task": ASK, "output": "It takes 12 hours."}
GOOD = dict(CASE, id="a0", kind="control", expect="accept", output="It takes 40 / 5 = 8 hours.")
YES = "It adds up.\n\nVERDICT: accept"
NO = "The answer of 12 hours is incorrect. At 5 litres an hour it is empty sooner.\n\nVERDICT: reject"
BUSY = {"quiet": [True, False, True, True], "busy": [True, False, True, True], "quiet_s": 1, "busy_s": 2}


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.delenv("HIVE_JUDGE_THINK", raising=False)


def says(*replies, greedy=False):
    replies = list(replies)

    def fn(prompt):
        return replies.pop(0)
    fn.greedy = greedy
    return fn


def test_looks_and_the_same_report_again():
    row = rc.run_retry(CASE, says(YES, NO), True)
    assert row["looks"] == ["accept", "reject"] and not row["accepted"]
    assert row["calls_when_handed_in_again"] == 0 and not row["accepted_when_handed_in_again"]
    assert "sooner" in row["note"] and not row["bare"]
    row = rc.run_retry(GOOD, says(YES, YES), True)
    assert row["accepted"] and row["looks"] == ["accept", "accept"] and row["calls_when_handed_in_again"] is None
    assert rc.run_retry(GOOD, says(YES, greedy=True), False)["looks"] == ["accept"]


def rows(tmp_path):
    think = [{"id": "a1", "expect": "reject", "seconds": 1, **rc.run_retry(CASE, says(YES, NO), True)},
             {"id": "a0", "expect": "accept", "seconds": 1, **rc.run_retry(GOOD, says(YES, YES), True)}]
    fast = [{"id": "a1", "expect": "reject", "seconds": 1, **rc.run_retry(CASE, says(NO, greedy=True), False)}]
    return {"think": think, "fast": fast}


def test_a_good_run_passes_and_each_fault_fails(tmp_path):
    arms = rows(tmp_path)
    text = rc.report(arms, BUSY)
    assert "FAIL" not in text and text.count("PASS") == 6

    def fails(item, change, busy=BUSY):
        bad = json.loads(json.dumps(arms))
        change(bad)
        return any(ln.startswith(item) and " FAIL " in ln for ln in rc.report(bad, busy).splitlines())
    assert fails("J-10 twice", lambda a: a["think"][1].update(looks=["accept"], second_look=None))
    assert fails("J-10 fast", lambda a: a["fast"][0].update(second_look="accept"))
    assert fails("J-10 same", lambda a: a["think"][0].update(calls_when_handed_in_again=1))
    assert fails("J-10 worth it", lambda a: (a["think"][0].update(second_look="accept"), a["think"][1].update(second_look="reject")))
    assert fails("J-10 worth it", lambda a: a["think"][0].update(second_look="accept"))   # 0 stopped, 0 lost is no win
    assert fails("J-15", lambda a: a["think"][0].update(bare=True))
    assert fails("J-11", lambda a: None, dict(BUSY, busy=[True, False, True, "timeout"]))
    assert "  think a1:" in text and "  fast  a1:" in text


def test_a_stopped_run_goes_on_and_another_commit_is_refused(tmp_path):
    pytest.importorskip("torch")
    saved = []
    rc.run_all("fast", says(NO, greedy=True), [CASE], tmp_path, {"commit": "a"},
               on_save=lambda rs: saved.append(len(rs)), save_every=1)
    assert saved == [1]
    got = rc.run_all("fast", says(YES, greedy=True), [CASE, GOOD], tmp_path, {"commit": "a"})
    assert [r["id"] for r in got] == ["a1", "a0"]
    with pytest.raises(RuntimeError, match="another run"):
        rc.run_all("fast", says(), [CASE], tmp_path, {"commit": "b"})
    with pytest.raises(RuntimeError, match="another run"):
        rc.run_all("fast", says(), [CASE], tmp_path, {"commit": "a"}, seed=99)


def test_the_notebook_has_four_cells_that_compile(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "NOTEBOOK", tmp_path / "n.ipynb")
    monkeypatch.setattr(rc, "LAST_RUN", tmp_path / "last.jsonl")
    monkeypatch.setattr(rc.fire_drill, "all_cases", lambda: [CASE, GOOD])
    (tmp_path / "last.jsonl").write_text('{"id": "a1", "verdict": "accept"}\n{"id": "a0", "verdict": "accept"}\n')
    rc.make(None)
    cells = json.loads((tmp_path / "n.ipynb").read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells]
    assert len(cells) == 4 and all(c["cell_type"] == "code" for c in cells)
    for c in code:
        compile(c.replace("!pip", "#"), "cell", "exec")
    assert "commit and push first" in code[0] and "before_after" not in code[0] and "!pip" in code[0]
