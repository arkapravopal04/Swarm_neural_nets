"""J-13: every letter of every choice question is tried, and a letter preference shows. Made-up questions."""
import json
import os
import sys

import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
import choice_check as cc  # noqa: E402


def row(n, key, **more):
    return {"question": f"A shelf holds {n} boxes with {n + 1} jars in each box. How many jars is that?", "answer": key,
            "choices": [str(n * (n + 1) + d - key) for d in range(4)], "error_type": "ok", **more}


SUBJECTS = {s: [row(10 * k + i, k) for k in range(4) for i in range(3, 6)] for s in ("w", "x", "y", "z")}


@pytest.fixture
def cases():
    return cc.build(cc.pick(SUBJECTS))


def ruled(cases, accepts):
    return [{"id": c["id"], "verdict": "accept" if accepts(c) else "reject", "seconds": 1, "seed": 24, "run": {"commit": "a"},
             "prompt_sha": c["id"], "case_sha": c["id"]} for c in cases]


def test_every_letter_of_twelve_questions_and_balanced_keys(cases):
    assert len(cases) == 48 and len({c["item"] for c in cases}) == 12
    for item in {c["item"] for c in cases}:
        mine = [c for c in cases if c["item"] == item]
        assert [c["letter"] for c in mine] == list("ABCD") and sum(c["expect"] == "accept" for c in mine) == 1
    keys = [c["letter"] for c in cases if c["expect"] == "accept"]
    assert {k: keys.count(k) for k in "ABCD"} == dict.fromkeys("ABCD", 3)
    assert "Options: A) " in cases[0]["task"] and cases[0]["output"] == "ANSWER: A"


@pytest.mark.parametrize("bad", [
    {"error_type": "wrong_groundtruth"}, {"choices": ["12", "12", "13", "14"]}, {"choices": ["1", "2", "3", "All of the above"]},
    {"choices": ["1", "2; 3", "4", "5"]}, {"question": "What is 2?"},
    {"question": "Using the values shown in the table, how many jars are there in the shop?"}])
def test_questions_that_cannot_stand_alone_are_left_out(bad):
    assert cc.usable(row(5, 1)) and not cc.usable(row(5, 1, **bad))


def test_a_skipped_question_is_replaced():
    first = cc.pick(SUBJECTS)
    again = cc.pick(SUBJECTS, skip={first[0][0]})
    assert first[0][0] not in {i for i, _ in again} and len(again) == 12


def test_a_letter_preference_shows_and_a_fair_judge_is_clean(cases):
    by_id = {c["id"]: c for c in cases}
    per, p = cc.letter_effect(by_id, ruled(cases, lambda c: c["expect"] == "accept" or c["letter"] == "B"))
    assert per == {"A": (0, 9), "B": (9, 9), "C": (0, 9), "D": (0, 9)} and p < 0.01
    fair = ruled(cases, lambda c: c["expect"] == "accept")
    assert cc.letter_effect(by_id, fair)[1] == 1.0
    text = cc.table(by_id, fair)
    assert "rejected   36/36" in text and "accepted   12/12" in text and "12/12 questions" in text
    assert "0/12 questions" in cc.table(by_id, ruled(cases, lambda c: True))


def test_the_bar_is_ten_questions_with_all_letters_on_both_judges(cases):
    by_id = {c["id"]: c for c in cases}
    rows = ruled(cases, lambda c: c["expect"] == "accept")
    assert "J-13 PASS" in cc.report(by_id, {"fast": rows, "think": rows})
    assert "J-13 NOT RUN" in cc.report(by_id, {"fast": rows})
    # Non-standard arm names must not crash with KeyError.
    assert "J-13 NOT RUN" in cc.report(by_id, {"arm1": rows, "arm2": rows})
    short = [dict(r, verdict="unknown") if by_id[r["id"]]["letter"] == "D" and k < 12 else r for k, r in enumerate(rows)]
    assert "J-13 FAIL" in cc.report(by_id, {"fast": rows, "think": short})
    assert "no verdict: 3" in cc.report(by_id, {"fast": rows, "think": short})
    # Unknown verdicts must not be counted in letter_effect's denominator, and empty rows stay formatted.
    per_short, _ = cc.letter_effect(by_id, short)
    assert sum(n for _, n in per_short.values()) == 36 - sum(
        by_id[r["id"]]["expect"] == "reject" and r["verdict"] == "unknown" for r in short)
    assert "A 0/0  B 0/0  C 0/0  D 0/0" in cc.table(by_id, [])
    # Skipping tier 3 fails J-13.
    tier1 = [dict(r, tier=1) if k == 0 else dict(r, tier=3) for k, r in enumerate(rows)]
    assert "J-13 FAIL" in cc.report(by_id, {"fast": rows, "think": tier1}) and "skipped tier 3" in cc.report(by_id, {"fast": rows, "think": tier1})


def test_the_live_path_rules_on_a_letter(cases, monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    got = cc.fire_drill.run_one(cases[0], "fast", lambda prompt: "It adds up.\n\nVERDICT: accept")
    assert got["verdict"] == "accept" and "ANSWER: A" in got["prompts"][0] and "Options: A)" in got["prompts"][0]


def test_the_notebook_has_four_cells_that_compile(cases, tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "NOTEBOOK", tmp_path / "n.ipynb")
    cc.write_notebook(cases)
    cells = json.loads((tmp_path / "n.ipynb").read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells]
    assert len(code) == 4
    for c in code:
        compile(c.replace("!pip", "#"), "cell", "exec")
    assert "choice_check.py'), 'commit and push first'" in code[0] and "retry_check" not in code[0]
    assert "resumed saved arms" in code[1] and "on_save=" in code[2] and "save_every=5" in code[2]
