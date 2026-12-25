"""judge_desk.py must say FAIL when J-6, J-8 or J-9 is missing, and one failing case must not end the notebook."""
import subprocess
import sys

import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

import fix_check  # noqa: E402
import judge_desk as desk  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402

BY_ID = {c[0]: c for c in desk.CASES}


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


def fake(critique, ruling="accept"):
    def judge(prompt):
        judge.last = {"tokens": 9, "capped": False}
        return critique
    judge.verdict_call = lambda prompt: ruling
    return judge


def lines(rows):
    text = desk.report(rows)
    return {l.split()[0]: l.split()[1] for l in text.splitlines() if l.startswith("J-")}, text


def rows_of(ids, critique, tmp_path, mode="full", ruling="accept"):
    return desk.run_desk(mode, fake(critique, ruling), tmp_path, cases=[BY_ID[i] for i in ids])


def test_the_answers_marked_right_are_right():
    for name, kind, _, said, right, truth in desk.CASES:
        assert desk.states(said.rsplit("=", 1)[1], desk._value(truth)) == right, name


def test_the_fixed_code_passes(tmp_path):
    rows = rows_of(["false-sum", "false-scale", "ln-right", "vans-right", "round-right"], "It follows.\nVERDICT: accept", tmp_path)
    got, text = lines(rows)
    assert got == {"J-6": "NOT", "J-8": "PASS", "J-9": "PASS"}, text
    assert (tmp_path / "desk_full.jsonl").read_text(encoding="utf-8").count("\n") == 5


@pytest.mark.parametrize("ruling, verdict", [("accept", "accept"), ("reject", "reject"), ("hmm", "unknown")])
def test_a_critique_without_a_verdict_is_asked_again(tmp_path, ruling, verdict):
    rows = rows_of(["sum-right"], "The first figure is", tmp_path, "cut", ruling)
    assert rows[0]["verdict"] == verdict and rows[0]["critiques"][0]["asked_again"]


def test_j6_missing_is_called_out(tmp_path, monkeypatch):
    monkeypatch.setattr(Judge, "_ask_for_ruling", lambda *a, **k: "")
    got, text = lines(rows_of(["sum-right", "sum-short"], "The first figure is", tmp_path, "cut"))
    assert got["J-6"] == "FAIL", text


def test_j8_missing_is_called_out(tmp_path, monkeypatch):
    import re
    never = re.compile(r"(?!)")
    monkeypatch.setattr(Orchestrator, "_CUT_BEFORE_RE", never)
    monkeypatch.setattr(Orchestrator, "_CUT_AFTER_RE", never)
    got, text = lines(rows_of(["ln-right"], "It follows.\nVERDICT: accept", tmp_path))
    assert got["J-8"] == "FAIL", text


def test_j9_missing_is_called_out(tmp_path, monkeypatch):
    monkeypatch.setattr(Orchestrator, "_false_equation_note", lambda self, result: "")
    got, text = lines(rows_of(["false-sum"], "It follows.\nVERDICT: accept", tmp_path))
    assert got["J-9"] == "FAIL", text


@pytest.mark.parametrize("steps, bad", [
    ("1,310 = 420 + 380 + 510", 0),
    ("46.67 = 84,000 / 1,800 (rounded from 46.666667)", 0),
    ("0.004 = 40 / 10 / 10,000", 1),
    ("1,025 = 2,000 x 0.51", 1),
    ("75% = 45,000 / 60,000", 0),
    ("5% = 45 / 900 * 100", 0),
    ("65% = 100 - 35", 0),
    ("25% = 100 / 4", 0),
    ("0.05% = 45 / 900", 1),
    ("500% = 45 / 900 * 100", 1),
])
def test_vouching_is_checked_independently(steps, bad):
    prompt = f"ARITHMETIC CHECKED BY CODE (the OUTPUT's own equations): {steps}. These steps are right; do not recompute it"
    assert len(desk.wrongly_vouched(prompt)) == bad


def test_misread_accepts_currency_prefixes_and_slipped_requires_real_verdict():
    assert desk.misread(
        "the OUTPUT writes 900 * 45 = 41,000, but 900 * 45 = 40,500",
        "The train costs 900 * 45 = Rs. 41,000.",
    ) is None
    assert desk.misread(
        "the OUTPUT writes 900 * 45 = 41,000, but 900 * 45 = 40,500",
        "The train costs 900 * 45 = **INR 41,000**.",
    ) is None
    ruling = {
        "critiques": [{"asked_again": False, "verdict": "reject",
                       "critique": "I cannot reach a verdict. Accept or reject?"}],
        "recheck_note": None,
        "prompts": [""],
    }
    assert len(desk.check([ruling])["slipped"]) == 1


def test_the_real_note_is_what_the_check_reads(tmp_path):
    prompt = rows_of(["sum-right"], "It follows.\nVERDICT: accept", tmp_path)[0]["prompts"][0]
    assert "(the OUTPUT's own equations): " in prompt and ". These steps are right" in prompt


def test_out_of_memory_in_one_case_does_not_end_the_run(tmp_path):
    calls = []

    def judge(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return "It follows.\nVERDICT: accept"
    rows = desk.run_desk("full", judge, tmp_path, cases=desk.CASES[:2])
    assert "out of memory" in rows[0]["error"] and rows[1]["verdict"] == "accept"
    assert "ERROR" in desk.report(rows)


def test_a_program_left_running_is_reported():
    _, before = fix_check.leftovers()
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert any(l.startswith(f"LEFT RUNNING: {p.pid} ") for l in fix_check.leftovers(before)[0])
        assert not any(f"LEFT RUNNING: {p.pid} " in l for l in fix_check.leftovers(before | {p.pid})[0])
    finally:
        p.kill()
        p.wait()
