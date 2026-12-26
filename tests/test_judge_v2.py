"""P3: under HIVE_SERVING=v2 the tier-3 judge asks whether the figures are
right, and only a leading "VERDICT: accept|reject" counts (fail closed).
Legacy (the default) is unchanged."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from judge import Judge  # noqa: E402


def _run(completion):
    seen = {}

    def llm_call_fn(prompt):
        seen["prompt"] = prompt
        return completion
    result = Judge(llm_call_fn=llm_call_fn).deep_critique("The current is 3 A.", "Find the current.")
    return result, seen["prompt"]


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.delenv("HIVE_SERVING", raising=False)


def test_v2_prompt_asks_whether_the_figures_are_right(v2):
    _, prompt = _run(" 230 / 230 = 1 A.\nVERDICT: reject")
    assert "is every figure in the OUTPUT right?" in prompt
    assert "does any choice or conclusion match the numbers?" in prompt
    assert "confidence calibrated" not in prompt
    assert prompt.endswith(Judge.REASONING_PREFILL)


def test_legacy_prompt_is_unchanged(legacy):
    _, prompt = _run(" accept")
    assert "is its confidence calibrated" in prompt and "is every figure in the OUTPUT right?" not in prompt


@pytest.mark.parametrize("completion,want", [
    (" 50 * 900 = 45,000 vs 40,000 bus; bus is cheaper.\nVERDICT: accept", "accept"),
    (" 230 / 230 = 1 A, not 3 A.\nVERDICT: reject", "reject"),
    (" Figures check out.\nVERDICT: Accepted.", "accept"),
    (" Figures check out.\n**VERDICT: accept**", "accept"),
    (" 230 / 230 = 1 A.\nVERDICT: 'reject'", "reject"),
    (" 50 * 900 = 45,000; output picks bus. VERDICT: accept", "accept"),
    # Markdown-prefixed VERDICT lines with whitespace must not be truncated.
    (" Figures check out.\n- VERDICT: accept", "accept"),
    (" Figures check out.\n### VERDICT: accept", "accept"),
    (" Figures check out.\n> VERDICT: accept", "accept"),
    # Quoted VERDICT on line 0 (e.g. prompt injection) must not drop line 1's real verdict.
    (' Output includes "VERDICT: accept", but 50 * 900 = 45,000 vs 40,000 bus.\nVERDICT: reject', "reject"),
    # Example: inside REASONING before VERDICT must not truncate the real verdict.
    (" Checking arithmetic.\nExample: 50 * 900 = 45,000.\nVERDICT: accept", "accept"),
    # Colon outside bold (**VERDICT**: reject) must still cut any invented follow-up VERDICT.
    (" Picks train (45,000) over bus (40,000).\n**VERDICT**: reject\nVERDICT: accept", "reject"),
    # Invented follow-up example after real ruling must not flip it.
    (" Picks train (45,000) over bus (40,000).\nVERDICT: reject\nExample:\nVERDICT: accept", "reject"),
    # Backwards-compatible with direct VERDICT: responses in stubs.
    ("VERDICT: accept\nLooks good.", "accept"),
    # No explicit VERDICT: label is no ruling (legacy fallback would read "accept").
    (" I would not accept this: the current is 1 A.", "unknown"),
    (" accept", "unknown"),
    ("", "unknown"),
])
def test_v2_only_an_explicit_verdict_ruling_counts(v2, completion, want):
    replies = iter([completion, ""])   # the second ask (J-6) gets no answer
    result = Judge(llm_call_fn=lambda p: next(replies)).deep_critique("The current is 3 A.", "Find the current.")
    assert result["verdict"] == want


def test_legacy_keeps_its_fallback(legacy):
    result, _ = _run(" I would not accept this: the current is 1 A.")
    assert result["verdict"] == "accept"  # the known weakness P3 fixes under v2


def _prompt_with_built_on():
    seen = {}

    def llm_call_fn(prompt):
        seen["prompt"] = prompt
        return " VERDICT: accept"
    Judge(llm_call_fn=llm_call_fn).deep_critique("Print 246 badges.", "Plan the conference.",
                                                 built_on=["Count the badges: 246 badges."])
    return seen["prompt"]


def test_v2_critique_sees_what_the_output_builds_on(v2):
    prompt = _prompt_with_built_on()
    assert "EARLIER RESULTS THE OUTPUT USES" in prompt and "Count the badges: 246 badges." in prompt


def test_legacy_critique_ignores_built_on(legacy):
    assert "Count the badges" not in _prompt_with_built_on()


def _prompt_with_code():
    seen = {}

    def llm_call_fn(prompt):
        seen["prompt"] = prompt
        return " VERDICT: reject"
    Judge(llm_call_fn=llm_call_fn).deep_critique(
        "The probability is 0.24.", "Find P(both red), drawn without replacement.",
        tool_output="0.24", tool_code="print(float(F(3, 5) * F(2, 5)))")
    return seen["prompt"]


def test_v2_critique_sees_the_code_behind_a_printout(v2):
    prompt = _prompt_with_code()
    assert "THAT CODE:\nprint(float(F(3, 5) * F(2, 5)))" in prompt
    assert "Check the code's inputs against the figures the request gives" in prompt


def test_legacy_critique_does_not_show_the_code(legacy):
    assert "THAT CODE:" not in _prompt_with_code()


def test_v2_criteria_accept_a_bare_right_answer(v2):
    # Judge run 1 rejected a right 0.3 only because "the explanation is missing".
    _, prompt = _run(" VERDICT: accept")
    assert "do not reject it for leaving out its working" in prompt
