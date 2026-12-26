"""J-8, second half: the next agent's one-clause note carries the right figure, but only one code computed."""
import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

import judge_desk as desk  # noqa: E402

BY_ID = {c[0]: c for c in desk.CASES}


def told(case, critique, monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    return desk.run_case(BY_ID[case], "full", lambda prompt: critique + "\n\nVERDICT: reject")["next_agent_told"]


# Critiques as the real judge wrote them on 26 December.
@pytest.mark.parametrize("case, critique, figure", [
    ("false-sum", "The OUTPUT claims the sum of 100 + 200 + 300 + 400 + 500 is 1,400, but the correct arithmetic "
                  "shows the sum is 1,500. This is a clear arithmetic error.", "1,500"),
    ("false-buffer", "The agent's calculation of 1,600 x 1.1 is incorrect. The correct result of 1,600 x 1.1 is "
                     "1,760, not 1,616.", "1,760"),
    ("false-scale", "The agent's calculation of 40 / 10 / 10,000 = 0.004 is incorrect. The correct arithmetic is "
                    "40 / 10 = 4, then 4 / 10,000 = 0.0004 N/mm2.", "0.0004"),
    ("near-miss", "The OUTPUT incorrectly states that 2,000 \u00d7 0.51 equals 1,025, but the correct calculation is "
                  "2,000 \u00d7 0.51 = 1,020. The figure 1,025 is not derived from the given numbers.", "1,020"),
])
def test_the_correction_reaches_the_next_agent(case, critique, figure, monkeypatch):
    note = told(case, critique, monkeypatch)
    assert ". Checked by code: " in note and figure in note.split("Checked by code", 1)[1]


@pytest.mark.parametrize("case, critique", [
    ("sum-short", "It misses Sunday. The right total is 420 + 380 + 510 = 1,300 people."),    # the judge's sum is wrong
    ("ln-wrong", "The gap is wrong. The answer is 40 * ln(60/30) = 27.7 minutes."),           # code cannot check it
    ("ln-wrong", "The gap should be a difference (90 - 30 = 60). The formula is misapplied."),  # true, but beside the point
    ("trip-short", "It leaves out the helpers. The cost is 900 x 45 = 40,500 rupees."),       # already in the report
    ("sum-short", "It misses the third day."),
])
def test_nothing_unchecked_is_passed_on(case, critique, monkeypatch):
    assert "Checked by code" not in told(case, critique, monkeypatch)


def test_long_clause_and_scale_correction_survive_ghost_300_char_cap(monkeypatch):
    """A 120-char first clause + scale false-equation note used to exceed 300 chars,
    causing Agent._ghost_context_str() to drop the entire 'Checked by code:' sentence."""
    monkeypatch.setenv("HIVE_SERVING", "v2")
    req = "A force of 120,000 N is shared equally by 100 plates of 10,000 mm2 each. What is the pressure on one plate?"
    rep = "The pressure is 120,000 / 100 / 10,000 = 1.200 N/mm2."
    long_crit = (
        "The OUTPUT claims that dividing 120,000 N equally across all 100 plates of 10,000 mm2 each gives a "
        "pressure of 1.200 N/mm2, which is off by ten."
    )
    case = ("long-scale", "false", req, rep, False, "120000/100/10000")
    rendered = desk.run_case(case, "full", lambda p: long_crit + "\n\nVERDICT: reject")["next_agent_told"]
    assert "Checked by code:" in rendered and "0.12" in rendered
    assert "last_task" not in rendered   # desk inspects rendered prompt text, not raw dict repr


def test_wrong_operator_multiplicity_and_whole_rounding_are_never_vouched(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    # Wrong operator on same operands (near-miss report multiplied, judge added)
    assert "Checked by code" not in told("near-miss", "The total should be 2,000 + 0.51 = 2,000.51 dollars.", monkeypatch)
    # Valid whole-number ceiling rounding (vans-right) must not be contradicted with 2.93
    assert "Checked by code" not in told("vans-right", "1,760 / 600 = 2.93, not 3 vans.", monkeypatch)
    # Operand multiplicity mismatch (100 + 100 vs 100 + 100 + 100)
    case_mult = ("mult", "near", "Two items at 100 dollars each. Total?", "Total is 100 + 100 = 200.8 dollars.", False, "200")
    out_mult = desk.run_case(case_mult, "full", lambda p: "The sum is 100 + 100 + 100 = 300.\n\nVERDICT: reject")["next_agent_told"]
    assert "Checked by code" not in out_mult


def test_near_miss_correction_survives_intermediate_drop_and_shared_operand(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    # Same sentence includes an unverified intermediate step (2,000 x 0.5 = 1,000)
    note = told("near-miss", "Since 2,000 x 0.5 = 1,000, the actual total is 2,000 x 0.51 = 1,020, not 1,025.", monkeypatch)
    assert "Checked by code: 2,000 x 0.51 = 1,020." in note
    assert "1,000" not in note

    # Multi-equation report sharing an operand (1,760) between a right equation and a near-miss
    req = "1,760 doses at 180 rupees and 0.51 kg each."
    rep = "Cost is 1,760 x 180 = 316,800 rupees and weight is 1,760 x 0.51 = 900 kg."
    case_shared = ("shared", "near", req, rep, False, "1760*0.51")
    out_shared = desk.run_case(
        case_shared, "full", lambda p: "Weight is 1,760 x 0.51 = 897.6 kg, not 900.\n\nVERDICT: reject"
    )["next_agent_told"]
    assert "Checked by code: 1,760 x 0.51 = 897.6." in out_shared
