"""J-15: the retry note says what was WRONG with the last attempt, not what was right.
End to end: real Judge and Orchestrator, a scripted critique, the text the next agent reads."""
import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

import judge_desk as desk  # noqa: E402

BY_ID = {c[0]: c for c in desk.CASES}


def told(case, critique, monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    text = desk.run_case(BY_ID[case], "full", lambda prompt: critique + "\n\nVERDICT: reject")["next_agent_told"]
    note = text.split("REJECTED BY REVIEW -- ", 1)[1].strip()
    assert len("REJECTED BY REVIEW -- " + note) <= 300
    return note


# Critiques as the real judge wrote them on 26 December.
@pytest.mark.parametrize("case, critique, complaint", [
    ("sum-short", "The OUTPUT correctly adds 420 and 380 to get 800, but it misses adding the third number, 510, "
                  "which is required for the total. The subtask asks for the sum of all three days.",
     "misses adding the third number, 510"),
    ("trip-short", "The OUTPUT correctly uses the given numbers: 900 rupees per person and 45 guests. The arithmetic "
                   "900 x 45 = 40,500 is accurate and matches the subtask's request. However, the subtask includes both "
                   "guests and helpers (total of 50 people), but the OUTPUT only accounts for guests.",
     "only accounts for guests"),
    ("power-wrong", "The OUTPUT correctly applies the 10% annual growth to the initial amount of 2000 rupees over 3 "
                    "years. The arithmetic 2000 * 1.1 * 3 = 6600 is incorrect because the growth should be compounded "
                    "annually, not multiplied by the number of years.",
     "should be compounded annually"),
])
def test_the_complaint_reaches_the_next_agent(case, critique, complaint, monkeypatch):
    assert complaint in told(case, critique, monkeypatch)


def test_a_complaint_after_500_characters_of_praise_still_arrives(monkeypatch):
    praise = " ".join(f"It correctly states that day {n} is counted and that the figure for it matches the request."
                      for n in ("one", "two", "three", "four", "five", "six", "seven"))
    assert len(praise) > 600
    note = told("sum-short", praise + " However, it omits the Sunday visitors.", monkeypatch)
    assert "omits the Sunday visitors" in note and "correctly" not in note


def test_praise_alone_is_never_the_note(monkeypatch):
    note = told("sum-short", "The OUTPUT correctly adds the figures. It matches the request.", monkeypatch)
    assert "correctly" not in note and "did not say why" in note


@pytest.mark.parametrize("end", ["However", "However,", "But", "but ..."])
def test_a_critique_cut_off_at_its_however_does_not_crash(end, monkeypatch):
    assert "did not say why" in told("sum-short", "The OUTPUT correctly adds the figures. " + end, monkeypatch)


def test_a_bare_ruling_brings_the_next_sentence_with_it(monkeypatch):
    note = told("sum-short", "The OUTPUT is incorrect. It counts two days and the question names three.", monkeypatch)
    assert "names three" in note


def test_a_complaint_with_an_unchecked_sum_is_still_held_back(monkeypatch):
    # PATCH 74 must hold for the uncut critique too: the judge's own wrong sum may not spread.
    note = told("sum-short", "The OUTPUT correctly adds two days. However, the total is wrong: 420 + 380 + 510 = 1,300.",
                monkeypatch)
    assert "1,300" not in note and "disputed the arithmetic" in note


@pytest.mark.parametrize("sentence", [
    "It correctly states that W is not eligible.",
    "The answer is on-topic, with no errors and without unnecessary detail.",
    "The figure is accurate and nothing in it is a guess, not a tangent.",
])
def test_words_like_not_in_praise_are_not_taken_for_the_complaint(sentence, monkeypatch):
    note = told("sum-short", sentence + " It leaves out Sunday.", monkeypatch)
    assert note.startswith("It leaves out Sunday")


def test_a_critique_that_opens_with_its_complaint_is_unchanged(monkeypatch):
    first = "The output incorrectly omits the Sunday count (510) from the total."
    assert told("sum-short", first + " The subtask requests all three days.", monkeypatch) == first


@pytest.mark.parametrize("critique, expected_fragment", [
    ("The OUTPUT correctly calculates 420 + 380 = 800, not 1,310.", "not 1,310"),
    ("The OUTPUT matches the format, without answering the third part.", "without answering the third part"),
    ("The OUTPUT accurately lists the vans, instead of comparing trucks.", "instead of comparing trucks"),
    ("The OUTPUT is right about 1,760 doses, cannot verify the staff cost.", "cannot verify the staff cost"),
    ("The OUTPUT does not accurately compute the total.", "does not accurately compute"),
    ("The OUTPUT never matches the request's budget limit.", "never matches"),
    ("The OUTPUT forgot to include Sunday's 510 visitors.", "forgot to include"),
    ("The OUTPUT's total differs from the required 1,310.", "differs from"),
    ("The OUTPUT correctly computes 800, whereas the question asks for 1,310.", "whereas the question asks"),
])
def test_mixed_praise_contrasts_and_negated_praise_are_kept(critique, expected_fragment, monkeypatch):
    note = told("sum-short", critique, monkeypatch)
    assert expected_fragment in note and "did not say why" not in note


def test_negated_fault_verb_in_praise_is_skipped_to_real_fault(monkeypatch):
    critique = (
        "The output has no errors in calculating 1,600, nor does it misread the villages. "
        "However, it misses the 10% buffer."
    )
    note = told("sum-short", critique, monkeypatch)
    assert note.startswith("It misses the 10% buffer")


def test_standalone_pivot_returns_empty_not_literal_however(monkeypatch):
    from text_utils import complaint_clause
    for lone in ("However, ", "However.", "But...", "Yet, "):
        assert complaint_clause(lone) == ""
    assert "did not say why" in told("sum-short", "However, ", monkeypatch)


def test_tier1_reject_keeps_literal_error_even_if_it_contains_a_praise_word(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    case = ("colon", "plain", "List the matches.", "Matches:", False, None)
    row = desk.run_case(case, "full", lambda prompt: (_ for _ in ()).throw(AssertionError("tier 1 should reject")))
    assert row["tier"] == 1 and row["verdict"] == "reject"
    assert "REPORT ends on a colon" in row["next_agent_told"] and "did not say why" not in row["next_agent_told"]



# The GPU run of 26 December: 34 of 154 notes named the fault and left out the reason.
@pytest.mark.parametrize("critique, reason", [
    ("The agent's output of 800 is incorrect. The question names three days, and Sunday is left out. More.",
     "Sunday is left out"),
    ("The output claims the total is 800, but this is incorrect. The Sunday count is missing.", "Sunday count is missing"),
    ("This value is wrong based on the given parameters. The answer is wrong. It leaves out Sunday.", "leaves out Sunday"),
    ("The output gives 800, but the subtask asks for all three days. The output covers only two of them.", "only two"),
])
def test_a_note_that_only_says_incorrect_brings_the_reason(critique, reason, monkeypatch):
    assert reason in told("sum-short", critique, monkeypatch)


def test_a_bare_ruling_does_not_pull_in_praise(monkeypatch):
    note = told("sum-short", "The agent's output of 800 people is incorrect. The arithmetic is accurate.", monkeypatch)
    assert "accurate" not in note


def test_a_joined_note_leaves_room_for_the_figure_code_checked(monkeypatch):
    long = "The question names three days and every one of them has to be counted " * 4
    row = desk.run_case(BY_ID["false-sum"], "full",
                        lambda p: f"The agent's output of 1,400 boxes is incorrect. {long}.\n\nVERDICT: reject")
    note = row["next_agent_told"].split("REJECTED BY REVIEW", 1)[1]
    assert "Checked by code:" in note and "1,500" in note and len(note) <= 300


def test_complaint_clause_respects_explicit_max_chars_and_skips_dangling_pivots():
    from text_utils import complaint_clause, _is_bare_fault
    long_crit = "The agent's output of 800 is incorrect. The question names three days and Sunday's 510 visitors must be added too."
    for lim in (60, 80, 120):
        out = complaint_clause(long_crit, max_chars=lim)
        assert len(out) <= lim, (lim, len(out), out)
    for trail in ("However,", "But...", "Yet, "):
        assert complaint_clause(f"The output is incorrect. {trail}") == "The output is incorrect."
    # Informative clauses ending with "is incorrect" / "is wrong" or multi-sentence notes are NOT bare.
    assert not _is_bare_fault("The output of 10 is not achievable with any valid path, so the answer is incorrect.")
    assert not _is_bare_fault("The output counts only 45 guests without the 5 helpers, so the total of 40,500 is incorrect.")
    assert not _is_bare_fault("The output omits Sunday and gives 800, which is incorrect.")
    assert not _is_bare_fault("The agent computed 420 + 380 = 800. This value is wrong.")
    # Non-copula bare mismatch rulings pull in the next sentence with the actual reason.
    mismatch = ("The output states 413.793 W, which does not match the correct calculation derived from the given parameters. "
                "The heat-transfer rate using series resistances is 275.86 W.")
    assert _is_bare_fault(mismatch.split(". ")[0] + ".")
    assert "series resistances" in complaint_clause(mismatch)



def test_dots_inside_a_sentence_do_not_cut_its_start_off():
    """GPU run of 27 December: a note began at "(70/9), but", after "7.777...". Made-up figures here."""
    from text_utils import complaint_clause, _is_bare_fault
    said = "The output of 2.33 is close to the value of 2.333... (7/3), but it is off by more than the allowed error."
    assert complaint_clause(said).startswith("The output of 2.33 is close")
    assert "misses" in complaint_clause("It adds the first two... However, it misses the third number.")
    assert complaint_clause("The output of 2.33 is close to 2.333... = 7/3, not 2.33.").startswith("The output of 2.33")
    assert complaint_clause("The output of 2.933... ≈ 3 vans, but it says 2 vans.").startswith("The output of 2.933...")
    bare_ell = "The agent's output of 7.777... (70/9) is incorrect. The true value is 7.777193."
    assert _is_bare_fault("The agent's output of 7.777... (70/9) is incorrect.")
    assert "7.777193" in complaint_clause(bare_ell)
