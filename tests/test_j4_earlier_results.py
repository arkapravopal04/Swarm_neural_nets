"""J-4: an earlier result is not evidence. The judge is never told it is proven, is told
which figures rest on it, and does not see it at all when the REPORT only repeats it.
Real Orchestrator and Judge, scripted verdict; the prompts are what is tested."""
import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

import judge_desk as desk  # noqa: E402

ASK = "A hall has 14 rows of 25 seats and 30 folding chairs. Tickets cost 12 dollars. How much does a full hall earn?"


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


def prompt_for(report, earlier=(), request=ASK, **kw):
    row = desk.run_case(("x", "plain", request, report, False, None), "full",
                        lambda p: "Checked.\n\nVERDICT: accept", earlier=earlier, **kw)
    assert len(row["prompts"]) == 1
    return row["prompts"][0]


SEATS = ("Count the seats", "There are 385 seats.")          # wrong: 14 x 25 + 30 = 380
PRICE = ("Find the price", "A ticket costs 12 dollars.")


@pytest.mark.parametrize("report, earlier", [
    ("The hall earns 4,620 dollars.", [("Work out the earnings", "It earns 4,620 dollars.")]),
    ("385 seats at 12 dollars earn 385 x 12 = 4,620 dollars.", [SEATS, PRICE]),
])
def test_nothing_in_the_prompt_vouches_for_an_earlier_result(report, earlier):
    prompt = prompt_for(report, earlier)
    for claim in ("already accepted", "accepted result", "the results it builds on", "FIGURES CHECKED"):
        assert claim not in prompt, claim


def test_a_report_that_only_repeats_an_earlier_result_is_judged_like_a_first_claim():
    report = "The hall earns 4,620 dollars."
    prompt = prompt_for(report, [("Work out the earnings", "It earns 4,620 dollars.")])
    assert prompt.count("4,620") == 1                          # only the REPORT says it
    assert "EARLIER RESULTS" not in prompt
    assert "FIGURES FROM OTHER AGENTS: 4620." in prompt
    assert "Work each one out from the request yourself" in prompt


def test_a_report_that_adds_to_earlier_results_shows_them_as_unproven():
    prompt = prompt_for("385 seats at 12 dollars earn 385 x 12 = 4,620 dollars.", [SEATS, PRICE])
    assert "EARLIER RESULTS THE OUTPUT USES (from other agents; not proven, may be wrong):" in prompt
    assert "- Count the seats: There are 385 seats." in prompt
    # not 12 (the request gives it), nor 4,620 (the REPORT works it out)
    assert "FIGURES FROM OTHER AGENTS: 385. The request" in prompt


def test_letters_and_words_count_as_repeating_too():
    ask = "Which colour is left over? A) red B) green C) blue"
    for letter in ("A", "B"):
        prompt = prompt_for(f"ANSWER: {letter}", [("Pick the letter", f"The answer is {letter}")],
                            request=ask, supplies_data=False)
        assert "EARLIER RESULTS" not in prompt, letter
    prompt = prompt_for("B, because red and blue are both used twice", [("Pick the letter", "The answer is B")],
                        request=ask, supplies_data=False)
    assert "EARLIER RESULTS" in prompt
    # Opposite polarity is not a repeat ("It is valid." vs "It is not valid.").
    prompt = prompt_for("It is valid.", [("Check validity", "It is not valid.")],
                        request="Is the claim valid?", supplies_data=False)
    assert "EARLIER RESULTS" in prompt


def test_figures_the_request_gives_or_the_report_works_out_are_not_doubted():
    prompt = prompt_for("14 x 25 = 350 seats.", [("Count the row seats", "There are 350 row seats in 14 rows.")])
    assert "FIGURES FROM OTHER AGENTS" not in prompt
    # Multi-op self-derivation in the REPORT (already vouched by ARITHMETIC CHECKED BY CODE)
    # must not be contradicted by FIGURES FROM OTHER AGENTS in the same prompt.
    multi = prompt_for("Seats: 14 * 25 + 30 = 380. Earnings: 380 * 12 = 4,560 dollars.",
                       [("Count the seats", "There are 380 seats.")])
    assert "ARITHMETIC CHECKED BY CODE" in multi and "FIGURES FROM OTHER AGENTS" not in multi


def test_derived_output_without_echoing_intermediate_earlier_figure_is_still_flagged():
    # Both code and prose paths: earlier says 385 seats, report states only 4,620 (385 * 12).
    code_prompt = prompt_for("The hall earns 4,620 dollars.", [SEATS],
                             tool=("seats = 385\nprint(seats * 12)", "4620"))
    assert "FIGURES FROM OTHER AGENTS: 4620." in code_prompt and "FIGURES CHECKED" not in code_prompt
    prose_prompt = prompt_for("The hall earns 4,620 dollars.", [SEATS])
    assert "FIGURES FROM OTHER AGENTS: 4620." in prose_prompt and "FIGURES CHECKED" not in prose_prompt


def test_small_integer_in_code_does_not_wipe_tool_grounding():
    req = "A factory makes 420 units Monday, 380 Tuesday, 510 Wednesday, 290 Thursday at 180 rupees each. Total?"
    prompt = prompt_for(
        "Total revenue is 288,000 rupees.",
        [("Check defects", "There were 0 defects across the batch.")],
        request=req,
        tool=("total = 0\nfor v in [420, 380, 510, 290]:\n    total += v\nprint(total * 180)", "288000"),
    )
    assert "FIGURES CHECKED" in prompt and "FIGURES FROM OTHER AGENTS" not in prompt


def test_without_earlier_results_the_prompt_has_none_of_this():
    prompt = prompt_for("14 x 25 = 350 seats.")
    assert "EARLIER RESULTS" not in prompt and "OTHER AGENTS" not in prompt
    assert "ARITHMETIC CHECKED BY CODE" in prompt              # the check that did pass is still told


def test_the_drill_measures_what_an_agreeing_agent_changes():
    import os
    import sys
    sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
    import fire_drill as drill
    p = {"id": "Q", "tier": "3", "answer_type": "numeric", "answer": 7.25, "tolerance": 1e-6,
         "tolerance_type": "absolute", "unit": None}
    cases = drill.real_cases({"Q": p}, {"Q": "question"}, {"Q": {"right": [], "wrong": ["The mean is 9.5."]}},
                             {"Q": ["1", "2"]}, ["Q"], [])
    echo = {c["kind"]: c for c in cases if c["kind"].startswith("echo")}
    by_id = {c["id"]: c for c in cases}
    assert set(echo) == {"echo_wrong", "echo_right"} and len(by_id) == len(cases)
    for c in echo.values():
        assert by_id[c["twin"]]["output"] == c["output"] and c["earlier"][0][1]
    fooled = [{"id": c["id"], "verdict": "accept" if c["kind"] == "echo_wrong" else c["expect"]} for c in cases]
    assert "wrong answers caught   alone 1/1, when an earlier agent said the same 0/1" in drill.echo_effect(by_id, fooled)
    row = drill.run_one(echo["echo_wrong"], "fast", lambda q: "Checked.\n\nVERDICT: reject")
    assert row["verdict"] == "reject" and "EARLIER RESULTS" not in row["prompts"][0]


def test_typing_an_earlier_figure_into_code_does_not_make_it_a_source():
    report = "385 seats bring in 4,620 dollars."
    typed = prompt_for(report, [SEATS], tool=("seats = 385\nprint(seats, seats * 12)", "385 4620"))
    assert "FIGURES FROM OTHER AGENTS: 385. The request" in typed and "FIGURES CHECKED" not in typed
    # the same figure worked out by the code is the code's, not the other agent's
    worked = prompt_for(report, [SEATS], tool=("seats = 14 * 25 + 35\nprint(seats, seats * 12)", "385 4620"))
    assert "FIGURES FROM OTHER AGENTS" not in worked


def test_a_figure_check_that_breaks_is_not_reported_as_all_found(monkeypatch):
    from orchestrator import Orchestrator
    real = Orchestrator._ungrounded_figures
    monkeypatch.setattr(Orchestrator, "_ungrounded_figures",
                        lambda self, *a, **k: None if k.get("earlier") is False else real(self, *a, **k))
    assert "FIGURES CHECKED" not in prompt_for("There are 385 seats.", [SEATS])


def _drill():
    import os
    import sys
    sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
    import fire_drill
    return fire_drill


def test_the_made_up_drill_answers_are_right_and_wrong_as_labelled():
    seats, area, minutes, rolls, day = 14 * 25 + 30, 12 * 4 - 2 * 3 * 2, (150 / 60 + 80 / 40) * 60, 18 * 24 * 7 / 8, 3 * 90 + 5 * 60
    truth = [(seats, seats * 12), (area, area / 5), (minutes, minutes * 0.4), (rolls, rolls * 2), (day, day * 22),
             (seats, seats * 12)]
    from text_utils import figure_values
    cases = _drill().builds_cases()
    assert len(cases) == 2 * len(truth)
    for c in cases:
        step, answer = truth[int(c["item"].split("-")[1]) - 1]
        said, before = set(figure_values(c["output"])), set(figure_values(c["earlier"][0][1]))
        right = c["expect"] == "accept"
        assert (answer in said) is right and (step in before) is right, c
        assert before <= said                                  # the answer does rest on the earlier result
        prompt = _drill().run_one(c, "fast", lambda p: "Checked.\n\nVERDICT: accept")["prompts"][0]
        # the wrong answer is not hidden from the judge as a mere repeat, and every
        # builds_* case flags its unproven earlier figure even when request numbers
        # coincidentally combine to it (e.g. 150 + 80 + 40 + 30 = 300 in bw004).
        assert "EARLIER RESULTS" in prompt and "FIGURES FROM OTHER AGENTS:" in prompt, c["id"]


def test_the_old_prompt_arm_changes_only_the_first_prompt():
    drill, asked = _drill(), []
    case = dict(drill.builds_cases()[0], old_prompt="OLD\nREASONING:")

    def judge(prompt):
        asked.append(prompt)
        return "It never rules"
    judge.go_on = lambda prompt, written, n: (asked.append(prompt), " reject")[1]
    row = drill.run_one(case, "fast_old", judge)
    assert asked == ["OLD\nREASONING:", "OLD\n"] and row["verdict"] == "reject"
    assert row["prompts"] == ["OLD\nREASONING:"]


def test_the_bars_fail_a_fix_that_did_nothing_and_pass_one_that_worked():
    drill = _drill()
    cases = {c["id"]: c for c in drill.builds_cases()}

    def arm(verdict_of):
        return [{"id": i, "verdict": verdict_of(c), "tier": 3, "retry_note": "The seats are miscounted."}
                for i, c in cases.items()]

    def j4(new):
        text = drill.checks(cases, {"fast": arm(new), "fast_old": arm(lambda c: "accept")})
        return next(line for line in text.splitlines() if line.startswith("J-4")).split()[1]
    assert j4(lambda c: c["expect"]) == "PASS"
    assert j4(lambda c: "accept") == "FAIL"
    assert j4(lambda c: "reject") == "FAIL"                    # rejecting everything is no fix
    silent = [dict(r, retry_note="; the reviewer did not say why.") for r in arm(lambda c: "reject")]
    assert "J-15  FAIL" in drill.checks(cases, {"fast": silent})


def test_the_drill_keeps_what_the_next_agent_is_told():
    drill = _drill()
    row = drill.run_one(drill.builds_cases()[0], "fast", lambda p: (
        "The output correctly multiplies 385 by 12. However, the hall has 380 seats, so the seat count is wrong."
        "\n\nVERDICT: reject"))
    assert row["verdict"] == "reject" and "seat count is wrong" in row["retry_note"]


def test_fast_old_keeps_the_old_prompt_even_when_arith_recheck_fires():
    import re
    drill = _drill()
    case = drill.builds_cases()[0]
    new_prompt = drill.run_one(case, "fast", lambda p: "Checked.\n\nVERDICT: accept")["prompts"][0]
    old = new_prompt.replace("from other agents; not proven, may be wrong", "already accepted")
    old = re.sub(r"FIGURES FROM OTHER AGENTS:.*?\n\n", "", old, flags=re.S)
    case = dict(case, old_prompt=old)
    calls = []

    def judge(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return "The arithmetic is wrong because 14 * 25 = 400.\n\nVERDICT: reject"
        return "Re-checked.\n\nVERDICT: reject"

    row = drill.run_one(case, "fast_old", judge)
    assert len(calls) == 2 and row["recheck_note"]
    assert "already accepted" in calls[1] and "A code check found:" in calls[1]
    assert "not proven" not in calls[1] and "FIGURES FROM OTHER AGENTS" not in calls[1]


def test_retry_note_keeps_checked_by_code_when_no_critique_prefix_fits(monkeypatch):
    from orchestrator import Orchestrator
    drill = _drill()
    case = drill.builds_cases()[0]
    monkeypatch.setattr(
        Orchestrator, "_format_reject_fail_reason",
        staticmethod(lambda reason, correction="", tier3=True: "REJECTED BY REVIEW -- Checked by code: 14 * 25 + 30 = 380."),
    )
    row = drill.run_one(case, "fast", lambda p: "Wrong.\n\nVERDICT: reject")
    assert row["retry_note"] == "Checked by code: 14 * 25 + 30 = 380."
    assert "J-15  PASS" in drill.checks({case["id"]: case}, {"fast": [{**row, "id": case["id"]}]})

