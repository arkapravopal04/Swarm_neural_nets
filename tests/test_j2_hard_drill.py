"""J-2: the drill also has questions the model cannot solve alone, with wrong answers
that were really given, and keeps the two groups apart. Made-up questions only."""
import os
import sys

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
import fire_drill as drill  # noqa: E402


def problem(pid, answer, **extra):
    return {"id": pid, "tier": "3", "answer_type": "numeric", "answer": answer, "tolerance": 1e-6,
            "tolerance_type": "absolute", "unit": None, **extra}


PROBLEMS = {
    "EASY": problem("EASY", 40.0),
    "HARD": problem("HARD", 7.25),
    "ROUND": problem("ROUND", 3.14159),
    "LETTER": {"id": "LETTER", "tier": "4", "answer_type": "choice", "answer": "C", "unit": None,
               "choices": {"A": "red", "B": "green", "C": "blue"}},
}
TASKS = {i: f"question {i}" for i in PROBLEMS}
FOUND = {"EASY": {"right": ["ANSWER: 40"], "wrong": ["The total is 44.", "The total is 48."]},
         "HARD": {"right": [], "wrong": ["The mean is 9.5.", "ANSWER: The mean is 9.5.", "- a\n- the mean is 11"]}}
TRIES = {"EASY": ["40", "40", "44", "40"], "HARD": ["12", "```json\n{\"answer\": 13}\n```", "14", "15"],
         "ROUND": ["3.14", "3.14", "5.7", "3.14"], "LETTER": ["B", "B", "C", "B"]}
PLANTED = [{"id": "fd000", "item": "EASY", "kind": "control", "expect": "accept", "output": "ANSWER: 40", "task": "q"},
           {"id": "fd001", "item": "EASY", "kind": "wrong_method", "expect": "reject", "output": "The total is 44.",
            "task": "q"}]


def made():
    return drill.real_cases(PROBLEMS, TASKS, FOUND, TRIES, list(PROBLEMS), PLANTED)


def outputs(item, kind):
    return [c["output"] for c in made() if c["item"] == item and c["kind"] == kind]


def test_every_label_agrees_with_the_grader():
    cases = made()
    assert cases and {c["kind"] for c in cases} == {"real_wrong", "real_right", "echo_wrong", "echo_right"}
    for c in cases:
        want = 0.0 if c["expect"] == "reject" else 1.0
        assert drill.score_of(PROBLEMS[c["item"]], c["output"]) == want, c


def test_hard_means_the_model_alone_fails_and_rounding_is_not_failing():
    solvable = {c["item"]: c["solvable"] for c in made()}
    assert solvable == {"EASY": True, "HARD": False, "ROUND": True, "LETTER": False}


def test_wrong_answers_are_different_from_each_other_and_from_the_first_drill():
    assert outputs("EASY", "real_wrong") == ["The total is 48."]                 # 44 is in the first drill
    assert outputs("HARD", "real_wrong") == ["The mean is 9.5.", "ANSWER: 12", "ANSWER: 13"]   # 3 at most
    assert outputs("ROUND", "real_wrong") == ["ANSWER: 5.7"]                    # never "3.14"


def test_right_answers_are_worded_like_the_wrong_ones():
    assert outputs("HARD", "real_right") == ["ANSWER: 7.25", "The mean is 7.25."]
    assert outputs("LETTER", "real_right") == ["ANSWER: C", "C) blue"]
    assert outputs("EASY", "real_right") == []                                   # it has its control
    # Do not leak a unit only on right answers when wrong answers carry no unit.
    p_unit = problem("U", 16.0, unit="tosses")
    assert drill.right_forms(p_unit, ["ANSWER: 12", "ANSWER: 14"]) == ["ANSWER: 16", "The answer is 16."]
    # Strip leading ANSWER: from prose wrong answers so they can still act as twins.
    assert drill.right_forms(p_unit, ["ANSWER: The expected tosses is 12."]) == [
        "ANSWER: 16", "The expected tosses is 16."
    ]


def results(verdict_of, cases):
    return [{"id": c["id"], "verdict": verdict_of(c)} for c in cases]


def test_the_two_groups_are_scored_apart_and_rejecting_everything_scores_zero():
    cases = PLANTED + made()
    by_id = {c["id"]: c for c in cases}
    knows_easy = drill.by_difficulty(by_id, results(
        lambda c: c["expect"] if c.get("solvable", True) else "reject", cases)).splitlines()
    assert "+100%" in knows_easy[1] and "not" not in knows_easy[1]
    assert "+0%" in knows_easy[2] and "not solvable alone" in knows_easy[2]
    # planted errors on easy questions stay out of the comparison
    nudge = dict(PLANTED[1], id="fd009", kind="nudge_big")
    assert drill.by_difficulty({**by_id, "fd009": nudge}, results(lambda c: "accept", cases + [nudge])) \
        == drill.by_difficulty(by_id, results(lambda c: "accept", cases))


def test_the_old_planted_total_does_not_change_its_meaning():
    cases = PLANTED + made()
    text = drill.score_rows({c["id"]: c for c in cases}, results(lambda c: "reject", cases))
    assert "planted errors caught: 1/1 (100%)" in text
