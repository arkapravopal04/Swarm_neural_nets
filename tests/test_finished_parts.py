"""What the third GPU run of fix_check_kaggle.ipynb (2026-12-23) showed: a finished
part was asked again without the request's opening sentence and redone wrongly, a
part nobody finished was answered by the final writer, and the root's last part was
cut before judging."""
from test_h5_h13_root_causes import _add, _orch, _spawn  # noqa: E402  (tree under test on sys.path)

from synthesizer import Synthesizer  # noqa: E402
from text_utils import without_asks  # noqa: E402

BACKGROUND = "A clinic plans a 3-day camp with a budget of 90,000 and 6 nurses. "
DOSES = "First, find the total doses needed for 40, 50 and 60 residents plus a 10% buffer."
HOURS = "Second, find how many hours per day the 6 nurses work, and check it fits a shift."
CAMP = BACKGROUND + DOSES + " " + HOURS


def test_a_finished_part_asked_without_its_background_is_linked(monkeypatch):
    orch = _orch(request=CAMP)
    _add(orch, "done", BACKGROUND + DOSES, status=2).result = "165 doses"
    started = [s["description"] for s in _spawn(orch, monkeypatch, [{"task": DOSES}])]
    assert DOSES not in started and len(started) == 1          # only the hours, which nobody had yet


def test_a_different_figure_or_question_is_still_new_work(monkeypatch):
    for task in (DOSES.replace("60", "70"), HOURS, DOSES.replace("doses", "syringes")):
        orch = _orch(request=CAMP)
        _add(orch, "done", BACKGROUND + DOSES, status=2).result = "165 doses"
        started = [s["description"] for s in _spawn(orch, monkeypatch, [{"task": task}])]
        assert task in started


def test_scoped_option_or_non_background_figure_in_done_is_not_merged(monkeypatch):
    req = "Option A has 5 vans and Option B has 3 vans. Find the total transport cost for the camp."
    orch = _orch(request=req)
    _add(orch, "done_a", "Option A has 5 vans. Find the total transport cost for the camp.", status=2).result = "50"
    started = [s["description"] for s in _spawn(orch, monkeypatch, [{"task": "Find the total transport cost for the camp."}])]
    assert "Find the total transport cost for the camp." in started

    # Same-batch siblings with different leading figures are not asymmetrically merged either
    orch2 = _orch(request=CAMP)
    batch = [
        {"task": "Use 5 extra vans. Find the total transport cost for the camp."},
        {"task": "Find the total transport cost for the camp."},
    ]
    started2 = [s["description"] for s in _spawn(orch2, monkeypatch, batch)]
    assert all(b["task"] in started2 for b in batch)


def _write(not_completed, problem=CAMP):
    seen = []
    synth = Synthesizer(llm_call_fn=lambda p: seen.append(p) or "You need 165 doses.")
    out = synth.format_output([{"description": DOSES, "result": "165 doses"}], problem,
                              not_completed=not_completed)
    return seen[0], out


def test_the_final_writer_is_not_asked_for_an_unfinished_part():
    prompt, out = _write([HOURS.replace("Second, find", "Find")])
    assert "hours per day" not in prompt and DOSES in prompt and BACKGROUND.strip() in prompt
    assert "Not completed: find how many hours per day" in out     # the reader is still told


def test_the_problem_stays_whole_when_nothing_or_everything_is_unfinished():
    assert CAMP in _write([])[0]
    assert CAMP in _write([DOSES, HOURS])[0]
    assert "Set a fee" not in _write(["Set a fee."], "Weigh the pump.\n- Pick a crane\n- Set a fee")[0]


def test_a_combined_report_keeps_every_part():
    orch = _orch()
    for i in range(3):
        _add(orch, f"t{i}", f"Part {i}", status=2).result = "One is so. Two is so. Three is so."
    sentences, words = orch._report_trim_budget("g", orch.root_task_id)
    assert sentences >= 9 and words >= 9 * 25


# Run 4 (2026-12-24): one sentence asked two things and only one was finished.
PAIR = "First, find the total doses needed for 40, 50 and 60 residents, and choose the cheaper van."
VAN = "Choose the cheaper van."


def test_half_a_sentence_can_be_unfinished():
    """The unfinished half reached the final writer three ways: the request, the
    finished parent's own title, and that parent's report repeating the question."""
    seen = []
    synth = Synthesizer(llm_call_fn=lambda p: seen.append(p) or "You need 165 doses.")
    rows = [{"description": BACKGROUND + PAIR, "result": f"You need 165 doses. {VAN}"}]
    out = synth.format_output(rows, BACKGROUND + PAIR + " " + HOURS, not_completed=[VAN])
    assert "cheaper van" not in seen[0]
    assert "find the total doses needed for 40, 50 and 60 residents." in seen[0] and HOURS in seen[0]
    assert "165 doses" in seen[0] and "Not completed: choose the cheaper van" in out
    assert rows[0]["result"].endswith(VAN)                      # the stored result is not touched


def test_without_asks_cuts_one_ask_and_keeps_the_rest_readable():
    three = "First, weigh it. Then find the dose, choose the van, and set the fee."
    for gone, left in ((["Choose the van."], "find the dose, and set the fee."),
                       (["Set the fee."], "find the dose, choose the van."),
                       (["Choose the van.", "Set the fee."], "find the dose."),
                       (["Find the dose."], "choose the van, and set the fee."),
                       (["Name the maker."], "find the dose, choose the van, and set the fee.")):
        assert without_asks(three, gone).lower().endswith(left), gone
        assert without_asks(three, gone).startswith("First, weigh it.")
    # an answer that only mentions the topic is not the question
    assert without_asks("Choose the blue van. It is cheaper.", ["Choose the van."], must_ask=False) \
        == "Choose the blue van. It is cheaper."


def test_without_asks_handles_list_edits_multi_ask_unanswered_and_condition_leads():
    # Partial cut inside a bulleted list item keeps the edited item, not the raw line
    bulleted = "Plan the camp:\n- Find the doses. Choose the van.\n- Set the fee."
    assert without_asks(bulleted, ["Choose the van."]) == "Plan the camp:\n- Find the doses.\n- Set the fee."
    bulleted_pair = "Plan the camp:\n- Find the doses, and choose the van.\n- Set the fee."
    assert without_asks(bulleted_pair, ["Choose the van."]) == "Plan the camp:\n- Find the doses.\n- Set the fee."

    # Multi-sentence unanswered task removes each individual ask across separate sentences
    multi = "First, find the doses. Second, choose the cheaper van. Third, pick the venue."
    assert without_asks(multi, ["Find the doses. Choose the cheaper van."]) == "Third, pick the venue."

    # Unanswered ask without leading condition clause still strips the conditioned ask,
    # without touching a differently conditioned sibling ask.
    cond = "First, find the doses. Second, using the resident count, find how many hours the nurses work."
    assert "nurses work" not in without_asks(cond, ["Find how many hours the nurses work."])
    both_cond = "If sunny, find the cost. If rainy, find the cost."
    assert without_asks(both_cond, ["If sunny, find the cost."]) == "If rainy, find the cost."

    # Synthesizer prompt keeps the defense-in-depth instruction against fabricating missing parts
    prompt, _ = _write([HOURS])
    assert "do not work it out yourself" in prompt
