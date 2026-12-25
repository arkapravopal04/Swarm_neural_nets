"""What the first GPU run of fix_check_kaggle.ipynb (2026-12-23) showed: a request
part was handed out cut at its first comma, another was handed to nobody, and the
root's own repair was dropped as a repeat of the cut one."""
import pytest

from test_h5_h13_root_causes import _Same, _add, _orch, _spawn  # noqa: E402  (tree under test on sys.path)

from text_utils import asks_differ, request_asks  # noqa: E402

CAMP = ("A clinic plans a 3-day camp with a budget of 90,000 and 6 nurses. "
        "First, find the doses needed for 40, 50 and 60 residents plus a 10% buffer. "
        "Second, using the resident count, find how many hours per day the 6 nurses work, and check it fits a shift. "
        "Third, calculate the total cost of the van, all doses at 20 each, and staff pay of 900 per day, "
        "and find the remaining budget.")
COST = ("Calculate the total cost of the van, all doses at 20 each, and staff pay of 900 per day, "
        "and find the remaining budget.")


def test_each_part_keeps_all_its_words():
    from text_utils import request_ask_groups
    full = [f for g in request_ask_groups(CAMP) for _, f in g]
    assert full == [
        "find the doses needed for 40, 50 and 60 residents plus a 10% buffer",
        "using the resident count, find how many hours per day the 6 nurses work, and check it fits a shift",
        "calculate the total cost of the van, all doses at 20 each, and staff pay of 900 per day",
        "find the remaining budget"]
    assert request_asks(CAMP)[2] == "calculate the total cost of the van"     # matching still uses the short clause


def test_background_and_instructions_about_the_answer_stay_out():
    from text_utils import request_ask_groups
    text = "A garden has 12 plots, decide how to share them, set a fee of 5, 6 or 7, and explain your reasoning."
    assert [f for g in request_ask_groups(text) for _, f in g] == [
        "decide how to share them", "set a fee of 5, 6 or 7"]


def test_trailing_compound_conjunctions_are_stripped_from_full_asks():
    from text_utils import request_ask_groups
    text = "Calculate the total cost, and then find the remaining budget."
    assert [f for g in request_ask_groups(text) for _, f in g] == [
        "Calculate the total cost", "find the remaining budget"]


def _started(monkeypatch, subtasks, request=CAMP, embed=None):
    return [s["description"] for s in _spawn(_orch(embed, request), monkeypatch, subtasks)]


def test_a_part_the_plan_left_out_is_handed_out_whole(monkeypatch):
    got = _started(monkeypatch, [{"task": "Find the doses needed for all residents plus the buffer"}])
    assert COST in got                                        # both asks of one sentence, one subtask
    assert any(d.startswith("Using the resident count, find how many hours") for d in got)


@pytest.mark.parametrize("embed", [None, _Same()])
def test_quoting_the_background_does_not_cover_a_question(monkeypatch, embed):
    quoted = CAMP[:CAMP.index(" Second,")]                    # names the nurses and the budget, asks for neither
    got = _started(monkeypatch, [{"task": quoted}], embed=embed)
    if embed is None:
        assert COST in got and any("hours per day" in d for d in got)
    assert quoted in got


def test_a_one_sentence_request_still_gets_one_subtask_per_part(monkeypatch):
    got = _started(monkeypatch, [{"task": "Weigh the pump"}],
                   request="Pick a trail for the hikers, set a monthly fee, and assign the drivers.")
    assert {"Pick a trail for the hikers.", "Set a monthly fee.", "Assign the drivers."} <= set(got)


def test_a_fuller_version_of_finished_work_is_new_work(monkeypatch):
    short = "Calculate the total cost of the van."
    orch = _orch(_Same(), "Calculate it.")
    monkeypatch.setattr(orch, "_request_part_for", lambda *a: "one part")
    _add(orch, "done", short, status=2).result = "84"
    assert [s["description"] for s in _spawn(orch, monkeypatch, [{"task": COST}])] == [COST]
    # and the other way round it is a repeat
    orch = _orch(_Same(), "Calculate it.")
    monkeypatch.setattr(orch, "_request_part_for", lambda *a: "one part")
    _add(orch, "done", COST, status=2).result = "84"
    assert _spawn(orch, monkeypatch, [{"task": short}]) == []


def test_an_extra_question_without_figures_counts_too():
    short = "Calculate the total cost of the van"
    assert asks_differ(short + ", and find the remaining budget", short, strict=False)
    assert asks_differ(short, short + ", and find the remaining budget", strict=False) is None


def test_a_mixed_refusal_is_not_called_completed_and_the_second_one_ends_planning(monkeypatch):
    orch = _orch()
    _add(orch, "old", "Pick the crane", status=3)
    orch.abandoned_tasks.add("old")
    _add(orch, "done", "Weigh the pump", status=2).result = "12"
    batch = [{"task": "Weigh the pump"}, {"task": "Pick the crane"}]
    live = orch.live_agents["g"]
    assert _spawn(orch, monkeypatch, batch) == []
    assert "given up on" in live.fail_reason and "Every subtask" not in live.fail_reason
    assert not live.spawn_closed                              # one more chance to plan something new
    live.awaiting = "children"
    assert _spawn(orch, monkeypatch, batch) == []
    assert live.spawn_closed and live.awaiting is None
