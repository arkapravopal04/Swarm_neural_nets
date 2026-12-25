"""What the second GPU run of fix_check_kaggle.ipynb (2026-12-23) showed: results
were cut before the planner, a sibling or the judge read them, and the rest was
made up. The figures are the run's own (the prompt is in the notebook)."""
from test_h5_h13_root_causes import _add, _orch, _spawn  # noqa: E402  (tree under test on sys.path)

from agent_node import Agent, _ActionPayloadStop  # noqa: E402
from text_utils import request_asks, trim_report  # noqa: E402

COSTS = ("Transport costs 28,000 x 3 = 84,000 rupees for the 3 vans, since 1800 doses is enough for 1760. "
         "Vaccines cost 1760 x 180 = 316,800 rupees. Nurses cost 10 x 5 x 1,500 = 75,000 rupees, and doctors "
         "cost 4 x 5 x 2,500 = 50,000 rupees. ")
TOTAL = "Total is 84,000 + 316,800 = 400,800, leaving 650,000 - 400,800 = 249,200 rupees."


def test_the_planner_sees_the_whole_result():
    orch = _orch()
    _add(orch, "cost", "Calculate the total cost", status=2).result = COSTS + TOTAL
    block = Agent._child_status_block(orch._direct_child_statuses(orch.root_task_id))
    assert COSTS + TOTAL in block


def test_a_sibling_sees_the_whole_result():
    orch = _orch()
    long = COSTS + COSTS.replace("rupees", "rupees in all") + TOTAL
    _add(orch, "cost", "Calculate the total cost", status=2).result = long
    assert TOTAL in orch._build_dependency_context(["cost"])


def test_a_report_full_of_digits_is_not_stopped_at_200_tokens():
    class Tok:
        def decode(self, ids, **_):
            return "ACTION: REPORT\nPAYLOAD: " + "7" * len(ids)
    stop = _ActionPayloadStop(Tok(), 0, Agent._extract_first_balanced_object, role="decomposer")
    assert not stop.should_stop_ids(list(range(300)))
    assert stop.should_stop_ids(list(range(390)))              # still ends before decide()'s own 400


def test_the_judge_reads_a_total_worked_out_last():
    assert trim_report(COSTS + TOTAL).endswith(TOTAL)
    chat = "Pick the vans. They cost 84,000 rupees. That is less. This is simple. I hope that helps."
    assert "hope" not in trim_report(chat)                     # closing chat is still trimmed

    # Middle figure sentences are NOT dropped when a short answer comes last
    with_mid = "Intro one. Intro two. Intro three. Cost is 100 + 200 = 999. The answer is C."
    got = trim_report(with_mid)
    assert "100 + 200 = 999" in got and got.endswith("The answer is C.")

    # Many numbered sentences cannot blow past trim_report unboundedly, yet the final total survives
    many = " ".join(f"Step {i} costs {i * 10} rupees." for i in range(1, 25)) + " Final total is 9,999 rupees."
    trimmed_many = trim_report(many, max_sentences=3, max_words=60)
    assert "9,999" in trimmed_many
    assert len(trimmed_many.split(".")) < 12


def test_the_retry_note_keeps_both_questions_of_the_part():
    request = ("Find the doses for the villages. Calculate the total cost of the van, all doses at 20 each, "
               "and find the remaining budget.")
    orch = _orch(request=request)
    both = "Calculate the total cost of the van, all doses at 20 each, and find the remaining budget."
    node = _add(orch, "t", both, status=0)
    node.parent_task_id = orch.root_task_id
    orch._request_part_for = lambda *a: request_asks(request)[1]
    assert orch._anchor_task_to_request(node, "retry")
    assert "remaining budget" in orch.request_part_notes["t"]


def test_spawn_closed_for_nothing_new_is_not_called_no_energy(monkeypatch):
    orch = _orch()
    _add(orch, "done", "Weigh the pump", status=2).result = "12"
    live = orch.live_agents["g"]
    for _ in range(2):
        live.awaiting = "children"
        _spawn(orch, monkeypatch, [{"task": "Weigh the pump"}])
    assert live.spawn_closed and live.spawn_closed_why == "nothing new"
