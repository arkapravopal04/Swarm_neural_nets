"""D-17, D-18, D-19: every task waits for, and is shown, the results it needs.

D-17  a part the code adds to a plan waits for the earlier part it builds on.
D-18  a later batch can name a subtask of an earlier one.
D-19  the subtasks of a task are shown the results that task was given.

Real orchestrator, prompts and judge parser; the model is scripted."""
import pytest

from test_h1246_root_causes import EXACT, _World  # sets sys.path from HIVE_ROOT first

from colony_state import AgentNode, ColonyState
from event_queue import Messenger
from orchestrator import Orchestrator
from task_graph import TaskGraph, TaskNode

BAKERY = ("A bakery sells bread in 3 towns and has 9,000 rupees. First, find the loaves needed if the towns "
          "take 40, 60 and 100, and choose the cheaper oven between a gas one (800 rupees) and an electric one "
          "(950 rupees). Second, find how many bakers are on each shift if 6 bakers cover 2 shifts. Third, "
          "calculate the total cost combining the cheaper oven, all loaves at 12 rupees each and rent of 500 "
          "rupees, and find the remaining money. Fourth, decide what to do if the power fails on market day.")
FIRST = ("Find the loaves needed if the towns take 40, 60 and 100, and choose the cheaper oven between a gas one "
         "(800 rupees) and an electric one (950 rupees)")


def _seen(world, start):
    return [p for _, task, p in world.prompts if task.startswith(start)]


def test_an_added_part_waits_for_the_part_it_builds_on(monkeypatch):
    w = _World(monkeypatch, BAKERY, [("q", FIRST, [], "4711")], refused=[])
    cost, first = w.task("Calculate the total cost"), w.task("Find the loaves")
    assert cost.dependencies == [first.task_id]
    assert _seen(w, "Calculate") and all(EXACT in p and "4711" in p for p in _seen(w, "Calculate"))
    # The parts that need nothing still wait for nothing.
    for start in ("Find how many bakers", "Decide what to do"):
        assert w.task(start).dependencies == []
    assert all(t.status == 2 for t in w.orch.task_graph.tasks.values())


def test_added_parts_wait_for_each_other(monkeypatch):
    """The planner covered only the last part: both ends of the link are added."""
    w = _World(monkeypatch, BAKERY, [("p", "Decide what to do if the power fails on market day", [], "9")], refused=[])
    first, cost = w.task("Find the loaves"), w.task("Calculate the total cost")
    assert cost.dependencies == [first.task_id]
    assert all(t.status == 2 for t in w.orch.task_graph.tasks.values())


def test_the_planners_own_order_survives_when_a_needed_item_moves_up(monkeypatch):
    """An item with no "dependencies" field waits for the one written before it."""
    w = _World(monkeypatch, BAKERY, [
        ("p", "Decide what to do if the power fails on market day", [], "9"),
        ("q", FIRST, ["p"], "4711")], refused=[])
    first, power = w.task("Find the loaves"), w.task("Decide what to do")
    assert first.dependencies == [power.task_id]
    assert w.task("Calculate the total cost").dependencies == [first.task_id]
    assert all(t.status == 2 for t in w.orch.task_graph.tasks.values())


PLANT = "Size the pump line and give the pipe wall that goes with it."
PUMP = ("a", "Work out the pump flow for the main line", [], "4711")


def test_a_later_batch_can_name_an_earlier_subtask(monkeypatch):
    w = _World(monkeypatch, PLANT, [PUMP], refused=[],
               replans=[[("b", "Choose the steel grade that suits this flow", ["a"], "35")]])
    assert w.task("Choose the steel").dependencies == [w.task("Work out the pump").task_id]
    assert _seen(w, "Choose the steel") and all("4711" in p for p in _seen(w, "Choose the steel"))


def _orch(*rows):
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger())
    orch.root_task_id = "root"
    for tid, parent, deps, status, label, result in rows:
        orch.task_graph.add_task(TaskNode(task_id=tid, description=f"job {tid}", parent_task_id=parent,
                                          dependencies=deps, status=status, label=label, result=result))
    orch.colony.register_agent(AgentNode(agent_id="boss", role="decomposer", status="running", parent_id=None,
                                         task="job", task_id="root"))
    return orch


@pytest.mark.parametrize("batch_has_it, expected", [(True, "new"), (False, "redo")])
def test_which_task_a_reused_label_means(batch_has_it, expected):
    """This batch first, then the newest earlier one that did not fail."""
    orch = _orch(("root", None, [], 1, None, None), ("old", "root", [], 2, "a", "1"),
                 ("redo", "root", [], 2, "a", "2"), ("bad", "root", [], 3, "a", None))
    prepared = [({"dependencies": ["a"]}, "job", "t")]
    labels = {"a": "new"} if batch_has_it else {}
    entry, = orch._resolve_batch_dependencies(prepared, labels, {"t", "new"}, "boss")
    assert entry["dependencies"] == [expected]


def test_an_added_part_can_wait_for_a_task_already_in_the_graph():
    orch = _orch(("root", None, [], 1, None, None), ("old", "root", [], 2, "q", "4711"))
    orch.task_graph.tasks["old"].description = FIRST
    orch.spec = {"raw_text": BAKERY}
    labels = {}
    prepared = orch._fill_uncovered_asks("boss", [({"dependencies": []}, "Decide what to do if the power fails on market day", "p")], labels)
    entries = orch._resolve_batch_dependencies(prepared, labels, {t for _, _, t in prepared}, "boss")
    cost = next(e for e in entries if e["description"].startswith("Calculate"))
    assert cost["dependencies"] == ["old"]


def test_an_unknown_label_is_still_dropped():
    orch = _orch(("root", None, [], 1, None, None), ("old", "root", [], 2, "a", "1"))
    entry, = orch._resolve_batch_dependencies([({"dependencies": ["zebra"]}, "job", "t")], {}, {"t"}, "boss")
    assert entry["dependencies"] == []


def _nested(status):
    orch = _orch(("root", None, [], 1, None, None), ("a", "root", [], status, "a", "The flow is 4711."),
                 ("b", "root", ["a"], 1, "b", None))
    got = []
    orch.spawn_agent = lambda **k: got.append(k) or "agent"
    orch.colony.register_agent(AgentNode(agent_id="B", role="decomposer", status="running", parent_id="boss",
                                         task="job b", task_id="b"))
    orch._spawn_child_task("size the wall", "executor", "B", [])
    child = next(t for t in orch.task_graph.tasks.values() if t.parent_task_id == "b")
    return orch, child, got[-1]["ghost_context"] or ""


def test_a_subtask_is_shown_what_its_parent_was_given():
    orch, child, context = _nested(2)
    assert EXACT in context and "4711" in context
    # ... without waiting on it, and the figure counts as an earlier result, not an invention.
    assert child.dependencies == []
    assert "4711" in orch._grounding_for(child.task_id)


def test_a_rejected_value_does_not_reach_the_grandchild_either():
    orch, child, context = _nested(3)
    assert "4711" not in context and "FAILED and have no accepted result" in context
    assert "4711" not in orch._grounding_for(child.task_id)


@pytest.mark.parametrize("request_text, later, expected", [
    # what an earlier part works out, named again later
    ("Find the pump flow. Choose a pipe that suits the flow.", "Choose a pipe that suits the flow", [0]),
    ("Work out the number of vans needed. Compute the fuel for those vans.", "Compute the fuel for those vans", [0]),
    # named, but given by the request and not worked out
    ("A garden has 12 plots. Decide how to share the plots. Set a fee for the plots.", "Set a fee for the plots", []),
    # the same kind of thing asked again
    ("Find the mass of A. Find the mass of B.", "Find the mass of B", []),
    ("Find the doses needed. Set the budget for doses of tea.", "Set the budget for doses of tea", []),
    # the word alone, with nothing pointing back
    ("Find the hours needed. Rent a hall with 24 hours of power.", "Rent a hall with 24 hours of power", []),
    # 5-char stem collisions ("transport" vs "transfer") must not link
    ("First, choose the cheaper transport between a van and a truck. Second, decide the transfer rules for staff.",
     "decide the transfer rules for staff", []),
    # a noun introduced in background still links when an earlier ask qualifies it ("remaining budget")
    ("A clinic has a budget of 90,000 rupees. First, calculate the total cost of 100 doses at 20 each, "
     "and find the remaining budget. Second, decide how to spend the remaining budget on extra kits.",
     "decide how to spend the remaining budget on extra kits", [1]),
    # choice asks without a noun before "between" still link to "the cheaper option"
    ("A school has 45 students. First, choose between a bus (40,000) and a train (900 per person). "
     "Second, compute the total cost combining the cheaper option and meals of 15,000.",
     "compute the total cost combining the cheaper option and meals of 15,000", [0]),
    ("First, choose between option A and option B. Second, pick between option C and option D.",
     "pick between option C and option D", []),
])
def test_what_counts_as_building_on_an_earlier_part(request_text, later, expected):
    from text_utils import asks_built_on, request_asks
    earlier = [a for a in request_asks(request_text) if a != later]
    assert asks_built_on(later, earlier, request_text) == expected


def test_numeric_earlier_labels_are_not_hijacked_by_new_batch_positions():
    """D-18: earlier batch explicit labels '0'/'1' beat new batch fallback positions."""
    orch = _orch(("root", None, [], 1, None, None),
                 ("old0", "root", [], 2, "0", "100"),
                 ("old1", "root", [], 2, "1", "200"))
    prepared = [
        ({"label": "2", "dependencies": ["1"]}, "step 2", "new2"),
        ({"label": "3", "dependencies": ["0"]}, "step 3", "new3"),
    ]
    labels = {"0": "new2", "1": "new3", "2": "new2", "3": "new3"}
    entries = orch._resolve_batch_dependencies(
        prepared, labels, {"new2", "new3"}, "boss", positional_keys={"0", "1"}
    )
    assert entries[0]["dependencies"] == ["old1"]
    assert entries[1]["dependencies"] == ["old0"]


def test_borrowed_task_label_does_not_hijack_own_earlier_label():
    """D-18: a borrowed task carries another decomposer's label, not ours."""
    orch = _orch(("root", None, [], 1, None, None),
                 ("own_a", "root", [], 2, "a", "1760"),
                 ("sub", "root", [], 2, "sub", "done"),
                 ("foreign_a", "sub", [], 2, "a", "Arial"))
    orch.borrowed_tasks["root"] = ["foreign_a"]
    entry, = orch._resolve_batch_dependencies(
        [({"label": "b", "dependencies": ["a"]}, "needs own a", "new_b")],
        {"0": "new_b", "b": "new_b"}, {"new_b"}, "boss"
    )
    assert entry["dependencies"] == ["own_a"]


def test_case_insensitive_current_batch_label_beats_earlier_batch():
    orch = _orch(("root", None, [], 1, None, None), ("old", "root", [], 2, "Step1", "1"))
    prepared = [
        ({"label": "Step1", "dependencies": []}, "new step 1", "new1"),
        ({"label": "Step2", "dependencies": ["step1"]}, "new step 2", "new2"),
    ]
    labels = {"0": "new1", "1": "new2", "Step1": "new1", "Step2": "new2"}
    entries = orch._resolve_batch_dependencies(prepared, labels, {"new1", "new2"}, "boss")
    assert entries[1]["dependencies"] == ["new1"]


def test_exact_graph_task_id_is_not_hijacked_by_fuzzy_label_match():
    orch = _orch(("root", None, [], 1, None, None), ("task_abcdefab", "root", [], 2, "x", "99"))
    entry, = orch._resolve_batch_dependencies(
        [({"label": "y", "dependencies": ["task_abcdefab"]}, "needs existing", "task_11111111")],
        {"task_abcdefac": "task_22222222", "y": "task_11111111"},
        {"task_11111111", "task_22222222"}, "boss"
    )
    assert entry["dependencies"] == ["task_abcdefab"]


def test_filler_items_do_not_push_added_parts_behind_admission_tail():
    """D-17: only prerequisites of added parts move ahead of them; unrelated
    filler stays at the tail where admission cuts first, and an unmoved item
    with omitted dependencies keeps its link to the moved prerequisite."""
    orch = _orch(("root", None, [], 1, None, None))
    orch.spec = {"raw_text": BAKERY}
    prepared = [
        ({"label": "f1", "role": "executor", "dependencies": []}, "Check permits for town 1", "f1"),
        ({"label": "f2", "role": "executor", "dependencies": []}, "Check permits for town 2", "f2"),
        ({"label": "q", "role": "executor", "dependencies": []}, FIRST, "t_q"),
        ({"label": "after", "role": "executor"}, "Log the oven receipt", "t_after"),
    ]
    labels = {"f1": "f1", "f2": "f2", "q": "t_q", "after": "t_after"}
    out = orch._fill_uncovered_asks("boss", prepared, labels)
    # t_q precedes the 3 added request parts, and all 3 added parts precede filler f1/f2.
    assert out[0][2] == "t_q"
    assert all(sub.get("_request_part") for sub, _, _ in out[1:4])
    assert [tid for _, _, tid in out[4:]] == ["f1", "f2", "t_after"]
    entries = orch._resolve_batch_dependencies(out, labels, {t for _, _, t in out}, "boss")
    after_entry = next(e for e in entries if e["task_id"] == "t_after")
    assert after_entry["dependencies"] == ["t_q"]


def test_embedding_covered_paraphrased_part_still_links_to_added_dependent():
    import numpy as np

    class _Embed:
        def encode(self, texts, **k):
            one = isinstance(texts, str)
            vecs = []
            for t in ([texts] if one else texts):
                tl, v = t.lower(), np.zeros(8, dtype=np.float32)
                if "cost" in tl or "money" in tl:
                    v[2] = 1.0
                elif "loav" in tl or "bread-count" in tl:
                    v[0] = 1.0
                elif "oven" in tl or "appliance" in tl:
                    v[5] = 1.0
                elif "baker" in tl or "shift" in tl:
                    v[1] = 1.0
                elif "power" in tl:
                    v[3] = 1.0
                else:
                    v[4] = 1.0
                vecs.append(v)
            return vecs[0] if one else np.stack(vecs)

    orch = _orch(("root", None, [], 1, None, None))
    orch.spec = {"raw_text": BAKERY}
    orch.embed_model = _Embed()
    labels = {"q": "t_q_para"}
    out = orch._fill_uncovered_asks(
        "boss",
        [({"label": "q", "role": "executor", "dependencies": []},
          "Determine total bread-count for the three settlements, and pick the lower-priced appliance",
          "t_q_para")],
        labels,
    )
    entries = orch._resolve_batch_dependencies(out, labels, {t for _, _, t in out}, "boss")
    cost = next(e for e in entries if e["description"].startswith("Calculate"))
    assert cost["dependencies"] == ["t_q_para"]


def test_overflow_and_borrowed_root_parts_link_to_added_dependent():
    # Case 1: Part 1 queued in pending_overflow
    orch = _orch(("root", None, [], 1, None, None))
    orch.spec = {"raw_text": BAKERY}
    orch.pending_overflow["boss"] = [{
        "task_id": "t_ovf_q", "description": FIRST, "role": "executor",
        "parent_id": "boss", "dependencies": [], "label": "q",
    }]
    labels = {"p": "t_p"}
    out = orch._fill_uncovered_asks(
        "boss",
        [({"label": "p", "role": "executor", "dependencies": []},
          "Decide what to do if the power fails on market day", "t_p")],
        labels,
    )
    entries = orch._resolve_batch_dependencies(out, labels, {t for _, _, t in out}, "boss")
    cost = next(e for e in entries if e["description"].startswith("Calculate"))
    assert cost["dependencies"] == ["t_ovf_q"]

    # Case 2: Part 1 borrowed by root
    orch2 = _orch(("root", None, [], 1, None, None),
                  ("sub", "root", [], 2, "sub", "ok"),
                  ("t_bor", "sub", [], 2, "q", "200"))
    orch2.task_graph.tasks["t_bor"].description = FIRST
    orch2.spec = {"raw_text": BAKERY}
    orch2.borrowed_tasks["root"] = ["t_bor"]
    labels2 = {"p": "t_p"}
    out2 = orch2._fill_uncovered_asks(
        "boss",
        [({"label": "p", "role": "executor", "dependencies": []},
          "Decide what to do if the power fails on market day", "t_p")],
        labels2,
    )
    assert not any(d.startswith("Find the loaves") for _, d, _ in out2)
    entries2 = orch2._resolve_batch_dependencies(out2, labels2, {t for _, _, t in out2}, "boss")
    cost2 = next(e for e in entries2 if e["description"].startswith("Calculate"))
    assert cost2["dependencies"] == ["t_bor"]


def test_subtask_inherits_parent_latent_dependencies_and_withholds_failed():
    class _Pool:
        def __init__(self, ids):
            self.ids = set(ids)

        def has(self, tid):
            return tid in self.ids

    orch = _orch(("root", None, [], 1, None, None),
                 ("t_a", "root", [], 2, "a", "4711"),
                 ("t_bad", "root", [], 3, "bad", "9999"),
                 ("t_b", "root", ["t_a", "t_bad"], 1, "b", None))
    orch.model = object()
    orch.tokeniser = object()
    orch.memory_pool = _Pool({"t_a", "t_bad", "t_d"})
    orch.colony.register_agent(AgentNode(agent_id="B", role="decomposer", status="running",
                                         parent_id="boss", task="job b", task_id="t_b"))
    orch._spawn_child_task("Sub D", "executor", "B", [], task_id="t_d")
    orch._spawn_child_task("Sub C", "executor", "B", ["t_d"], task_id="t_c")
    live_c = orch.live_agents[orch.task_graph.tasks["t_c"].agent_id]
    assert live_c.pending_latent_task_ids == ["t_d", "t_a"]
    orch.task_graph.complete_task("t_d")
    orch.task_graph.tasks["t_d"].result = "8888"
    orch._thread_results_to_unblocked_dependents(orch.task_graph.tasks["t_d"])
    assert live_c.pending_latent_task_ids == ["t_d", "t_a"]
