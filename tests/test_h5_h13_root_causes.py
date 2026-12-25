"""H-5 and H-7 to H-13: the root causes, not only the lines that showed them.

H-5   a task gets two agents, and the energy ceiling does not cut the second.
H-7   a question that was given up on is not started again under a new task.
H-8   work below a task that was given up on stops with it.
H-9   a dependency reaches the subtask it names, or none.
H-10  a similarity score never links two different questions.
H-11  a batch does not run the same subtask twice.
H-12  no subtask waits for something that waits for it.
H-13  every model call's tokens and seconds are recorded."""
import ast
import types

import numpy as np
import pytest

from test_h1246_root_causes import ROOT, _World  # noqa: E402  (also puts the tree under test on sys.path)

import bench_runner  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402


class _Same:
    """Every text embeds to the same vector: the worst case for a cosine."""
    def encode(self, texts, **k):
        one = np.array([1.0, 0.0], "f4")
        return one if isinstance(texts, str) else np.stack([one for _ in texts])


class _Live:
    def __init__(self, agent_id, task_id, role="decomposer"):
        self.agent_id, self.task_id, self.role, self.parent_id = agent_id, task_id, role, None
        self.awaiting, self.fail_reason, self.thought_process = "children", None, ""
        self.non_terminal_cycles, self.cycles_capped, self.spawn_closed = 0, False, False


def _orch(embed=None, request="g"):
    orch = Orchestrator(ColonyState(initial_budget=100000, goal_embedding=None), TaskGraph(), Messenger(),
                        embed_model=embed)
    orch.spec, orch.root_task_id = {"goal": request, "raw_text": request, "requirement": []}, "root"
    _add(orch, "root", request, parent=None, agent="g", role="decomposer")
    return orch


def _add(orch, tid, text, parent="root", agent=None, role="executor", status=1, deps=()):
    node = TaskNode(task_id=tid, description=text, parent_task_id=parent, agent_id=agent, dependencies=list(deps))
    if orch.embed_model is not None:
        node.description_embedding = orch._embed_description(text)
    orch.task_graph.add_task(node)
    node.status = status
    if agent:
        boss = orch.task_graph.tasks[parent].agent_id if parent else None
        orch.colony.register_agent(AgentNode(agent_id=agent, role=role, status="running", parent_id=boss,
                                             task=text, task_id=tid))
        if boss and agent not in orch.colony.get_agent(boss).children:
            orch.colony.get_agent(boss).children.append(agent)
        orch.live_agents[agent] = _Live(agent, tid, role)
    return node


def _spawn(orch, monkeypatch, subtasks, agent="g"):
    """What a SPAWN would really start, with the gates that need a model off."""
    started = []
    monkeypatch.setattr(orch, "_screen_derived_subtask_batch", lambda *a: (True, []))
    monkeypatch.setattr(orch, "_screen_goal_drift_batch", lambda prepared: [])
    monkeypatch.setattr(orch, "_admit_spawn_batch", lambda task_id, roles: len(roles))
    monkeypatch.setattr(orch, "_spawn_child_task", lambda **kw: started.append(kw))
    subtasks = [{"role": "executor", "dependencies": [], **s} for s in subtasks]
    orch.handle_spawn(Event(type="spawn_request", from_agent=agent,
                            payload={"parent_id": agent, "subtasks": subtasks}))
    return started + orch.pending_overflow.get(agent, [])


def _agents_on(world, start):
    """Agents that worked on tasks starting with `start` (one decide each)."""
    return sum(task.startswith(start) and "Your Agent ID" in p for _, task, p in world.prompts)


# ------------------------------------------------------------------ H-5

VALVES = "Count the valves along the main line of the plant."


def test_a_refused_task_gets_two_agents(monkeypatch):
    w = _World(monkeypatch, VALVES, [("a", "Count the valves on the drawing", [], "4711"),
                                     ("b", "Name the pump maker", [], "35")], refused=["4711"])
    assert _agents_on(w, "Count the valves on") == 2
    assert w.task("Count the valves on").status == 3


def test_the_second_agent_is_still_heard(monkeypatch):
    seen = []

    def first_only(prompt):
        if "answer is 4711" in prompt:
            seen.append(1)
        return "answer is 4711" in prompt and len(seen) == 1
    w = _World(monkeypatch, VALVES, [("a", "Count the valves on the drawing", [], "4711"),
                                     ("b", "Name the pump maker", [], "35")], refused=first_only)
    assert w.task("Count the valves on").status == 2 and _agents_on(w, "Count the valves on") == 2


def test_the_ceiling_is_clear_of_second_attempts_that_worked():
    """Accepted second attempts in the four g6 runs had cost up to 95 (median
    56). A ceiling tied to the attempt cap would sit at 54."""
    orch = _orch()
    _add(orch, "t", "job", agent="a")
    orch.respawn_counts["t"] = orch.MAX_TASK_ATTEMPTS
    orch.colony.debit_energy("a", 95, category="think_tick")
    assert not orch._enforce_task_energy_ceiling("a", "t")
    assert orch.MAX_TASK_ATTEMPTS == 1


# ------------------------------------------------------------------ H-7

REACTOR = "Find the purge split that gives the best steady profit per minute."
ASK = "Find the purge split for the best profit"


@pytest.mark.parametrize("again", [
    ASK, ASK + ". Redo the subtask.", "Retry: " + ASK.lower() + " again.", "Redo this task carefully. " + ASK])
def test_a_question_given_up_on_is_not_started_again(monkeypatch, again):
    w = _World(monkeypatch, REACTOR, [("a", ASK, [], "4711")], refused=["4711"],
               replans=[[("a", again, [], "4711")]] * 6)
    first_words = ("find the purge split", "retry:", "redo this task")
    ran = sum("Your Agent ID" in p and tid != w.orch.root_task_id and task.lower().startswith(first_words)
              for tid, task, p in w.prompts)
    assert ran == 2                                                     # one task, two agents, whole run
    assert w.orch.colony.verdict_counts["spawn_refused_given_up"] == 1
    assert w.orch.task_graph.tasks[w.orch.root_task_id].status == 3     # stopped, not asked to plan again
    assert w.orch.respawn_counts.get(w.orch.root_task_id, 0) == 0


def test_new_wordings_of_one_question_run_out_too(monkeypatch):
    words = ["Tabulate revenue across vents", "Sketch how recycle flow behaves", "Bracket the turning point",
             "Differentiate the balance", "Simulate several vents", "Guess and refine by hand"]
    w = _World(monkeypatch, REACTOR, [("a", words[0], [], "4711")], refused=["4711"],
               replans=[[("a", x, [], "4711")] for x in words[1:]])
    assert [_agents_on(w, x) for x in words] == [2, 2, 0, 0, 0, 0]      # MAX_FAILED_PLANS, then none


def test_only_what_was_tried_is_refused(monkeypatch):
    orch = _orch()
    _add(orch, "old", ASK, status=3)
    orch.abandoned_tasks.add("old")
    started = _spawn(orch, monkeypatch, [
        {"task": ASK + " again", "label": "p"},
        {"task": "Price the vent line", "label": "v", "dependencies": ["p"]}])
    assert [(s["description"], s["dependencies"]) for s in started] == [("Price the vent line", ["old"])]
    note = orch.live_agents["g"].thought_process
    assert "ALREADY TRIED" in note and ASK in note
    # The dependent is told that step failed.
    assert "FAILED and have no accepted result" in orch._build_dependency_context(["old"])


def test_a_used_up_part_does_not_block_another_part(monkeypatch):
    orch = _orch()
    parts = {"purge": "part one", "safety": "part two"}
    monkeypatch.setattr(orch, "_request_part_for",
                        lambda text, vec=None: next((v for k, v in parts.items() if k in text), None))
    for i, text in enumerate(("Tabulate the purge", "Bracket the purge")):
        _add(orch, f"o{i}", text, status=3)
        orch.abandoned_tasks.add(f"o{i}")
        orch.spawn_plan_of[f"o{i}"] = i
    started = _spawn(orch, monkeypatch, [{"task": "Simulate the purge"}, {"task": "List safety checks"}])
    assert [s["description"] for s in started] == ["List safety checks"]


def test_one_failed_split_of_a_part_leaves_room_for_another(monkeypatch):
    """Siblings of one batch are one plan, however many of them failed (H-6)."""
    orch = _orch()
    for i, text in enumerate(("Tabulate the purge", "Bracket the purge", "Sketch the purge")):
        _add(orch, f"o{i}", text, status=3)
        orch.abandoned_tasks.add(f"o{i}")
        orch.spawn_plan_of[f"o{i}"] = 1
    assert len(_spawn(orch, monkeypatch, [{"task": "Simulate the vents"}])) == 1


def test_with_finished_work_the_planner_reports_it(monkeypatch):
    orch = _orch()
    _add(orch, "old", ASK, status=3)
    orch.abandoned_tasks.add("old")
    _add(orch, "done", "Price the vent line", status=2).result = "12"
    assert _spawn(orch, monkeypatch, [{"task": ASK}]) == []
    live = orch.live_agents["g"]
    assert live.awaiting is None and live.spawn_closed and "REPORT" in live.fail_reason


# ------------------------------------------------------------------ H-8

def _family(orch):
    """root(g) -> mid(p) -> c1..c3, and c3 -> leaf."""
    _add(orch, "mid", "plan the middle", agent="p", role="decomposer")
    for i in (1, 2):
        _add(orch, f"c{i}", f"child {i}", parent="mid", agent=f"k{i}")
    _add(orch, "c3", "child 3", parent="mid", agent="k3", role="decomposer")
    _add(orch, "leaf", "leaf", parent="c3", agent="k4")
    done = orch.task_graph.tasks["c1"]
    done.status, done.result = 2, "ok"
    orch.colony.unregister_agent("k1")
    orch.live_agents.pop("k1")


@pytest.mark.parametrize("route", ["ceiling", "attempt cap"])
def test_children_stop_with_their_parent(route):
    orch = _orch()
    _family(orch)
    orch.pending_overflow["k3"] = [{"task_id": "queued", "description": "q", "role": "executor"}]
    if route == "ceiling":
        orch.colony.debit_energy("p", orch.task_energy_ceiling("mid") + 1, category="think_tick")
        assert orch._enforce_task_energy_ceiling("p", "mid")
    else:
        orch.respawn_counts["mid"] = orch.MAX_TASK_ATTEMPTS
        orch._kill_and_respawn("p", "mid", "decomposer", "g")
    assert {t: orch.task_graph.tasks[t].status for t in ("mid", "c1", "c2", "c3", "leaf")} == {
        "mid": 3, "c1": 2, "c2": 3, "c3": 3, "leaf": 3}                 # finished work is kept
    assert set(orch.live_agents) == {"g"} and set(orch.colony.agents) == {"g"}
    assert orch.colony.get_agent("g").children == [] and orch._open_child_task_ids("g") == []
    assert orch.pending_overflow == {}


def test_work_someone_else_needs_keeps_running():
    orch = _orch()
    _family(orch)
    _add(orch, "other", "plan the other half", agent="o", role="decomposer")
    orch.borrowed_tasks["other"] = ["c3"]
    orch._retire_agent("p", "mid")
    orch._abandon_task("mid", "g", "p", 0)
    status = {t: orch.task_graph.tasks[t].status for t in ("c2", "c3", "leaf")}
    assert status == {"c2": 3, "c3": 1, "leaf": 1}                      # c3 is borrowed, and needs its leaf


def test_a_stopped_child_was_not_a_failed_try(monkeypatch):
    import ghost_extractor
    recorded = []
    class _Mem:
        def write(self, kind, text, record):
            if kind == "ghost":
                recorded.append(record["agent_id"])
    monkeypatch.setattr(ghost_extractor, "extract", lambda agent, verdict=None: {
        "agent_id": agent.agent_id, "task": getattr(agent, "task_id", "")})
    orch = _orch()
    orch.memory_store = _Mem()
    _family(orch)
    orch._retire_agent("p", "mid")
    orch._abandon_task("mid", "g", "p", 0)
    assert orch._given_up_on("child 2", None, "mid") is None
    # Healthy children stopped with their parent must not pollute ghost memory
    assert recorded == ["p"]


def test_non_root_and_unmatched_multi_part_failures_are_not_lumped_as_one_part(monkeypatch):
    # Non-root decomposer: 2 unrelated failed children in 2 plans do NOT block a 3rd unrelated child
    orch = _orch()
    _add(orch, "mid", "Handle logistics", parent="root", agent="p", role="decomposer")
    for i, text in enumerate(("Calculate fuel cost", "Check weather forecast")):
        _add(orch, f"f{i}", text, parent="mid", status=3)
        orch.abandoned_tasks.add(f"f{i}")
        orch.spawn_plan_of[f"f{i}"] = i + 1
    assert orch._given_up_on("Book hotel rooms", None, "mid") is None

    # Multi-part root: 2 unrelated unmatched helpers do NOT block a 3rd unmatched helper
    req = "First, find the total fuel cost. Second, choose the cheapest route."
    orch2 = _orch(request=req)
    monkeypatch.setattr(orch2, "_request_part_for", lambda *a: None)
    for i, text in enumerate(("Confirm driver license", "Inspect spare tires")):
        _add(orch2, f"u{i}", text, parent="root", status=3)
        orch2.abandoned_tasks.add(f"u{i}")
        orch2.spawn_plan_of[f"u{i}"] = i + 1
    assert orch2._given_up_on("Verify insurance policy", None, "root") is None


def test_a_task_that_never_started_may_be_asked_again(monkeypatch):
    """The deadlock watchdog closes tasks that were still waiting to start."""
    orch = _orch()
    _add(orch, "stuck", ASK, status=0, deps=["gone"])
    orch._abandon_task("stuck", "g", "orchestrator", 0, reason_label="deadlock")
    assert [s["description"] for s in _spawn(orch, monkeypatch, [{"task": ASK}])] == [ASK]


# ------------------------------------------------------------------ H-9

def test_numeric_labels_name_the_items_that_carry_them(monkeypatch):
    s = _spawn(_orch(), monkeypatch, [
        {"task": "first job", "label": "1"},
        {"task": "second job", "label": "2", "dependencies": ["1"]},
        {"task": "third job", "label": 3, "dependencies": [1, "2"]}])
    ids = {x["description"]: x["task_id"] for x in s}
    assert {x["description"]: x["dependencies"] for x in s} == {
        "first job": [], "second job": [ids["first job"]], "third job": [ids["first job"], ids["second job"]]}


def test_positions_still_work_without_labels(monkeypatch):
    s = _spawn(_orch(), monkeypatch, [{"task": "first job"}, {"task": "second job", "dependencies": ["0"]}])
    assert s[1]["dependencies"] == [s[0]["task_id"]]


@pytest.mark.parametrize("wrote, linked", [("item3", False), ("item_1", True), ("Item 1", True), ("itm1", True)])
def test_a_missing_label_is_not_swapped_for_its_neighbour(monkeypatch, wrote, linked):
    s = _spawn(_orch(), monkeypatch, [{"task": "first job", "label": "item1"},
                                      {"task": "second job", "label": "item2"},
                                      {"task": "third job", "label": "sum", "dependencies": [wrote]}])
    assert next(x for x in s if x["description"] == "third job")["dependencies"] == (
        [s[0]["task_id"]] if linked else [])


def test_camelcase_labels_keep_distinct_trailing_letters(monkeypatch):
    s = _spawn(_orch(), monkeypatch, [
        {"task": "first job", "label": "partA"},
        {"task": "second job", "label": "sum", "dependencies": ["partB"]},
    ])
    assert next(x for x in s if x["description"] == "second job")["dependencies"] == []


# ------------------------------------------------------------------ H-10

DIFFERENT = [("Decide whether record X can go", "Decide whether record Y can go"),
             ("Build the view with cutoff 12", "Build the view with cutoff 14"),
             ("Plan the meals for day one", "Plan the meals for day two"),
             ("Find the minimum shipping time", "Find the maximum shipping time"),
             ("Work out revenue for January", "Work out revenue for February"),
             ("List the rows that are active", "List the rows that are not active"),
             ("Work out the total cost", "Work out the total revenue")]


@pytest.mark.parametrize("a, b", DIFFERENT)
def test_a_perfect_score_does_not_merge_two_questions(monkeypatch, a, b):
    s = _spawn(_orch(_Same()), monkeypatch, [{"task": a}, {"task": b}])
    assert [x["description"] for x in s] == [a, b]                      # same batch
    orch = _orch(_Same())
    _add(orch, "x", a, status=2).result = "r"
    assert [x["description"] for x in _spawn(orch, monkeypatch, [{"task": b}])] == [b]   # against finished work


def test_one_question_in_two_wordings_is_still_linked(monkeypatch):
    orch = _orch(_Same())
    _add(orch, "x", "Work out the total cost of the bus", status=2).result = "r"
    assert _spawn(orch, monkeypatch, [{"task": "Calculate the total cost of the bus"}]) == []
    assert orch.live_agents["g"].awaiting is None


# ------------------------------------------------------------------ H-11

@pytest.mark.parametrize("embed", [None, _Same()])
def test_a_subtask_written_twice_runs_once(monkeypatch, embed):
    s = _spawn(_orch(embed), monkeypatch, [
        {"task": "Weigh the pump.", "label": "a"}, {"task": "weigh the pump", "label": "b"},
        {"task": "Pick the crane for that weight", "label": "c", "dependencies": ["b"]}]
        if embed is None else [
        {"task": "Weigh the pump", "label": "a"}, {"task": "Get the pump weight", "label": "b"}])
    assert len(s) == (2 if embed is None else 1)
    if embed is None:
        assert s[1]["dependencies"] == [s[0]["task_id"]]                # b's reader now reads a


# ------------------------------------------------------------------ H-12

@pytest.mark.parametrize("target", ["root", "mid", "cousin"])
def test_no_child_waits_for_what_waits_for_it(monkeypatch, target):
    orch = _orch()
    _add(orch, "mid", "plan the middle", agent="p", role="decomposer")
    _add(orch, "cousin", "use the middle", status=0, deps=["mid"])
    _add(orch, "free", "unrelated", status=1)
    s = _spawn(orch, monkeypatch, [{"task": "small job", "dependencies": [target, "free"]}], agent="p")
    assert s[0]["dependencies"] == ["free"]


def test_a_colony_told_to_wait_for_its_root_still_finishes(monkeypatch):
    w = _World(monkeypatch, VALVES, [("a", "Count the valves on the drawing", ["root_task_0"], "17")], refused=[])
    assert w.orch.root_task_id == "root_task_0"
    assert w.task("Count the valves on").status == 2
    assert w.orch.task_graph.tasks["root_task_0"].status == 2


# ------------------------------------------------------------------ H-13

def test_a_run_records_what_its_calls_cost(monkeypatch, tmp_path):
    w = _World(monkeypatch, VALVES, [("a", "Count the valves on the drawing", [], "17")], refused=[])
    cost = w.orch.usage.summary()
    assert cost["judge"]["calls"] == len(w.judged) and cost["decide"]["calls"] >= 3 and cost["think"]["calls"] >= 1
    first = w.orch.usage
    rows = bench_runner.run_bench(lambda: types.SimpleNamespace(
        run=lambda text: "1", usage=first), [{"id": "T3-01", "tier": 3, "text": "q"}], tmp_path)
    assert rows[0]["usage"] == cost


def test_time_is_counted_once_and_tokens_go_to_the_open_call(monkeypatch):
    import usage
    clock = iter([0.0, 1.0, 4.0, 10.0])
    monkeypatch.setattr(usage.time, "perf_counter", lambda: next(clock))
    run = usage.start_run()
    with usage.call("outer"):
        with usage.call("inner"):
            usage.tokens(5, 2)
        usage.tokens(7, 1)
    assert run.summary() == {"inner": {"calls": 1, "tokens_in": 5, "tokens_out": 2, "seconds": 3.0},
                             "outer": {"calls": 1, "tokens_in": 7, "tokens_out": 1, "seconds": 7.0}}


def test_no_model_call_goes_uncounted():
    """Every function that calls generate() also records its tokens."""
    missing, found = [], 0
    for name in ("agent_node.py", "serving.py", "main.py", "problem_phaser.py", "thinker.py"):
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))

        def visit(node, inside):
            nonlocal found
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside = node
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
                found += 1
                counted = any(isinstance(n, ast.Call) and ast.unparse(n.func) == "usage.tokens"
                              for n in ast.walk(inside))
                # The thinker's continuation returns its count to the caller that records it.
                if not counted and inside.name != "_continue":
                    missing.append(f"{name}:{node.lineno}")
            for child in ast.iter_child_nodes(node):
                visit(child, inside)
        visit(tree, None)
    assert found >= 9 and missing == []
