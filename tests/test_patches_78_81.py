"""
PATCH 78: the synthesis may not change the root's settled answer.
PATCH 79: a short answer under the drift floor is critiqued, not executed.
PATCH 80: a subtask re-issued under a new task_id inherits its attempts.
PATCH 81: a printout that echoes a typed-in figure is flagged to the critique.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from colony_state import AgentNode, ColonyState
from event_queue import Messenger
from judge import Judge, typed_literal_note, DRIFT_FLOOR_SHORT_WORDS
from orchestrator import Orchestrator
from synthesizer import keep_root_answer
from task_graph import TaskGraph, TaskNode


# ------------------------------------------------------------ PATCH 78

def test_changed_choice_letter_falls_back_to_root():
    # L4 T4-12: root accepted C, synthesis shipped "A) ...".
    final, reason = keep_root_answer("A) B is true, because ...", "ANSWER: C")
    assert final == "ANSWER: C" and reason


def test_extra_conflicting_letter_falls_back_to_root():
    final, reason = keep_root_answer("C) X and Z. Also B) fits.", "C")
    assert final == "C" and reason


def test_same_letter_keeps_synthesis():
    assert keep_root_answer("The answer is C.", "ANSWER: C") == ("The answer is C.", None)


def test_lowercase_a_is_not_a_label():
    # "the answer is a ..." must not read as choice A.
    assert keep_root_answer("The answer is a set of 12 items.", "There are 12 items.")[1] is None


def test_missing_number_falls_back_to_root():
    final, reason = keep_root_answer("It is 4.8.", "The minimum value is 3.2.")
    assert final == "The minimum value is 3.2." and reason
    # Bare numeric roots (with or without units/currency) are also protected.
    final, reason = keep_root_answer("It is 4.8.", "3.2")
    assert final == "3.2" and reason
    final, reason = keep_root_answer("Total: 999 m/s", "3312.38 m/s")
    assert final == "3312.38 m/s" and reason
    final, reason = keep_root_answer("Total: $900", "$750")
    assert final == "$750" and reason


def test_same_number_differently_written_keeps_synthesis():
    assert keep_root_answer("Total: 3,312.38 m/s", "ANSWER: 3312.38 m/s")[1] is None
    assert keep_root_answer("The minimum is 3.20", "3.2")[1] is None


def test_long_root_is_left_to_the_synthesis():
    root = "word " * 30 + "C"
    assert keep_root_answer("A) something", root) == ("A) something", None)


# ------------------------------------------------------------ PATCH 79

class _Agent:
    def __init__(self):
        self.warning_count = 0
        self.role = "executor"
        self.task = "Find the smallest N."
        self.fail_reason = None


def _judge(similarity):
    j = Judge(llm_call_fn=None)
    j.semantic_check = lambda a, b: similarity
    j.critiques = 0

    def deep(output, task, project_goal=None, **kw):
        j.critiques += 1
        return {"verdict": "accept", "reasoning": "VERDICT: accept"}
    j.deep_critique = deep
    return j


VEC = np.ones(4)
SHORT = "The smallest N is 12: for G=12 and N=12, all three constraints are satisfied."


def test_short_answer_under_floor_goes_to_critique():
    j = _judge(0.265)
    v = j.decide(_Agent(), SHORT, "text", output_embedding=VEC, target_embedding=VEC,
                 needs_deep_check=True)
    assert j.critiques == 1
    assert v["verdict"] == "promote" and v["floor_escalated"] is True


def test_long_answer_under_floor_is_still_executed():
    j = _judge(0.1)
    long = " ".join(["filler"] * (DRIFT_FLOOR_SHORT_WORDS + 5))
    v = j.decide(_Agent(), long, "text", output_embedding=VEC, target_embedding=VEC,
                 needs_deep_check=True)
    assert v["verdict"] == "execute" and v["tier"] == 2 and j.critiques == 0


def test_floor_boundaries():
    exact = " ".join(["word"] * DRIFT_FLOOR_SHORT_WORDS)
    over = " ".join(["word"] * (DRIFT_FLOOR_SHORT_WORDS + 1))
    j = _judge(0.3)   # exactly the floor counts as under it
    assert j.decide(_Agent(), exact, "text", output_embedding=VEC, target_embedding=VEC,
                    needs_deep_check=True)["floor_escalated"] is True
    j = _judge(0.3)
    assert j.decide(_Agent(), over, "text", output_embedding=VEC, target_embedding=VEC,
                    needs_deep_check=True)["verdict"] == "execute"


def test_floor_without_deep_check_is_still_executed():
    j = _judge(0.1)
    v = j.decide(_Agent(), SHORT, "text", output_embedding=VEC, target_embedding=VEC,
                 needs_deep_check=False)
    assert v["verdict"] == "execute" and j.critiques == 0


def test_warn_band_unchanged_on_first_report():
    # PATCH 41 behaviour above the floor is untouched: first low report warns.
    j = _judge(0.45)
    v = j.decide(_Agent(), SHORT, "text", output_embedding=VEC, target_embedding=VEC,
                 needs_deep_check=True)
    assert v["verdict"] == "warn" and j.critiques == 0


# ------------------------------------------------------------ PATCH 80

class _Mem:
    def write(self, *a, **k):
        return 1

    def get_success_cache(self, description, task_id=None):
        return None


def _orch():
    return Orchestrator(ColonyState(initial_budget=100, goal_embedding=None),
                        TaskGraph(), Messenger(), memory_store=_Mem())


LONG = ("Compute a filtered latest-revision view with cutoff sequence 12. "
        "This is explicitly required before the totals.")
SHORT_TEXT = "Compute a filtered latest-revision view with cutoff sequence 12."


def _wire(orch, spawned, abandoned):
    def anchor(node, why):   # PATCH 63 rewrites the retry to the request's words
        node.description = SHORT_TEXT
    orch._anchor_task_to_request = anchor
    orch._abandon_task = (lambda task_id, parent_id, agent_id, attempts, **kw:
                          abandoned.append((task_id, attempts)))
    orch.spawn_agent = lambda **kw: spawned.append(kw) or "agent_x"


def _fail(orch, task_id, n):
    for i in range(n):
        aid = f"{task_id}_a{i}"
        orch.colony.register_agent(AgentNode(agent_id=aid, role="executor", status="running",
                                             parent_id=None, task="t", fail_reason="wrong"))
        orch._kill_and_respawn(agent_id=aid, task_id=task_id, role="executor", parent_id=None)


def test_reissued_copy_after_anchoring_inherits_attempts():
    # g6 T4-09: the first copy was created with the long text, anchored to the
    # request's words on its first retry, abandoned; the re-plan copy arrived
    # with the short text and started again at zero.
    orch = _orch()
    spawned, abandoned = [], []
    _wire(orch, spawned, abandoned)
    orch.task_graph.add_task(TaskNode(task_id="task_old", description=LONG))
    _fail(orch, "task_old", orch.MAX_TASK_ATTEMPTS + 1)
    assert abandoned == [("task_old", orch.MAX_TASK_ATTEMPTS)]
    orch.task_graph.add_task(TaskNode(task_id="task_new", description=SHORT_TEXT))
    n_spawned = len(spawned)
    _fail(orch, "task_new", 1)
    assert abandoned[-1] == ("task_new", orch.MAX_TASK_ATTEMPTS)
    assert len(spawned) == n_spawned


def test_root_neither_inherits_nor_contributes():
    orch = _orch()
    spawned, abandoned = [], []
    _wire(orch, spawned, abandoned)
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="child", description=SHORT_TEXT))
    _fail(orch, "child", orch.MAX_TASK_ATTEMPTS + 1)
    orch.task_graph.add_task(TaskNode(task_id="root", description=SHORT_TEXT))
    _fail(orch, "root", 1)
    assert ("root", orch.MAX_TASK_ATTEMPTS) not in abandoned
    assert orch.respawn_counts["root"] == 1


def test_first_failure_of_new_text_counts_one_attempt():
    orch = _orch()
    spawned, abandoned = [], []
    _wire(orch, spawned, abandoned)
    orch.task_graph.add_task(TaskNode(task_id="t1", description=LONG))
    _fail(orch, "t1", 1)
    assert orch.respawn_counts["t1"] == 1 and not abandoned
    # recorded under both wordings
    keys = orch._attempt_keys["t1"]
    assert len(keys) == 2 and all(orch.text_attempts[k] == 1 for k in keys)


def test_same_generic_text_under_different_parents_is_not_shared():
    orch = _orch()
    spawned, abandoned = [], []
    _wire(orch, spawned, abandoned)
    orch._anchor_task_to_request = lambda node, why: None
    orch.task_graph.add_task(TaskNode(task_id="v1", description="Verify the result.", parent_task_id="d1"))
    orch.task_graph.add_task(TaskNode(task_id="v2", description="Verify the result.", parent_task_id="d2"))
    _fail(orch, "v1", orch.MAX_TASK_ATTEMPTS + 1)
    _fail(orch, "v2", 1)
    assert [a for a in abandoned if a[0] == "v2"] == []
    assert orch.respawn_counts["v2"] == 1


def test_failed_spawn_rolls_back_text_counts():
    orch = _orch()
    spawned, abandoned = [], []
    _wire(orch, spawned, abandoned)
    orch.spawn_agent = lambda **kw: None
    orch.task_graph.add_task(TaskNode(task_id="t1", description=LONG))
    _fail(orch, "t1", 1)
    assert orch.text_attempts == {}


# ------------------------------------------------------------ PATCH 81

def test_echoed_typed_guess_is_flagged():
    note = typed_literal_note("The energy is 2730.67 J.", "print(2730.67)", "2730.67",
                              "A 500 kg mass ...")
    assert "2730.67" in note


def test_computed_figure_is_not_flagged():
    assert typed_literal_note("The energy is 2730.67 J.", "m = 500\nprint(m * 5.46134)",
                              "2730.67", "A 500 kg mass ...") == ""


def test_input_from_the_task_is_not_flagged():
    assert typed_literal_note("Mass 500 kg gives 3312.38", "m = 500\nprint(m)", "500",
                              "A vehicle of 500 kg") == ""


def test_small_whole_numbers_are_ignored():
    assert typed_literal_note("Answer 3", "print(3)", "3", "") == ""


def test_comments_and_asserts_are_not_typed_answers():
    assert typed_literal_note("b is 4096", "a = 2048\nb = a*2  # expect 4096\nprint(b)", "4096", "") == ""
    assert typed_literal_note("x is 12.5", "x = 50/4\nassert abs(x-12.5) < 1e-9\nprint(x)", "12.5", "") == ""
    assert typed_literal_note("x is 12.5", "x = 50/4\nassert(abs(x-12.5) < 1e-9)\nprint(x)", "12.5", "") == ""
    assert typed_literal_note("x is 12.5", "x = 50/4\nassert (\n    abs(x - 12.5) < 1e-9\n)\nprint(x)", "12.5", "") == ""


def test_status_line_root_does_not_replace_answer():
    # a root roll-up with one number is not an answer to protect
    assert keep_root_answer("The total cost is Rs 750 per plot.",
                            "Combined the 2 subtask results.")[1] is None


def test_upstream_result_is_given():
    orch = _orch()
    orch.spec = {"raw_text": "Add 18% tax to the subtotal.", "goal": ""}
    orch.task_graph.add_task(TaskNode(task_id="up", description="Find the subtotal.",
                                      status=2, result="The subtotal is 2730.67."))
    orch.task_graph.add_task(TaskNode(task_id="t", description="Add tax.", dependencies=["up"]))
    orch._supporting_completed_tasks = lambda tid: [orch.task_graph.tasks["up"]]
    given = orch._given_text_for_literals("t")
    assert typed_literal_note("Using 2730.67, the total is 3222.19", "sub = 2730.67\nprint(sub, round(sub*1.18, 2))",
                              "2730.67 3222.19", given) == ""


def test_no_tool_call_no_note():
    assert typed_literal_note("Answer 4.8", None, None, "") == ""
