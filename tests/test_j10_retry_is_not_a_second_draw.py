"""J-10: after a reject, a REPORT gets no free second draw from a judge that samples.
Real Judge and Orchestrator.handle_completion, scripted critiques, made-up question."""
import pytest

from test_h1246_root_causes import ROOT  # noqa: F401  (puts the tree under test on sys.path)

from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402

ASK = "A fair expects 420 people on Friday, 380 on Saturday and 510 on Sunday. How many people is that in total?"
SHORT, RIGHT = "The total is 420 + 380 = 800 people.", "The total is 420 + 380 + 510 = 1,310 people."
NO, YES = "REASONING: It leaves out Sunday.\n\nVERDICT: reject", "REASONING: It adds up.\n\nVERDICT: accept"


class Colony:
    def __init__(self, replies, greedy=False, monkeypatch=None):
        monkeypatch.setenv("HIVE_SERVING", "v2")
        self.calls, replies = [], list(replies)

        def ask(prompt):
            self.calls.append(prompt)
            return replies.pop(0)
        ask.greedy = greedy
        self.orch = o = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                                     judge=Judge(llm_call_fn=ask))
        o.spec, o.root_task_id = {"raw_text": ASK, "supplies_data": True}, "root"
        o.task_graph.add_task(TaskNode(task_id="root", description=ASK, dependencies=set()))
        for t in ("t1", "t2"):
            o.task_graph.add_task(TaskNode(task_id=t, description=ASK, parent_task_id="root", dependencies=set()))
        self.n = 0

    def report(self, said, task="t1", tool=None):
        self.n += 1
        name = f"agent_{self.n}"
        a = AgentNode(agent_id=name, role="executor", status="running", parent_id=None, task=ASK, task_id=task)
        if tool:
            a.last_tool_args = {"code_string": tool[0]}
            a.last_tool_result = f"[TOOL RESULT - run_code]: SUCCESS: {tool[1]}"
        self.orch.colony.register_agent(a)
        e = Event(type="completion_request", from_agent=name)
        e.payload.update(agent_id=name, parent_id=None, task_id=task, result=said)
        self.orch.handle_completion(e)
        return self.orch.task_graph.tasks[task].status == 2

    def count(self, name):
        return self.orch.colony.verdict_counts.get(name, 0)


def test_the_same_rejected_report_is_not_judged_again(monkeypatch):
    c = Colony([NO, YES], monkeypatch=monkeypatch)
    assert not c.report(SHORT) and not c.report("The total is  420 + 380 = 800 people.\n")
    assert len(c.calls) == 1 and c.count("tier3_same_report") == 1 and c.count("tier3_reject") == 1


def test_the_same_words_with_code_behind_them_are_judged(monkeypatch):
    c = Colony([NO, YES, YES], monkeypatch=monkeypatch)
    c.report(RIGHT)
    assert c.report(RIGHT, tool=("print(420+380+510)", "1310")) and len(c.calls) == 3


def test_another_task_is_not_touched(monkeypatch):
    c = Colony([NO, YES], monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(SHORT, task="t2") and len(c.calls) == 2


@pytest.mark.parametrize("second, accepted", [(YES, True), (NO, False)])
def test_an_accept_after_a_reject_must_hold_twice(second, accepted, monkeypatch):
    c = Colony([NO, YES, second], monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(RIGHT) is accepted
    assert len(c.calls) == 3 and c.calls[1] == c.calls[2]      # the same question, sampled again
    assert c.count("tier3_second_look") == 1 and c.count("tier3_second_look_reject") == (not accepted)
    assert (c.count("tier3_accept"), c.count("tier3_reject")) == ((1, 1) if accepted else (0, 2))


def test_a_first_accept_is_asked_once(monkeypatch):
    c = Colony([YES], monkeypatch=monkeypatch)
    assert c.report(RIGHT) and len(c.calls) == 1


def test_a_greedy_judge_is_not_asked_to_repeat_itself(monkeypatch):
    c = Colony([NO, YES], greedy=True, monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(RIGHT) and len(c.calls) == 2


def test_no_ruling_the_second_time_leaves_the_accept(monkeypatch):
    c = Colony([NO, YES, "", ""], monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(RIGHT) and not c.count("tier3_second_look_reject")


def test_a_second_look_reject_on_false_arithmetic_does_not_count(monkeypatch):
    false = "REASONING: The answer is wrong because 420 + 380 + 510 = 1,400.\n\nVERDICT: reject"
    c = Colony([NO, YES, false], monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(RIGHT) and c.count("tier3_second_look") == 1 and not c.count("tier3_second_look_reject")


def test_each_look_is_paid_for_and_a_repeat_is_free(monkeypatch):
    def spent(*says):
        c = Colony(says, monkeypatch=monkeypatch)
        paid = []
        debit = c.orch.colony.debit_energy
        c.orch.colony.debit_energy = lambda a, n, category=None: paid.append((category, n)) or debit(a, n, category=category)
        c.report(SHORT)
        del paid[:]
        c.report(SHORT if len(says) == 1 else RIGHT)
        return [(cat, n) for cat, n in paid if cat and cat.startswith("tier3")]
    assert [cat for cat, _ in spent(NO, YES, NO)] == ["tier3_recheck", "tier3_critique"]
    assert spent(NO) == []
    # When the second look accepts (or is unknown/unfounded), it must bill Call 2's length, not Call 1 twice.
    short_yes = "REASONING: " + "A" * 50 + "\n\nVERDICT: accept"
    long_yes = "REASONING: " + "B" * 450 + "\n\nVERDICT: accept"
    long_no = "REASONING: " + "B" * 450 + "\n\nVERDICT: reject"
    assert spent(NO, short_yes, long_yes) == [("tier3_recheck", 4), ("tier3_critique", 1)]
    assert spent(NO, short_yes, long_no) == [("tier3_recheck", 1), ("tier3_critique", 4)]
