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
    c = Colony([NO, YES], monkeypatch=monkeypatch)
    c.report(RIGHT)
    assert c.report(RIGHT, tool=("print(420+380+510)", "1310")) and len(c.calls) == 2


def test_another_task_is_not_touched(monkeypatch):
    c = Colony([NO, YES], monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(SHORT, task="t2") and len(c.calls) == 2


@pytest.mark.parametrize("greedy", [True, False])
def test_a_new_report_after_a_reject_is_asked_once(greedy, monkeypatch):
    """Asking twice was tried: on the real model it lost more right answers than it stopped wrong ones."""
    c = Colony([NO, YES], greedy=greedy, monkeypatch=monkeypatch)
    c.report(SHORT)
    assert c.report(RIGHT) and len(c.calls) == 2


def test_a_repeat_is_free(monkeypatch):
    c = Colony([NO], monkeypatch=monkeypatch)
    paid = []
    debit = c.orch.colony.debit_energy
    c.orch.colony.debit_energy = lambda a, n, category=None: paid.append(category) or debit(a, n, category=category)
    c.report(SHORT)
    assert "tier3_critique" in paid
    del paid[:]
    c.report(SHORT)
    assert not [p for p in paid if p and p.startswith("tier3")]
