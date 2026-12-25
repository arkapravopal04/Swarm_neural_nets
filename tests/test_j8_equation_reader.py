"""J-8 checked from the outside: the real judge and orchestrator, with only the
model's words made up. The code may correct the judge's arithmetic, or cut it
from a lesson, only when it has read the whole equation."""
import os
import sys

import pytest

HERE = os.environ.get("HIVE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402

ROCKET = "The exhaust speed is 3000 m/s and the mass goes from 500 kg to 200 kg. Find the speed gained."
FAIR = ("A fair expects 420 people on Friday, 380 on Saturday and 510 on Sunday. How many people is that? "
        "What do 45 guests and 5 helpers pay at 900 rupees per person?")


class Memory:
    def __init__(self):
        self.lessons = []

    def write(self, kind, text, record):
        if kind == "ghost":
            self.lessons.append(record["failure_reason"])

    def get_success_cache(self, *a, **k):
        return None

    def save_ghosts(self):
        pass


def reject(request, report, critique):
    """One REPORT the judge rejects with `critique`: (prompts the judge got, the stored lesson)."""
    asked = []

    def model(prompt):
        asked.append(prompt)
        return f" {critique}\nVERDICT: reject"
    memory = Memory()
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=Judge(llm_call_fn=model), memory_store=memory)
    orch.spec = {"raw_text": request, "supplies_data": True}
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description=request, dependencies=set()))
    orch.task_graph.add_task(TaskNode(task_id="t1", description="Work out the figure.", dependencies=set(),
                                      parent_task_id="root"))
    orch.colony.register_agent(AgentNode(agent_id="agent_a1", role="executor", status="running",
                                         parent_id=None, task="Work out the figure.", task_id="t1"))
    event = Event(type="completion_request", from_agent="agent_a1")
    event.payload.update(agent_id="agent_a1", parent_id=None, task_id="t1", result=report)
    orch.handle_completion(event)
    return asked, memory.lessons[0]


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


@pytest.mark.parametrize("right", [
    "3000 * ln(500/200) = 2748.87", "3000 * ln(500 / 200) = 2748.87", "sqrt(500 * 200) = 316.23",
    "2^3 + 4 = 12", "1.5e3 + 200 = 1700", "200/500 = 2/5", "500 * 200 = 10^5", "500 * 200 = 1e5",
    "3000 * 500 = 1.5 million", "v * 3 + 500 = 9500", "10% of 3000 + 200 = 500", "2 (500 + 200) = 1400",
    "500 * 3 + 200 * 3 = 1500 + 600 = 2100"])
def test_a_right_equation_is_never_called_wrong(right):
    asked, _ = reject(ROCKET, "The speed gained is 2500 m/s.", f"The figure is wrong: {right}, not 2500.")
    assert len(asked) == 1, asked[-1][-600:]     # no second critique under a false "code check found"


@pytest.mark.parametrize("wrong", [
    "3000 * 500 = 1600000", "500 + 200 = 800 m", "- 500 + 200 = 800", "1500 (3 * 200 + 500 = 1200)",
    "a gain of 3000 / 500 = 7 m/s", "500 + 200 = 800, +10% spare",
    "- 500 + 200 = 800\n- 3000 - 500 = 2600",
    "* Gain: 500 + 200 = 800\n* Fuel: 3000 - 500 = 2600",
    "**500 + 200 = 800** (m/s)",
    "*500 + 200 = 800* m/s",
    "500 + 200 = 800 *m/s*",
    "1) 500 + 200 = 800",
    "(a) 500 + 200 = 800",
    "[Step 1] 500 + 200 = 800",
    "Discount is 10%\n500 + 200 = 800",
    "Cost (in m/s)\n500 + 200 = 800"])
def test_a_wrong_equation_still_is(wrong):
    asked, _ = reject(ROCKET, "The speed gained is 2500 m/s.", f"The figure is wrong:\n{wrong}")
    assert len(asked) == 2 and "A code check found: an earlier review wrote" in asked[1]


def test_a_right_correction_reaches_the_next_agent():
    _, lesson = reject(FAIR, "The total is 800 people.",
                       "The total should be 420 + 380 + 510 = 1310, not 800. The sum leaves out Sunday.")
    assert "1310" in lesson and "leaves out Sunday" in lesson


def test_a_chained_right_correction_reaches_the_next_agent():
    _, lesson = reject(FAIR, "The total is 800 people.",
                       "The total should be 420 + 380 + 510 = 800 + 510 = 1310, not 800. The sum leaves out Sunday.")
    assert "1310" in lesson and "leaves out Sunday" in lesson


@pytest.mark.parametrize("report,critique,bad", [
    ("They pay 45000 rupees.", "The cost should be 900 * 45 = 40,500.", "40,500"),       # forgets the helpers
    ("They pay 45000 rupees.", "The cost should be 900 * 46 = 41,400.", "41,400"),       # 46 is nobody's figure
    ("50 people pay 900 x 50 = 45,000.", "It should be 900 * 5 = 4,500.", "4,500"),      # both are right sums
    ("They pay 45000 rupees.", "The cost should be 900 * ln(45/5) = 1,977.", "1,977")])    # code cannot check it
def test_a_figure_code_cannot_vouch_for_stays_out(report, critique, bad):
    _, lesson = reject(FAIR, report, critique + " The answer is hard to follow.")
    assert bad not in lesson and "hard to follow" in lesson
