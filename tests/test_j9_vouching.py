"""J-9 checked from the outside: the real judge and orchestrator, with only the
model's words made up. Code may call an equation of the REPORT right only when
it is, and must say so when it is plainly wrong."""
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

REQUEST = ("A stall has 2000 tickets, 900 jars, 45 crates, 1760 cups at 600 a van, a rate of 0.51, "
           "2.5 kg at 1.3 a kg, and 84,000 rupees for 1,800 boxes. Work out the totals.")


def prompts_for(report, critique="Fine.\nVERDICT: accept"):
    asked = []

    def model(prompt):
        asked.append(prompt)
        return " " + critique
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=Judge(llm_call_fn=model), memory_store=None)
    orch.spec = {"raw_text": REQUEST, "supplies_data": True}
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description=REQUEST, dependencies=set()))
    orch.task_graph.add_task(TaskNode(task_id="t1", description="Work out the figure.", dependencies=set(),
                                      parent_task_id="root"))
    orch.colony.register_agent(AgentNode(agent_id="agent_a1", role="executor", status="running",
                                         parent_id=None, task="Work out the figure.", task_id="t1"))
    event = Event(type="completion_request", from_agent="agent_a1")
    event.payload.update(agent_id="agent_a1", parent_id=None, task_id="t1", result=report)
    orch.handle_completion(event)
    return asked


@pytest.fixture(autouse=True)
def v2(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")


VOUCHED, FALSE = "These steps are right", "A code check found: the OUTPUT writes"


@pytest.mark.parametrize("report", [
    "The total is 2000 * 0.51 = 1025 tickets.", "The price is 2.5 * 1.3 = 3.26 rupees.",
    "The stress is 45 / 10 / 10,000 = 0.0045 less, or 45 / 900 / 10 = 0.01."])
def test_a_near_miss_is_not_vouched_for(report):
    prompt = prompts_for(report)[0]
    vouched = prompt.split("equations): ")[1].split(". These")[0] if VOUCHED in prompt else ""
    assert not any(bad in vouched for bad in ("1,025", "3.26", "0.01 ="))


@pytest.mark.parametrize("report,true", [
    ("The jars cost 900 * 45 = 41000 rupees.", "40,500"), ("That is 45 / 10 / 10,000 = 0.045 MPa.", "0.00045"),
    ("Together 900 + 45 + 600 = 1,000 items.", "1,545")])
def test_a_false_equation_is_reported_to_the_judge(report, true):
    prompt = prompts_for(report)[0]
    assert FALSE in prompt and true in prompt.split(FALSE)[1].split("\n")[0]
    assert VOUCHED not in prompt and "FIGURES CHECKED" not in prompt


@pytest.mark.parametrize("report", [
    "The jars cost 900 * 45 = 40,500 rupees.", "Each box costs 84,000 / 1,800 = 46.67 rupees.",
    "The share is 600 / 1,800 = 33% of the boxes."])
def test_a_right_equation_is_still_vouched_for(report):
    prompt = prompts_for(report)[0]
    assert VOUCHED in prompt and FALSE not in prompt
    assert ("rounded from 46.6667" in prompt) is ("46.67" in report)


@pytest.mark.parametrize("report", [
    "We need 1760 / 600 = 3 vans.", "Each box costs 84,000 / 1,800 = 46.666... rupees.",
    "That is 45 / 900 = 5% of them.", "Start at 9:30 + 2 = 11:30.", "It costs 900 + Rs 45 + 600 = 1,545.",
    "The gain is 900 * ln(1800/600) = 988.75.", "The share is 900/1800 = 1/2.", "The jars run out at 45-60 = 5 crates."])
def test_rounding_and_unread_equations_are_not_called_false(report):
    assert FALSE not in prompts_for(report)[0]


def test_rounding_up_in_a_critique_is_not_called_false_either():
    asked = prompts_for("Take 2 vans.", "It needs 1760 / 600 = 3 vans, not 2.\nVERDICT: reject")
    assert len(asked) == 1


@pytest.mark.parametrize("report,true", [
    ("The share is 45 / 900 = 500%.", "5%"),
    ("The share is 45 / 900 * 100 = 500%.", "5%"),
    ("The share is 45 / 900 * 100 = 50000%.", "5%"),
    ("The share is 45 / 900 = 0.05%.", "5%"),
    ("The share is 45 / 900 = 2%.", "5%"),
])
def test_wrong_percent_equations_are_never_vouched_and_report_true_percent(report, true):
    prompt = prompts_for(report)[0]
    assert VOUCHED not in prompt
    assert FALSE in prompt and f"= {true}" in prompt.split(FALSE)[1].split("\n")[0]


@pytest.mark.parametrize("report", [
    "The share is 45 / 900 * 100 = 5%.",
    "The share is 100 - 35 = 65%.",
    "Each team gets 100 / 4 = 25%.",
    "The share is 600 / 1,800 = 33% of the boxes.",
    "The net is 0.3 - 0.1 - 0.2 = 0.",
])
def test_valid_percent_and_near_zero_equations_are_vouched_for(report):
    prompt = prompts_for(report)[0]
    assert VOUCHED in prompt and FALSE not in prompt
    if "33%" in report:
        assert "rounded from 33.3333%" in prompt


@pytest.mark.parametrize("report", [
    "The fraction is 2 / 3 = 0.66...",
    "The fraction is 2 / 3 = 0.6...",
])
def test_truncated_repeating_decimals_are_not_called_false(report):
    assert FALSE not in prompts_for(report)[0]

