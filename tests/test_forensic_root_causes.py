"""Regression tests for forensic Root Causes 1, 3, 4, and 5 (hive_run.zip audit).

RC-1  Multi-meaning request figure labels, raised label cap, omitted-term judge note,
      and deterministic omitted-subtotal detection.
RC-3  run_code JSON quote/newline recovery, actionable syntax retry note, and
      multi-call tool_history so a trivial second tool call cannot hide an earlier script.
RC-4  No ARITHMETIC CHECKED BY CODE vouching for equations built (directly or
      transitively) on unproven earlier-agent figures under J-4.
RC-5  Problem_Phaser skips impossible 1-sentence 100-token goal distillation on
      dense multi-part data requests.
"""
import numpy as np
import pytest

from test_h1246_root_causes import ROOT  # noqa: F401 (puts repo root on sys.path)

import judge_desk as desk  # noqa: E402
import serving  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Event, Messenger  # noqa: E402
from orchestrator import Orchestrator, ToolRegistry  # noqa: E402
from problem_phaser import Problem_Phaser  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402
from text_utils import request_all_figure_labels  # noqa: E402

HOSPITAL = (
    "A regional hospital is planning a 5-day mobile vaccination camp across 4 villages with a total budget "
    "of 650,000 rupees and a team of 10 nurses and 4 doctors. First, find the total vaccine doses needed "
    "if the 4 villages have 420, 380, 510, and 290 residents plus a 10% extra buffer, and choose the "
    "cheaper transport between 3 cold-box vans (600 doses each, 28,000 rupees per van) and 2 refrigerated "
    "trucks (950 doses each, 46,000 rupees per truck). Second, using the resident count (excluding buffer), "
    "find how many hours per day the 10 nurses need if each nurse vaccinates 5 residents per hour over the "
    "5 days, and check if it fits an 8-hour shift. Third, calculate the total camp cost combining the "
    "cheaper transport, all doses including buffer at 180 rupees per dose, and 5-day staff allowances of "
    "1,500 rupees per day per nurse and 2,500 rupees per day per doctor, and find the remaining budget. "
    "Fourth, decide what protocol to follow if a cold-chain power failure happens on Day 3."
)

PART1 = ("Find doses and transport", "The total vaccine doses are 1760. Use 3 cold-box vans: 84,000 rupees.")
PART2 = ("Find nurse hours", "The 1600 residents need 320 hours of nursing at 5 residents per hour, or 320 / 10 = 32 hours a day.")
PART3_WRONG = (
    "Transport costs 84,000 rupees with 3 vans. Doses cost 1760 * 180 = 316,800 rupees. "
    "Nurse pay is 10 * 5 * 1,500 = 75,000 rupees, and doctor pay is 4 * 5 * 2,500 = 50,000 rupees. "
    "Total is 84,000 + 316,800 + 75,000 = 475,800 rupees. The closing balance is 650,000 - 475,800 = 174,200 rupees."
)
PART3_RIGHT = (
    "Transport costs 84,000 rupees with 3 vans. Doses cost 1760 * 180 = 316,800 rupees. "
    "Nurse pay is 10 * 5 * 1,500 = 75,000 rupees, and doctor pay is 4 * 5 * 2,500 = 50,000 rupees. "
    "Total is 84,000 + 316,800 + 75,000 + 50,000 = 525,800 rupees. The closing balance is 650,000 - 525,800 = 124,200 rupees."
)
ROOT_WRONG = (
    "The 1600 residents need 320 hours of nursing at 5 residents per hour, or 32 hours a day. "
    "Transport costs 84,000 rupees with 3 vans. Doses cost 1760 * 180 = 316,800 rupees. "
    "The closing balance is 650,000 - 475,800 = 174,200 rupees. "
    "Check the temperature of the vaccines immediately after the power failure."
)


def test_prompt_builder_hash_contract_preserved():
    assert serving.prompt_builder_hash() == "eedfe26db8ef"


# ------------------------------------------------------------------ RC-1

def test_multi_meaning_figure_labels_and_omitted_subtotal_detection():
    all_lbl = request_all_figure_labels(HOSPITAL)
    assert all_lbl[4.0] == ["4 villages", "4 doctors"]
    assert "5 residents per hour" in all_lbl[5.0] and "5 days" in all_lbl[5.0]
    assert all_lbl[10.0] == ["10 nurses", "10% extra buffer"]

    orch = Orchestrator(ColonyState(1000, None), TaskGraph(), Messenger())
    derivs = orch._labelled_derivations(all_lbl, PART3_WRONG)
    assert any("4 [villages / doctors]" in d for d in derivs)
    assert any("10 [nurses]" in d for d in derivs)
    assert not any("extra buffer" in d for d in derivs)

    note_wrong = orch._omitted_subtotal_note(PART3_WRONG)
    assert "Subtotal check" in note_wrong and "50,000" in note_wrong
    assert orch._omitted_subtotal_note(PART3_RIGHT) == ""

    # Rejected alternative comparison must not trigger a false positive.
    alt = (
        "Trucks cost 2 * 46,000 = 92,000 rupees, more expensive than vans. "
        "Vans cost 3 * 28,000 = 84,000 rupees. Doses cost 1760 * 180 = 316,800 rupees. "
        "Total is 84,000 + 316,800 = 400,800 rupees."
    )
    assert orch._omitted_subtotal_note(alt) == ""

    # Separate non-money / division sub-problem (e.g. hours) must not trigger on a rupee total.
    mixed_units = (
        "Nursing load is 1,600 / 5 = 320 hours and capacity is 3 * 600 = 1,800 doses. "
        "Nurse pay is 10 * 5 * 1,500 = 75,000 rupees and doctor pay is 4 * 5 * 2,500 = 50,000 rupees. "
        "Total cost is 84,000 + 316,800 + 75,000 + 50,000 = 525,800 rupees."
    )
    assert orch._omitted_subtotal_note(mixed_units) == ""


# ------------------------------------------------------------------ RC-4

def test_j4_suppresses_arithmetic_vouching_on_unproven_and_transitive_equations(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")

    # Root roll-up: every equation touches unproven earlier figures -> no ARITHMETIC CHECKED BY CODE.
    r_root = desk.run_case(
        ("root", "plain", HOSPITAL, ROOT_WRONG, False, None),
        "full",
        lambda p: "VERDICT: reject",
        earlier=[PART1, PART2, ("Cost", PART3_WRONG)],
    )
    p_root = r_root["prompts"][0]
    assert "FIGURES FROM OTHER AGENTS:" in p_root
    assert "ARITHMETIC CHECKED BY CODE" not in p_root

    # D-17 linked Part 3: equations built on 1760/84000 (and transitive 475,800 / 174,200)
    # are NOT vouched; only pure request-grounded equations remain, alongside the omitted-term
    # wording, multi-meaning labels, and Subtotal check for 50,000.
    r_p3 = desk.run_case(
        ("p3", "plain", HOSPITAL, PART3_WRONG, False, None),
        "full",
        lambda p: "VERDICT: reject",
        earlier=[PART1],
    )
    p_p3 = r_p3["prompts"][0]
    arith_block = p_p3.split("ARITHMETIC CHECKED BY CODE", 1)[1].split("=== BEGIN OUTPUT", 1)[0]
    assert "316,800 =" not in arith_block
    assert "475,800 =" not in arith_block
    assert "174,200 =" not in arith_block
    assert "4 [villages / doctors]" in arith_block
    assert "180 rupees per dose" in arith_block and "2,500 rupees per day" in arith_block
    assert "required term or factor from the request was left out" in arith_block
    assert "Subtotal check: the OUTPUT computed 50,000 earlier" in p_p3


# ------------------------------------------------------------------ RC-3

def test_run_code_json_recovery_and_actionable_retry_message():
    broken_valid = '{"tool_name": "run_code", "args": {"code_string": "x = 1760 * 180\\nprint(\\"total:\\", x)"}}'
    rec = Agent._recover_run_code_payload(broken_valid)
    assert rec is not None and rec["tool_name"] == "run_code"
    assert 'print("total:", x)' in rec["args"]["code_string"]

    # Escaped backslash-n inside a Python string literal must stay literal \\n, not break the string.
    escaped_nl = '{"tool_name": "run_code", "args": {"code_string": "print(\'a\\\\nb\')\\nprint("ok")"}}'
    rec2 = Agent._recover_run_code_payload(escaped_nl)
    assert rec2 is not None and "print('a\\nb')" in rec2["args"]["code_string"]

    bad_syntax = (
        '{"tool_name": "run_code", "args": {"code_string": '
        '"residents = [420, 380]\ndoses = sum(residents) * 1.1 = {:.8f}".format(1)}}'
    )
    assert Agent._recover_run_code_payload(bad_syntax) is None
    ag = Agent(None, None, Messenger(),
               AgentNode(agent_id="a1", role="executor", status="running",
                         parent_id=None, task="cost", task_id="t1"))
    ag.request_tool(bad_syntax)
    assert "Keep using run_code" in ag.fail_reason and "single quotes" in ag.fail_reason


def test_tool_history_retains_earlier_call_when_second_call_runs(monkeypatch):
    orch = Orchestrator(ColonyState(1000, None), TaskGraph(), Messenger())
    orch.root_task_id = "t1"
    orch.spec = {"raw_text": HOSPITAL, "goal": HOSPITAL, "requirement": [], "domain": "General"}
    orch.task_graph.add_task(TaskNode(task_id="t1", description="nurse hours", status=1, required_role="executor"))
    ag = Agent(None, None, Messenger(),
               AgentNode(agent_id="a1", role="executor", status="running",
                         parent_id=None, task="nurse hours", task_id="t1"))
    orch.colony.register_agent(ag.node)
    orch.live_agents["a1"] = ag

    outputs = [{"status": "success", "data": "64"}, {"status": "success", "data": "1600"}]
    monkeypatch.setattr(ToolRegistry, "execute", staticmethod(lambda *a, **k: outputs.pop(0)))

    for code in ("print(320 / 5)", "print(420 + 380 + 510 + 290)"):
        ev = Event(type="tool_request", from_agent="a1")
        ev.payload = {"agent_id": "a1", "tool_name": "run_code", "args": {"code_string": code}}
        orch.handle_tool_request(ev)

    out_c = orch._tool_output_for_critique(ag, "32 hours a day", "a1", "t1")
    code_c = orch._tool_code_for_critique(ag)
    assert "64" in out_c and "1600" in out_c
    assert "print(320 / 5)" in code_c and "print(420 + 380 + 510 + 290)" in code_c


# ------------------------------------------------------------------ RC-5

def test_phaser_skips_impossible_distillation_on_dense_multipart_request():
    p = Problem_Phaser.__new__(Problem_Phaser)
    p.llm = None  # fails immediately if any LLM draw is attempted
    p.embed_model = type("_E", (), {"encode": lambda self, s, **k: np.ones(4, dtype=np.float32)})()
    assert p._should_use_raw_goal(HOSPITAL) is True
    assert p._should_use_raw_goal("Our hiking group argues every month about which trail to do. How should we decide?") is False
    goal, vec = p._get_goal_prompt(HOSPITAL)
    assert goal == HOSPITAL
    assert p.goal_fidelity_record == {"outcome": "direct_raw_text", "attempts": []}
    assert vec.shape == (4,)
