"""Regression tests for post-audit Wave 1 fixes across runtime, grader, runner, and fine_tune_v2."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench_runner
import colony_gates
import hive_grader as hg
from judge import Judge
from problem_phaser import Problem_Phaser
from synthesizer import Synthesizer
from tools import ToolRegistry


def test_tools_audit_hook_blocks_udp_utime_and_jails_mkdir(tmp_path):
    r_udp = ToolRegistry.run_code(
        "import socket; "
        "s = socket._socket.socket(socket.AF_INET, socket.SOCK_DGRAM); "
        "socket.SocketType.__base__.sendto(s, b'hi', ('127.0.0.1', 9))"
    )
    assert r_udp["status"] == "error"

    r_utime = ToolRegistry.run_code("import os; os.utime('.', None)")
    assert r_utime["status"] == "error"

    r_mkdir_ok = ToolRegistry.run_code("import os; os.mkdir('sub_ok'); print(os.path.isdir('sub_ok'))")
    assert r_mkdir_ok["status"] == "success" and r_mkdir_ok["data"].strip() == "True"

    r_mkdir_esc = ToolRegistry.run_code(
        "import os, tempfile; os.mkdir(os.path.join(tempfile.gettempdir(), 'hive_escape_probe_dir'))"
    )
    assert r_mkdir_esc["status"] == "error"


def test_tools_verify_math_float_cancellation_and_write_file_guards():
    vm = ToolRegistry.verify_math("0.1 + 0.2 - 0.3 = 0", mode="computational")
    assert vm["status"] == "success" and vm["data"].startswith("TRUE:")

    bad_id = ToolRegistry.write_file("x.txt", "ok", agent_id=123)
    assert bad_id["status"] == "error"
    bad_name = ToolRegistry.write_file("bad.", "ok", agent_id="a1")
    assert bad_name["status"] == "error"


def test_judge_fast_check_underscores_esc_fence_zero_and_legacy_verdicts(monkeypatch):
    assert Judge().fast_check("___", "text")["pass"] is False

    monkeypatch.delenv("HIVE_SERVING", raising=False)
    prompts = []
    j_acc = Judge(llm_call_fn=lambda p, **kw: prompts.append(p) or "VERDICT: accepted")
    assert j_acc.deep_critique(0, "check")["verdict"] == "accept"
    assert "0" in prompts[0]

    j_word = Judge(llm_call_fn=lambda p, **kw: "VERDICT: acceptance of errors")
    assert j_word.deep_critique("out", "check")["verdict"] == "unknown"   # J-6: no ruling

    monkeypatch.setenv("HIVE_SERVING", "v2")
    j_neg = Judge(llm_call_fn=lambda p, **kw: "We cannot accept this output")
    assert j_neg.deep_critique("out", "check")["verdict"] == "unknown"


def test_phaser_and_synthesizer_edge_cases():
    p = Problem_Phaser.__new__(Problem_Phaser)
    assert p._sanitize_generation("Here is the budget breakdown.") == "Here is the budget breakdown."
    assert p._clean_requirements("If budget exceeds 1000, cap overtime.") == [
        "If budget exceeds 1000, cap overtime."
    ]

    assert Synthesizer._strip_raw_scaffolding("Answer: 42\n---END OF OUTPUT---\nExtra trailing") == "42"
    assert Synthesizer._strip_raw_scaffolding("---END OF THINK---\nOUTPUT: 3.14") == "3.14"


def test_hive_grader_fractions_units_bold_think_and_strict():
    assert hg._frac("-1", "-3").strip() == "1/3"
    assert hg.grade({"id": "T1", "tier": 1, "answer_type": "numeric", "answer": -1 / 3,
                     "unit": "dimensionless", "tolerance": 1e-6}, r"$- \frac{1}{3}$") == 1.0
    assert all(hg.unit_info(u) is not None for u in ("hz", "kw", "kpa", "db"))
    assert hg.extract_number("Part 1 **42 mA**")[:2] == (42.0, "mA")
    assert hg.extract_number('<think>{"answer": 99}</think>\n{"answer": 5}')[:2] == (5.0, None)
    assert hg.extract_number("Answer: 7\n\nNot completed: step 999.")[:2] == (7.0, None)
    assert hg.grade_detail({"id": "T1", "tier": 1, "answer_type": "numeric", "answer": 5,
                            "unit": "m", "tolerance": 1e-3}, None, strict=True, present=True)["status"] == "invalid_numeric_answer"


def test_bench_runner_upsert_and_colony_gates_error_zero(tmp_path, monkeypatch):
    summary_p = tmp_path / "summary.jsonl"
    bench_runner._upsert_jsonl(summary_p, {"id": "T1-01", "status": "error"})
    bench_runner._upsert_jsonl(summary_p, {"id": "T1-01", "status": "ok"})
    rows = [json.loads(l) for l in summary_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows == [{"id": "T1-01", "status": "ok"}]

    d = tmp_path / "run"
    d.mkdir()
    (d / "summary.jsonl").write_text(json.dumps({"id": "T1-01", "status": "error"}) + "\n", encoding="utf-8")
    (d / "answers.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(colony_gates, "scores", lambda path, ids=None: {})
    means = colony_gates.per_item_mean([str(d)])
    assert means == {"T1-01": 0.0}


def test_score_eval_u2_report_prose_tool_and_g2_none(tmp_path, monkeypatch):
    import random
    ft2 = str(ROOT / "fine_tune_v2")
    monkeypatch.syspath_prepend(ft2)
    import families_multi as FM
    import score_eval as S
    from _helpers import FakeChatTok

    sc = FM.office_move(random.Random("v2-office_move-0"), 0)
    row_u2 = {
        "id": "u2-rep", "class": "U2", "family": "office_move", "scenario_id": "office_move-0000", "role": "decomposer",
        "generation": 0, "domain": sc.domain,
        "prompt": f'THE REQUEST:\n"{sc.request}"\nYour Task: x\n- a "Part A": abandoned\nAvailable actions:\n- REPORT',
        "response": "ACTION: REPORT\nPAYLOAD: Missing Part A.",
    }
    rec = S.score_row(row_u2, {"text": 'ACTION: SPAWN\nPAYLOAD: {"subtasks": [{"label": "a", "role": "executor", "task": "t", "dependencies": []}]}', "eos": True}, FakeChatTok())
    assert rec["action_ok"] is False and rec["row_correct"] is False

    base_p, arm_p = tmp_path / "base.jsonl", tmp_path / "arm.jsonl"
    base_row = {"id": "1", "family": "office_move", "class": "E1", "role": "executor", "valid": True, "action": "REPORT",
                "stopped": True, "action_ok": True, "invented": False, "arith_error": False, "row_correct": True}
    arm_row = dict(base_row, action="DIE", invented=False, row_correct=False)
    base_p.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    arm_p.write_text(json.dumps(arm_row) + "\n", encoding="utf-8")
    res = S.gates([str(base_p)], [str(arm_p)])
    assert res["G2"] is False
