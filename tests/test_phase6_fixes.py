"""Phase 6 verification tests: Section F (sims, non-latent probes, papers/docs,
repo config) and Section G6 (untested production surfaces).
"""
import importlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from _helpers import FakeChatTok as _FakeChatTok, FakeInputs as _FakeInputs, fake_faiss_module as _fake_faiss_module

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sims" / "reservation_formula"
PROBES_DIR = ROOT / "probes"


# ---------------------------------------------------------------------------
# F1, F2, F6: Reservation sims
# ---------------------------------------------------------------------------

def test_f1_script_judge_accepts_live_orchestrator_kwargs_and_runs_colony(monkeypatch):
    monkeypatch.syspath_prepend(str(SIM_DIR))
    harness = importlib.import_module("harness")

    monkeypatch.setattr(harness, "WORLD", SimpleNamespace(
        agent_state={}, cost=harness.CostModel(), uni=lambda t: t[0],
    ))
    judge = harness.ScriptJudge()
    agent = SimpleNamespace(agent_id="missing_id")
    out = judge.decide(
        agent,
        output="42",
        output_type="text",
        output_embedding=None,
        target_embedding=None,
        needs_deep_check=True,
        project_goal="goal",
        request_text="req",
        request_labels=["42"],
        derivations_checked=[],
        figures_follow=True,
        tool_output="42",
        critique_check=None,
        ungrounded_figures=[],
        labelled_estimates=[],
        built_on=[],
        tool_code="",
    )
    assert out["verdict"] == "promote"

    res = harness.run_colony(harness.healthy_tree(), 500, seed=0)
    assert res.outcome == "success"


def test_f2_pick_rejects_overflow_and_f2_sweep_produces_nonzero_retries(monkeypatch):
    monkeypatch.syspath_prepend(str(SIM_DIR))
    mc = importlib.import_module("montecarlo")

    rng = random.Random(0)
    with pytest.raises(ValueError, match="sum to"):
        mc.pick(rng, [(0.85, "ok"), (0.20, "warn")])
    with pytest.raises(ValueError, match="negative probability"):
        mc.pick(rng, [(-0.05, "bad"), (1.0, "ok")])

    mid_exec = 0
    root_double_warn = 0
    root_exec = 0
    for seed in range(300):
        tree = mc.random_tree(seed, fail_mult=2.0)
        if tree.attempts[0].verdicts == ("warn", "warn", "promote"):
            root_double_warn += 1
        if tree.attempts[0].verdicts == ("execute",):
            root_exec += 1
        for child in tree.children:
            if child.attempts[0].verdicts == ("execute",):
                mid_exec += 1

    assert mid_exec > 0
    assert root_double_warn > 0
    assert root_exec > 0


def test_f6_sims_drift_and_fitting_guards(monkeypatch):
    monkeypatch.syspath_prepend(str(SIM_DIR))
    harness = importlib.import_module("harness")
    formula = importlib.import_module("formula")
    mc = importlib.import_module("montecarlo")
    fit_q = importlib.import_module("fit_quantiles")
    refit = importlib.import_module("refit_from_runs")
    from agent_node import Agent

    assert fit_q.fit([]) is None
    assert fit_q.fit([(2, 10.0)]) is None

    # Weighted fit gives (2, 20.0) weight 10 vs (2, 40.0) weight 1 -> y(2) ~ 21.82
    unw = refit.fit_line([(1, 10.0), (2, 20.0), (2, 40.0)])
    wtd = refit.fit_line([(1, 10.0), (2, 20.0), (2, 40.0)], weights=[1, 10, 1])
    assert unw is not None and wtd is not None
    assert (wtd[0] + 2 * wtd[1]) < (unw[0] + 2 * unw[1]) - 5.0

    # Live PATCH 46 uses MAX_NON_TERMINAL_CYCLES=3, THINK_CYCLES_BEFORE_DECIDE=0.
    assert Agent.MAX_NON_TERMINAL_CYCLES == 3
    assert getattr(Agent, "THINK_CYCLES_BEFORE_DECIDE", 0) == 0
    assert not harness.Plan.attempt_succeeds(harness.Behave(thinks=2, verdicts=("warn", "promote")))
    assert harness.Plan.attempt_succeeds(harness.Behave(thinks=1, verdicts=("warn", "promote")))
    assert harness.Plan.attempt_succeeds(harness.Behave(thinks=0, verdicts=("warn", "warn", "promote")))

    rec = formula.recommended("full")
    assert rec["task_cap"] == 4.0
    assert rec["sigma"] == 10.25
    assert mc.F("full", "p75fit")["sigma"] == 10.25


# ---------------------------------------------------------------------------
# F3, F7: Non-latent probes
# ---------------------------------------------------------------------------

def test_f3_probe4_serving_prefill_v2_guard_closure_tokens_and_p3_fields(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PROBES_DIR))
    p4 = importlib.import_module("probe4_serving")

    tok = _FakeChatTok()

    class _FakeProbeModel:
        device = torch.device("cpu")

        def __init__(self, reply=" accept. Good.<|im_end|>"):
            self.reply = reply
            self.calls = []
            self.call_idx = 0

        def generate(self, input_ids=None, attention_mask=None, **kw):
            self.calls.append((input_ids.clone(), dict(kw)))
            rep = self.reply[self.call_idx] if isinstance(self.reply, list) else self.reply
            self.call_idx += 1
            rep_ids = tok(rep, add_special_tokens=False)["input_ids"]
            return torch.cat([input_ids, torch.tensor([rep_ids], dtype=torch.long)], dim=1)

    # Guard against HIVE_SERVING=v2.
    monkeypatch.setenv("HIVE_SERVING", "v2")
    s_v2 = p4.Serving(_FakeProbeModel(), tok, p4.Cond("chat", adapter=True, penalties=False))
    raw_ids = tok("Hello", return_tensors="pt").input_ids
    with pytest.raises(RuntimeError, match="HIVE_SERVING=legacy"):
        s_v2.generate(input_ids=raw_ids)

    # Chat mode strips VERDICT: prefill from user turn and places it in assistant turn once.
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    m = _FakeProbeModel()
    s = p4.Serving(m, tok, p4.Cond("chat", adapter=True, penalties=False), prefill="VERDICT:")
    prompt_ids = tok("Critique output.\nVERDICT:", return_tensors="pt").input_ids
    out = s.generate(input_ids=prompt_ids, max_new_tokens=50)
    sent_ids = m.calls[0][0][0].tolist()
    sent_text = tok.decode(sent_ids, skip_special_tokens=False)
    assert sent_text.count("VERDICT:") == 1
    assert sent_text.endswith("<think>\n\n</think>\n\nVERDICT:")
    assert m.calls[0][1]["eos_token_id"] == sorted(s.stop_ids)
    assert out[0, :prompt_ids.shape[1]].tolist() == prompt_ids[0].tolist()

    # chat_once passes eos_token_id and includes out2 closure tokens in new_tokens.
    m_think = _FakeProbeModel(reply=["thinking without closing", "final 42<|im_end|>"])
    res = p4.chat_once(m_think, tok, "Compute x", thinking=True, max_new_tokens=5, adapter=True)
    assert res["capped"] is True
    assert res["closure_tokens"] > 0
    assert res["new_tokens"] > len(tok("thinking without closing", add_special_tokens=False)["input_ids"])
    assert all("eos_token_id" in kw for _, kw in m_think.calls)

    # bench_prompt matches bench_runner.colony_text.
    item = {
        "id": "T1-01",
        "text": 'Pick one. Return a JSON object with id "T1-01" and keys {"answer": "str"}.',
        "choices": {"B": "Beta.", "A": "Alpha."},
    }
    assert p4.bench_prompt(item) == (
        "Pick one.\n\nOptions: A) Alpha; B) Beta. Answer with the letter of the correct option."
    )

    # run_judge forwards P3 fields (built_on, labelled_estimates, tool_output, tool_code).
    seen_kwargs = []
    import judge as judge_mod

    class _RecordingJudge:
        VERDICT_PREFILL = judge_mod.Judge.VERDICT_PREFILL

        def __init__(self, llm_call_fn=None):
            self.llm_call_fn = llm_call_fn

        def deep_critique(self, output, task, **kw):
            seen_kwargs.append((output, task, kw))
            return {"verdict": "accept", "reasoning": "ok"}

    monkeypatch.setattr(judge_mod, "Judge", _RecordingJudge)
    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(build_llm_call_fn=lambda mod, tk: (lambda p: " accept")))
    p3_case = [dict(
        id="p3-sample",
        expect="accept",
        task="P3 task",
        output="0.3",
        built_on=["child a"],
        labelled_estimates=["10"],
        tool_output="0.3",
        tool_code="print(0.3)",
    )]
    rows = p4.run_judge(_FakeProbeModel(), tok, str(tmp_path), conds=[(p4.Cond("chat", True, False), 1)], cases=p3_case)
    assert len(rows) == 1
    assert seen_kwargs[0][2]["project_goal"] is None
    assert seen_kwargs[0][2]["built_on"] == ["child a"]
    assert seen_kwargs[0][2]["labelled_estimates"] == ["10"]
    assert seen_kwargs[0][2]["tool_output"] == "0.3"
    assert seen_kwargs[0][2]["tool_code"] == "print(0.3)"


def test_f7_probe1_probe2_probe3_fixes(monkeypatch):
    monkeypatch.syspath_prepend(str(PROBES_DIR))
    p1 = importlib.import_module("probe1_vram_census")
    compat = importlib.import_module("_cache_compat")
    # Remove any prior _cache_compat conflict check and ensure probe3 imports cleanly
    p3 = importlib.import_module("probe3_cache_splice")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i=0: 100 * (i + 1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda i=0: 250 * (i + 1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i=0: (1000 * (i + 1), 2000 * (i + 1)))

    assert p1._allocated() == 300
    assert p1._max_allocated() == 750
    assert p1._free_total() == (3000, 6000)

    # _cache_compat.keep_sink_and_last keeps exact sink + tail tokens.
    k = torch.arange(10, dtype=torch.float32).view(1, 1, 10, 1).expand(1, 2, 10, 4).clone()
    v = k + 100.0
    cache = compat.build_cache([(k, v)])
    sliced = compat.keep_sink_and_last(cache, last_n=3, sink=2)
    assert compat.cache_len(sliced) == 5
    sk, _ = compat.cache_layers(sliced)[0]
    assert sk[0, 0, :, 0].tolist() == [0.0, 1.0, 7.0, 8.0, 9.0]

    # When cache <= sink + last_n, returns full clone without dropping tokens.
    small = compat.build_cache([(k[:, :, :4, :], v[:, :, :4, :])])
    kept = compat.keep_sink_and_last(small, last_n=3, sink=2)
    assert compat.cache_len(kept) == 4

    p2_src = (PROBES_DIR / "probe2_think_decide_bridge.py").read_text(encoding="utf-8")
    assert "bridge_cache = crop_cache(bridge_cache, mark + instr_ids.shape[1])" in p2_src

    p3_src = (PROBES_DIR / "probe3_cache_splice.py").read_text(encoding="utf-8")
    assert "sliced = keep_sink_and_last(a_cache, n, sink=args.sink_tokens)" in p3_src
    assert "start_pos=p" in p3_src
    assert hasattr(p3, "keep_sink_and_last")


# ---------------------------------------------------------------------------
# F4, F5, F8: LaTeX papers, docs & repo config
# ---------------------------------------------------------------------------

def test_f4_f5_f8_papers_docs_and_repo_config():
    preprint = (ROOT / "paper" / "hive_preprint.tex").read_text(encoding="utf-8")
    assert r"R_{\Theta,\,i-j}" in preprint
    assert r"R_{\Theta,\,i-(P+t)}" in preprint
    assert r"I_t = \{0,\dots,P+t\}" in preprint
    assert r"R_{\Theta,\,j-i}" not in preprint
    assert r"R_{\Theta,\,(P+t)-i}" not in preprint
    assert r"\{0,\dots,P-1\} \cup \{0,\dots,t\}" not in preprint
    assert "(decomposer 64, executor 128, verifier 64 tokens)" in preprint

    overview = (ROOT / "paper" / "hive_overview.tex").read_text(encoding="utf-8")
    assert "19 runtime modules" in overview
    assert "Previous blockers" in overview
    assert "name 'Orchestrator'" not in overview

    think_first = (ROOT / "THINK_FIRST.md").read_text(encoding="utf-8")
    assert "THINK_N=1" in think_first
    assert "settles the item directly" in think_first
    assert "An uncapped numeric/letter answer goes to the\n  colony with its plan" not in think_first

    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "safetensors" in reqs

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert gitignore.endswith("\n")
    assert "SCAN_REPORT.md" in gitignore

    nb = json.loads((ROOT / "probes" / "probe4_kaggle.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "except (ImportError, AttributeError):" in nb_src


# ---------------------------------------------------------------------------
# G6: Production surface coverage
# ---------------------------------------------------------------------------

def test_g6_serving_training_pair_and_hashes(monkeypatch, tmp_path):
    import serving

    tok = _FakeChatTok()
    pair = serving.encode_training_pair(tok, "Solve 1+1", "ACTION: REPORT\nPAYLOAD: 2", max_length=256)
    prompt_len = len(serving.render(tok, "Solve 1+1"))
    assert pair["labels"][:prompt_len] == [-100] * prompt_len
    assert pair["labels"][-1] == -100  # trailing newline after <|im_end|>
    assert tok.convert_tokens_to_ids("<|im_end|>") in pair["labels"][prompt_len:-1]

    with pytest.raises(ValueError):
        serving.encode_training_pair(tok, "Solve 1+1", "\nACTION: REPORT", max_length=256)
    with pytest.raises(ValueError):
        serving.encode_training_pair(tok, "Solve 1+1", "<think>hi</think>ACTION: REPORT", max_length=256)
    with pytest.raises(ValueError, match="exceeds max_length"):
        serving.encode_training_pair(tok, "Solve 1+1", "ACTION: REPORT", max_length=10)

    h1 = serving.prompt_builder_hash()
    assert re.fullmatch(r"[0-9a-f]{12}", h1)

    # Comments and docstrings do not affect prompt_builder_hash.
    src_a = 'def f():\n    """doc A"""\n    # comment A\n    return "hi"\n'
    src_b = 'def f():\n    """doc B completely different"""\n    # comment B\n    return "hi"\n'
    assert serving._extract_prompt_ast(src_a, funcs=("f",)) == serving._extract_prompt_ast(src_b, funcs=("f",))

    assert serving.chat_template_sha256(SimpleNamespace(chat_template="abc")) != ""
    assert serving.chat_template_sha256(SimpleNamespace(chat_template={"default": "abc"})) == (
        serving.chat_template_sha256(SimpleNamespace(chat_template="abc"))
    )


def test_g6_colony_gates_cli_subcommands(monkeypatch, tmp_path, capsys):
    import colony_gates as cg

    def fake_grade(responses):
        return {r["id"]: (1.0 if "good" in str(r.get("answer")) else 0.0) for r in responses}

    monkeypatch.setattr(cg, "grade", fake_grade)

    arm1 = tmp_path / "arm1"
    arm2 = tmp_path / "arm2"
    base1 = tmp_path / "base1"
    for d in (arm1, arm2, base1):
        d.mkdir()

    # Create 40 IDs for G4 completeness and first 20 for G6.
    ids40 = [f"T{(i % 4) + 1}-{i:02d}" for i in range(40)]
    ids20 = ids40[:20]

    def write_jsonl(path, rows):
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    write_jsonl(arm1 / "answers.jsonl", [{"id": i, "answer": "good"} for i in ids40])
    write_jsonl(arm2 / "answers.jsonl", [{"id": i, "answer": "bad" if i == ids40[0] else "good"} for i in ids40])
    write_jsonl(base1 / "answers.jsonl", [{"id": i, "answer": "bad"} for i in ids40])
    write_jsonl(arm1 / "summary.jsonl", [
        {"id": i, "status": "ok", "seconds": 60.0, "root_children": ["executor"],
         "tier3_accept": 1, "tier3_reject": 0, "abandoned": 0,
         "resolved_by": "colony" if idx == 0 else "thinker",
         "fallback_answer": "bad", "thinker_seconds": 10.0, "thinker_n": 1}
        for idx, i in enumerate(ids40)
    ])
    write_jsonl(arm2 / "summary.jsonl", [{"id": i, "status": "ok", "seconds": 60.0} for i in ids40])
    write_jsonl(base1 / "summary.jsonl", [{"id": i, "status": "error", "seconds": 10.0} for i in ids40])

    means = cg.per_item_mean([str(arm1), str(arm2)])
    assert means[ids40[0]] == 0.5
    assert means[ids40[1]] == 1.0

    # cmd_time handles empty and populated summary.jsonl cleanly.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    write_jsonl(empty_dir / "summary.jsonl", [])
    cg.main(["time", str(empty_dir), str(arm1)])
    out = capsys.readouterr().out
    assert "0 items (empty summary.jsonl)" in out
    assert "settled by the" in out

    # cmd_g4 reports PASS cleanly.
    cg.main(["g4", "--arm", str(arm1), "--base", str(base1)])
    assert "G4 lower bound >= -3 items: PASS" in capsys.readouterr().out

    # cmd_g5 checks all 4 school canary parts.
    g5_dir = tmp_path / "g5"
    g5_dir.mkdir()
    write_jsonl(g5_dir / "answers.jsonl", [{
        "id": "school",
        "answer": "Take the bus (40,000 vs 45,000 train). Meals: 12,000/day. Split into 5 groups of 9 with a teacher. Doctor if a student is sick.",
    }])
    cg.main(["g5", str(g5_dir)])
    assert "1 runs with all four parts" in capsys.readouterr().out

    # cmd_g6 with 20 items & baseline.
    g6_arm = tmp_path / "g6_arm"
    g6_base = tmp_path / "g6_base.jsonl"
    g6_arm.mkdir()
    write_jsonl(g6_arm / "answers.jsonl", [{"id": i, "answer": "good", "unit": ""} for i in ids20])
    write_jsonl(g6_arm / "summary.jsonl", [
        {"id": i, "status": "ok", "resolved_by": "colony" if idx < 5 else "thinker",
         "fallback_answer": "bad", "thinker_answers": ["bad"], "thinker_capped": [False], "plan_source": "uncapped"}
        for idx, i in enumerate(ids20)
    ])
    write_jsonl(g6_base, [{"id": i, "answer": "bad"} for i in ids20])
    cg.main(["g6", "--arm", str(g6_arm), "--baseline", str(g6_base)])
    assert "G6 colony >= single call: PASS" in capsys.readouterr().out

    # cmd_judge handles reasoning=None cleanly.
    jdir = tmp_path / "judge"
    jdir.mkdir()
    write_jsonl(jdir / "judge.jsonl", [
        {"case": "c1", "expect": "accept", "verdict": "accept", "reasoning": None},
        {"case": "c2", "expect": "reject", "verdict": "accept", "reasoning": "wrong"},
    ])
    cg.main(["judge", str(jdir)])
    assert "1/2 judge cases ruled as expected" in capsys.readouterr().out


def test_g6_problem_phaser_e2e():
    from problem_phaser import Problem_Phaser

    tok = _FakeChatTok()

    def _reply_for(prompt_text):
        if "core, essential objective" in prompt_text or "intent-extraction expert" in prompt_text:
            return "Plan a 3-day trip for 45 students and 5 teachers within 180,000 rupees keeping meals under 15,000 rupees."
        if "context-extraction expert" in prompt_text:
            return "45 students and 5 teachers travel for 3 days with a 180,000 rupee total budget."
        if "constraints-extraction engine" in prompt_text:
            return "- Stay within 180,000 rupees budget.\n- Keep meals under 15,000 rupees per day."
        return "Finance & Quantitative Analysis > Budgeting (Focus: cost optimization)"

    class _FakePhaserModel:
        def parameters(self):
            return iter([SimpleNamespace(device=torch.device("cpu"))])

        def generate(self, input_ids=None, **_):
            rep = _reply_for(tok.decode(input_ids[0].tolist(), skip_special_tokens=False))
            rep_ids = tok(rep, add_special_tokens=False)["input_ids"]
            return torch.cat([input_ids, torch.tensor([rep_ids], dtype=torch.long)], dim=1)

    embedder = SimpleNamespace(
        get_sentence_embedding_dimension=lambda: 4,
        encode=lambda text, **_kw: np.array([1.0, 0.2, 0.0, 0.0], dtype="float32"),
    )
    phaser = Problem_Phaser(_FakePhaserModel(), tok, embed_model=embedder)
    spec = phaser.parse_problem(
        "45 students and 5 teachers go on a 3-day trip with 180,000 rupees. Meals must stay under 15,000 rupees per day."
    )
    spec = phaser.estimate_complexity(spec)
    assert "180,000" in spec["goal"]
    assert spec["supplies_data"] is True
    assert len(spec["requirement"]) >= 1
    assert spec["colony_tier"] in {"S", "M", "L", "XL"}
    assert 100 <= spec["colony_budget"] <= 3000


def test_g6_orchestrator_deadlock_executor_root_and_second_batch_k(monkeypatch):
    from agent_node import Agent
    from colony_state import AgentNode, ColonyState
    from event_queue import Messenger
    from orchestrator import Orchestrator
    from task_graph import TaskGraph, TaskNode
    from tests._helpers import NullMemoryStore

    # 1) handle_deadlock recovers: unassigned ready task -> stuck agent -> unstuck parent.
    colony = ColonyState(initial_budget=1000, goal_embedding=None)
    orch = Orchestrator(colony, TaskGraph(), Messenger(), memory_store=NullMemoryStore())
    orch.root_task_id = "t-root"
    orch.task_graph.add_task(TaskNode(task_id="t-root", description="root", agent_id="p", status=1))
    orch.colony.register_agent(AgentNode(agent_id="p", role="decomposer", status="running",
                                         parent_id=None, task="root", task_id="t-root"))
    parent_live = Agent(None, None, orch.messenger, orch.colony.get_agent("p"))
    parent_live.awaiting = "children"
    orch.live_agents["p"] = parent_live

    # Branch B: awaiting parent with 0 open children is unstuck by handle_deadlock.
    orch.handle_deadlock()
    assert parent_live.awaiting is None

    # Branch D: permanently blocked pending task is abandoned when no agents are active.
    orch.task_graph.tasks["t-root"].agent_id = None
    orch.task_graph.add_task(TaskNode(task_id="t-missing-dep", description="missing dep", status=3))
    orch.task_graph.add_task(TaskNode(task_id="t-blocked", description="blocked work",
                                      status=0, parent_task_id="t-root", dependencies=["t-missing-dep"]))
    orch.task_graph.tasks["t-blocked"].in_degree = 1
    orch.handle_deadlock()
    assert orch.task_graph.tasks["t-blocked"].status == 3
    assert "unsatisfied dependencies" in orch.task_graph.tasks["t-blocked"].result
    orch.task_graph.tasks["t-root"].agent_id = "p"

    # Branch C: silent/stuck running agent gets failure_request pushed.
    orch.task_graph.add_task(TaskNode(task_id="t-stuck", description="stuck", agent_id="a-stuck", status=1))
    stuck_node = AgentNode(agent_id="a-stuck", role="executor", status="running",
                           parent_id="p", task="stuck", task_id="t-stuck")
    orch.tick_count = 50
    stuck_node.last_active = 1
    orch.colony.register_agent(stuck_node)
    orch.handle_deadlock()
    events = orch.messenger.drain()
    assert any(e.type == "failure_request" and e.from_agent == "a-stuck" for e in events)

    # 2) root_role="executor" admission at tight vs insufficient budget.
    class _StubPhaser:
        def __init__(self, b):
            self.b = b

        def parse_problem(self, raw):
            return {"raw_text": raw, "goal": raw, "goal_vector": None, "requirement": [],
                    "domain": "General Discourse", "colony_budget": self.b}

        def estimate_complexity(self, spec):
            return spec

    ok_orch = Orchestrator(ColonyState(100, None), TaskGraph(), Messenger(),
                           phaser=_StubPhaser(int(orch.ADMISSION_FLOOR + orch.RESERVE_EXECUTOR)),
                           memory_store=NullMemoryStore(), root_role="executor")
    ok_orch.initialize_colony("Find 2+2")
    assert ok_orch._reservation("root_task_0").kind == "executor"
    assert "root_task_0" not in ok_orch.abandoned_tasks

    bad_orch = Orchestrator(ColonyState(100, None), TaskGraph(), Messenger(),
                            phaser=_StubPhaser(int(orch.ADMISSION_FLOOR + orch.RESERVE_EXECUTOR - 1)),
                            memory_store=NullMemoryStore(), root_role="executor")
    bad_orch.initialize_colony("Find 2+2")
    assert "root_task_0" in bad_orch.abandoned_tasks
    assert bad_orch.abandon_reasons["root_task_0"] == "admission"

    # 3) Second-batch _admit_spawn_batch accumulates res.k = base_k + k and updates k_peak.
    batch_orch = Orchestrator(ColonyState(1000, None), TaskGraph(), Messenger(),
                              memory_store=NullMemoryStore())
    batch_orch.root_task_id = "t-root"
    batch_orch.task_graph.add_task(TaskNode(task_id="t-root", description="root", status=1))
    assert batch_orch._admit_spawn_batch("t-root", ["executor"]) == 1
    assert (batch_orch._reservation("t-root").k, batch_orch._reservation("t-root").spawned) == (1, True)
    assert batch_orch._admit_spawn_batch("t-root", ["executor", "executor"]) == 2
    assert batch_orch._reservation("t-root").k == 3


def test_g6_tools_run_code_fs_and_process_gates(tmp_path):
    from tools import ToolRegistry, SAFE_READ_ROOT

    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    # 1) CWD read & write succeeds inside ephemeral sandbox dir.
    ok = ToolRegistry.run_code(
        'open("local.txt", "w").write("hello_cwd")\n'
        'print(open("local.txt").read())\n'
    )
    assert ok["status"] == "success" and "hello_cwd" in ok["data"]

    # 2) Outside host file read is blocked.
    rd = ToolRegistry.run_code(f'print(open({str(outside_file)!r}).read())\n')
    assert rd["status"] == "error" and "PermissionError" in rd["message"]

    # 3) os.remove is blocked.
    rm = ToolRegistry.run_code(f'import os; os.remove({str(outside_file)!r})\n')
    assert rm["status"] == "error" and "PermissionError" in rm["message"]
    assert outside_file.exists()

    # 4) Subprocess spawn (Popen / os.system) is blocked.
    sp = ToolRegistry.run_code('import subprocess; subprocess.Popen(["python", "-V"])\n')
    assert sp["status"] == "error" and "PermissionError" in sp["message"]

    # 5) Symlink read escape is refused by safe_read_file (when OS permits symlinks)
    #    and path-traversal outside SAFE_READ_ROOT is always refused.
    esc = ToolRegistry.safe_read_file(str(outside_file))
    assert esc["status"] == "error"
    link_path = Path(SAFE_READ_ROOT) / "_phase6_symlink_probe.txt"
    try:
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(outside_file, link_path)
    except OSError:
        pass
    else:
        try:
            res = ToolRegistry.safe_read_file(str(link_path))
            assert res["status"] == "error"
        finally:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()


def _fake_faiss_module():
    class _FakeFlatIP:
        def __init__(self, d):
            self.d = d

    class _FakeIndexIDMap:
        def __init__(self, inner):
            self.d = inner.d
            self._rows = []  # [(id, list[float])]

        @property
        def ntotal(self):
            return len(self._rows)

        @property
        def id_map(self):
            return [r[0] for r in self._rows]

        def add_with_ids(self, vecs, ids):
            for v, i in zip(vecs, ids):
                self._rows.append((int(i), np.asarray(v, dtype="float32").tolist()))

        def search(self, query, k):
            q = np.asarray(query, dtype="float32").ravel()
            scored = [(float(np.dot(q, np.asarray(v, dtype="float32"))), rid) for rid, v in self._rows]
            scored.sort(key=lambda x: -x[0])
            top = scored[:k]
            return (np.array([[s for s, _ in top]], dtype="float32"),
                    np.array([[i for _, i in top]], dtype="int64"))

    def write_index(idx, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"d": idx.d, "rows": idx._rows}, f)

    def read_index(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        idx = _FakeIndexIDMap(_FakeFlatIP(raw["d"]))
        idx._rows = [(int(i), v) for i, v in raw["rows"]]
        return idx

    return SimpleNamespace(
        IndexFlatIP=_FakeFlatIP,
        IndexIDMap=_FakeIndexIDMap,
        write_index=write_index,
        read_index=read_index,
        vector_to_array=lambda id_map: np.array(id_map, dtype="int64"),
    )


def test_g6_memory_state_atomic_persistence_and_main_helpers(monkeypatch, tmp_path):
    fake_faiss = _fake_faiss_module()
    fake_st = SimpleNamespace(SentenceTransformer=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=object))

    monkeypatch.delitem(sys.modules, "memory_state", raising=False)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    memory_state = importlib.import_module("memory_state")
    main = importlib.import_module("main")
    try:
        embedder = SimpleNamespace(encode=lambda text, normalize_embeddings=True: np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"))
        prefix = str(tmp_path / "ghosts")

        store1 = memory_state.MemoryStore(ghost_persist_path=prefix, embedding_dim=4, embed_model=embedder)
        gid = store1.write("ghost", "failed calc", {"role": "executor", "fail_reason": "div zero"})
        assert gid == 0
        assert (tmp_path / "ghosts.faiss").exists()
        assert (tmp_path / "ghosts.json").exists()

        store2 = memory_state.MemoryStore(ghost_persist_path=prefix, embedding_dim=4, embed_model=embedder)
        hits = store2.query_ghosts("failed calc", top_k=1)
        assert len(hits) == 1 and hits[0]["metadata"]["fail_reason"] == "div zero"
        assert store2._ghost_next_id == 1

        (tmp_path / "ghosts.json").write_text("{corrupt_json", encoding="utf-8")
        store3 = memory_state.MemoryStore(ghost_persist_path=prefix, embedding_dim=4, embed_model=embedder)
        assert store3.query_ghosts("failed calc") == []

        monkeypatch.setenv("HIVE_BUDGET_OVERRIDE", "750")
        assert main._budget_override_from_env() == 750
        monkeypatch.setenv("HIVE_BUDGET_OVERRIDE", "-10")
        assert main._budget_override_from_env() is None

        monkeypatch.setenv("HIVE_SEED", "42")
        assert main._seed_everything() == (42, "from HIVE_SEED")
        monkeypatch.delenv("HIVE_SEED", raising=False)
        seed, src = main._seed_everything()
        assert isinstance(seed, int) and src == "fresh"

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "serving.json").write_text(json.dumps({
            "HIVE_SERVING": "v2",
            "base_revision": "other_rev",
            "chat_template_sha256": "deadbeef",
            "prompt_builder_hash": "000000000000",
        }), encoding="utf-8")
        monkeypatch.delenv("HIVE_SERVING", raising=False)
        buf = []
        monkeypatch.setattr("builtins.print", lambda *a, **k: buf.append(" ".join(str(x) for x in a)))
        main._check_serving_profile(str(adapter_dir), _FakeChatTok(), base_revision="pin_rev")
        joined = "\n".join(buf)
        assert "adapter was trained for HIVE_SERVING=v2" in joined
        assert "adapter base revision other_rev != pin_rev" in joined
        assert "chat template differs" in joined
        assert "prompt-builder files hash" in joined
    finally:
        monkeypatch.delitem(sys.modules, "memory_state", raising=False)
        monkeypatch.delitem(sys.modules, "main", raising=False)
