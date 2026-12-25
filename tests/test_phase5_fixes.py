"""Phase 5 regression tests (AUDIT_REPORT.md items D1-D13)."""
import json
import os
import random
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FT2 = os.path.join(ROOT, "fine_tune_v2")
for p in (ROOT, FT2):
    if p not in sys.path:
        sys.path.insert(0, p)

DEV_PATH = os.path.join(FT2, "data", "dev.jsonl")
TRAIN_PATH = os.path.join(FT2, "data", "train.jsonl")
LOCKED_PATH = os.path.join(FT2, "locked", "locked.jsonl")


def _tok():
    import build as B
    try:
        return B.load_tokenizer()
    except Exception as e:
        pytest.skip(f"needs local/cached Qwen3 tokenizer: {e}")


# --------------------------------------------------------------------------- D1

def test_d1_u3_activates_final_only_die_menu():
    import families_multi as FM
    import gold as G
    import render as R
    import validate as V

    rng = random.Random(123)
    m = FM.office_move(rng, 0)
    u3s = [c for c in G.multi_rows(m, "office_move-0000", rng) if c.cls == "U3"]
    assert u3s
    for c in u3s:
        assert c.state.spawn_closed or c.state.non_terminal_cycles >= 3
        prompt = R.render(c.state)
        assert "[NOTHING TO REPORT" in prompt
        assert "\n- SPAWN" not in prompt
        assert "\n- REPORT" not in prompt
        assert V.v1_u3_menu("U3", prompt) is None

    assert V.v1_u3_menu("U3", "Available actions:\n- SPAWN\n- REPORT\n- DIE") is not None


# --------------------------------------------------------------------------- D2

def test_d2_answer_figures_preserves_repeated_final_value():
    import score_eval as S

    text = "The dose is 90 x 20 = 1800 mg; capped at 1000 mg, 1000 / 50 = 20 mL."
    vals = S._ordered_figure_values(text)
    assert vals[-1] == 20.0
    figs = S.answer_figures(text)
    assert figs[-1] == 20.0
    assert S.answer_ok(text, "value", 20.0)


# --------------------------------------------------------------------------- D3

def test_d3_spawn_check_bipartite_edges_nesting_and_fifo():
    import score_eval as S

    gold = {
        "subtasks": [
            {"label": "a", "role": "executor", "task": "Calculate cost for 12 chairs", "dependencies": []},
            {"label": "b", "role": "decomposer", "task": "Plan 3 rooms and schedule", "dependencies": []},
            {"label": "c", "role": "executor", "task": "Verify total cost across rooms", "dependencies": ["a", "b"]},
            {"label": "d", "role": "executor", "task": "Write final summary note", "dependencies": ["c"]},
        ]
    }
    # Verbose descriptive wording + reordered/renamed labels still passes asymmetric recall
    # while keeping exact dependency edges and FIFO topological order (len=4 > 3).
    good_verbose = {
        "subtasks": [
            {"label": "p1", "role": "executor",
             "task": "Carefully calculate the exact total cost for all 12 chairs from the request",
             "dependencies": []},
            {"label": "p2", "role": "decomposer",
             "task": "Plan the 3 rooms and the complete schedule step by step",
             "dependencies": []},
            {"label": "p3", "role": "executor",
             "task": "Verify total cost across the rooms once both are ready",
             "dependencies": ["p1", "p2"]},
            {"label": "p4", "role": "executor",
             "task": "Write the final summary note for the user",
             "dependencies": ["p3"]},
        ]
    }
    gv, cov, nest, deps, why = S.spawn_check(good_verbose, gold, generation=0)
    assert (gv, cov, nest, deps, why) == (True, True, True, True, None)

    # Swapped decomposer role (same count = 1, wrong subtask identity) -> nesting_ok False!
    swapped_role = {"subtasks": [dict(s) for s in good_verbose["subtasks"]]}
    swapped_role["subtasks"][0]["role"] = "decomposer"
    swapped_role["subtasks"][1]["role"] = "executor"
    gv, cov, nest, deps, _ = S.spawn_check(swapped_role, gold, generation=0)
    assert gv and cov and not nest

    # Missing R2 dependencies -> deps_ok False!
    flat = {"subtasks": [dict(s, dependencies=[]) for s in good_verbose["subtasks"]]}
    gv, cov, nest, deps, _ = S.spawn_check(flat, gold, generation=0)
    assert gv and cov and nest and not deps

    # Valid edges but non-FIFO order when len > 3 -> deps_ok False!
    non_fifo = {"subtasks": [good_verbose["subtasks"][2], good_verbose["subtasks"][0],
                             good_verbose["subtasks"][1], good_verbose["subtasks"][3]]}
    gv, cov, nest, deps, _ = S.spawn_check(non_fifo, gold, generation=0)
    assert gv and cov and nest and not deps


# --------------------------------------------------------------------------- D4

def test_d4_disjoint_e1_e2_deterministic_render_and_canonical_dedup():
    import build as B
    import families_single as FS
    import gold as G
    import render as R

    for fam in ("resistor_divider", "dose_calc"):
        for idx in (0, 1, 2, 3):
            rng = random.Random(f"v2-{fam}-{idx}")
            sc = FS.FAMILIES[fam](rng, idx)
            cands = G.single_rows(sc, f"{fam}-{idx:04d}", rng)
            classes = {c.cls for c in cands}
            if idx % 2 == 0:
                assert "E1" in classes and "E2" not in classes
            else:
                assert "E2" in classes and "E1" not in classes

    st1 = R.State(role="executor", generation=1, request="Q", task="T")
    st2 = R.State(role="executor", generation=1, request="Q", task="T")
    assert R.render(st1) == R.render(st2)
    assert B.canonical_prompt("You are...\nYour Agent ID: agent_12ab34cd\nYour Role: executor") == \
        B.canonical_prompt("You are...\nYour Agent ID: agent_deadbeef\nYour Role: executor")


# --------------------------------------------------------------------------- D5

def test_d5_e8_interleaved_tool_count_and_distinct_attempts():
    import families_single as FS
    import gold as G
    import render as R

    rng = random.Random("v2-resistor_divider-0")
    sc = FS.resistor_divider(rng, 0)
    cands = G.single_rows(sc, "resistor_divider-0000", rng)
    budget = next(c for c in cands if c.cls == "E8" and c.meta.get("variant") == "budget")
    circuit = next(c for c in cands if c.cls == "E8" and c.meta.get("variant") == "circuit_open")

    assert len(set(budget.state.earlier_choices)) == 4
    assert len(set(circuit.state.earlier_choices)) == 3
    agent = R.build_agent(budget.state)
    tp = agent.thought_process
    c0 = tp.index("[earlier choice: TOOL]")
    t0 = tp.index("[TOOL RESULT - run_code]:")
    c_last = tp.rindex("[earlier choice: TOOL]")
    t_last = tp.rindex("[TOOL RESULT - run_code]:")
    assert c0 < t0 < c_last < t_last
    prompt = R.render(budget.state)
    assert "[VERDICT FROM REVIEWER" in prompt
    assert "Tool limit reached." in prompt


# --------------------------------------------------------------------------- D6

def test_d6_verify_math_scores_answer_correct():
    import families_single as FS
    import gold as G
    import render as R
    import score_eval as S

    tok = _tok()
    rng = random.Random("v2-resistor_divider-3")
    sc = FS.resistor_divider(rng, 3)
    cands = G.single_rows(sc, "resistor_divider-0003", rng)
    e2 = next(c for c in cands if c.cls == "E2")
    row = {
        "id": "test-vm-e2",
        "class": "E2",
        "family": "resistor_divider",
        "role": "executor",
        "generation": 1,
        "domain": sc.domain,
        "scenario_id": "resistor_divider-0003",
        "prompt": R.render(e2.state),
        "response": e2.response,
    }
    rec = S.score_row(row, {"id": row["id"], "text": e2.response, "eos": True, "n_new": 40}, tok)
    assert rec["valid"] and rec["action_ok"] and rec["answer_correct"] and rec["row_correct"]

    # Also test verify_math on E4 estimate_first_step_ok.
    e4_row = {
        "id": "test-vm-e4",
        "class": "E4",
        "family": "conference_logistics",
        "role": "executor",
        "generation": 1,
        "domain": "Finance & Quantitative Analysis",
        "scenario_id": "conference_logistics-0000",
        "prompt": "Estimate total",
        "response": 'ACTION: TOOL\nPAYLOAD: {"tool_name": "run_code", "args": {"code_string": "def show(x):\\n    print(x)\\nattendees = 120\\nspeakers = 6\\ncups = 2\\nshow((attendees + speakers) * cups * 100)"}}',
    }
    vm_pl = {"tool_name": "verify_math", "args": {"expression": "(120 + 6) * 2 * 95", "mode": "computational"}}
    assert S.estimate_first_step_ok(e4_row, "TOOL", vm_pl, arith_error=False)


# --------------------------------------------------------------------------- D7

def test_d7_explicit_multipart_answer_value():
    import families_multi as FM
    import gold as G
    import render as R
    import score_eval as S

    rng = random.Random("v2-event_terminal-0")
    ev = FM.event_terminal(rng, 0)
    decor = next(p for p in ev.parts if p.label == "decor")
    assert decor.answer_value is not None
    cands = G.multi_rows(ev, "event_terminal-0000", rng)
    decor_e1 = next(c for c in cands if c.cls == "E1" and "Decorations cost" in c.response)
    row = {
        "id": "test-d7-decor",
        "class": "E1",
        "family": "event_terminal",
        "role": "executor",
        "generation": 1,
        "domain": ev.domain,
        "scenario_id": "event_terminal-0000",
        "prompt": R.render(decor_e1.state),
        "response": decor_e1.response,
    }
    kind, key = S.answer_key(row)
    assert kind == "values" and key == [float(decor.answer_value[0])]


# --------------------------------------------------------------------------- D8

def test_d8_scorer_hardening():
    import families_single as FS
    import score_eval as S

    tok = _tok()
    fake_prompt = (
        'THE REQUEST (the person\'s own words):\n"Buy 3 items at 10 rupees each."\n'
        'Your Task: Find total cost.\n'
        '[EARLIER ATTEMPTS AT THIS TASK FAILED -- do not repeat these]\n'
        '- Ghost hall value 999 is invalid.\n'
        '[VERDICT FROM REVIEWER -- this is not your reasoning, it is a ruling on your last attempt]\n'
        'Rejected bogus 888.\n[END VERDICT]\n'
        '[YOUR PREVIOUS THOUGHTS (most recent) -- notes]\n'
        '...Earlier bogus 777 thought\n'
        '[TOOL RESULT - run_code]: SUCCESS: 30\n'
        '[END OF PREVIOUS THOUGHTS]\nAvailable actions:\n- REPORT'
    )
    src = S.prompt_sources(fake_prompt)
    assert "999" not in src and "888" not in src and "777" not in src
    assert "SUCCESS: 30" in src and "10" in src

    assert S.chosen_label("Option A is wrong because it ignores the hold. Therefore, the answer is B.") == "B"
    assert S.chosen_label("Neither A nor B fits; choose C.") == "C"

    # rollup_ok rejects echoing request numbers without derived child result.
    assert not S.rollup_ok("120 attendees and 6 speakers attended.", "Print 126 badges: 120 attendees + 6 speakers = 126.",
                           "120 attendees and 6 speakers come in 3 rooms.")
    assert S.rollup_ok("Print 126 badges.", "Print 126 badges: 120 attendees + 6 speakers = 126.",
                       "120 attendees and 6 speakers come in 3 rooms.")

    # Legal E9 rejects TOOL; arith_error fails row_correct.
    rng = random.Random("v2-compliance_choice-0")
    sc = FS.compliance_choice(rng, 0)
    legal_row = {
        "id": "test-legal-e9",
        "class": "E9",
        "family": "compliance_choice",
        "role": "executor",
        "generation": 1,
        "domain": sc.domain,
        "scenario_id": "compliance_choice-0000",
        "prompt": f'THE REQUEST:\n"{sc.request}"\nYour Task: {sc.request}\nAvailable actions:\n- REPORT\n- DIE\nYour next action:',
        "response": f"ACTION: REPORT\nPAYLOAD: The answer is {sc.answer}.",
    }
    rec_tool = S.score_row(legal_row, {
        "id": "test-legal-e9",
        "text": f'ACTION: TOOL\nPAYLOAD: {{"tool_name": "run_code", "args": {{"code_string": "print({sc.answer!r})"}}}}',
        "eos": True, "n_new": 20,
    }, tok)
    assert not rec_tool["action_ok"] and not rec_tool["row_correct"]

    # AST check ignores comment numbers in estimate_first_step_ok.
    e4_row = {
        "id": "e4", "class": "E4", "family": "conference_logistics", "role": "executor",
        "generation": 1, "domain": "Professional Communications",
        "scenario_id": "conference_logistics-0000", "prompt": "p",
        "response": 'ACTION: TOOL\nPAYLOAD: {"tool_name": "run_code", "args": {"code_string": "def show(x):\\n    print(x)\\nattendees = 120\\nspeakers = 6\\nshow((attendees + speakers) * 2 * 100)"}}',
    }
    comment_cheat = {"tool_name": "run_code", "args": {"code_string": "# attendees = 120, speakers = 6\nprint(500)"}}
    assert not S.estimate_first_step_ok(e4_row, "TOOL", comment_cheat, arith_error=False)


# --------------------------------------------------------------------------- D9

def test_d9_validation_fixes():
    import build as B
    import validate as V

    assert "E4" in B.ANSWER_CLASSES
    # v4_answer checks payload only with boundaries (A/C/D in header does not false-match).
    bad_choice = "ACTION: REPORT\nPAYLOAD: Option B is clearly better."
    assert V.v4_answer(bad_choice, "A") is not None
    assert V.v4_answer(bad_choice, "D") is not None
    assert V.v4_answer(bad_choice, "B") is None

    # v3_arithmetic supports unary negatives and parentheses safely.
    assert V.v3_arithmetic("Compute (-5 + 2) * 3 = -9.") is None
    assert V.v3_arithmetic("Compute (100 + 200) / 2 = 150.") is None
    assert V.v3_arithmetic("Compute (-5 + 2) * 3 = 9.") is not None


# --------------------------------------------------------------------------- D10

def test_d10_gamblers_ruin_and_event_terminal_u1():
    import families_multi as FM
    import families_single as FS
    import gold as G
    import validate as V

    for i in range(200):
        sc = FS.gamblers_ruin(random.Random(f"gr-{i}"), i)
        assert 2 * sc.figures["num"] != sc.figures["den"]

    tok = _tok()
    for i in range(20):
        rng = random.Random(f"v2-event_terminal-{i}")
        ev = FM.event_terminal(rng, i)
        u1 = next(c for c in G.multi_rows(ev, f"event_terminal-{i:04d}", rng) if c.cls == "U1")
        assert V.v6_lint(u1.state, u1.response, n_children=len(u1.state.children or [])) is None
        assert V.v7_lengths(u1.response, tok) is None


# --------------------------------------------------------------------------- D11

def test_d11_prompt_alignment_ast_hash_and_v1b_abandoned():
    import agent_node as an
    import render as R
    import serving
    import validate as V
    from colony_state import AgentNode, ColonyState
    from event_queue import Messenger
    from orchestrator import Orchestrator
    from task_graph import TaskGraph, TaskNode

    node = AgentNode(agent_id="a1", role="executor", status="running", parent_id="root",
                     task="Find X", task_id="t1", generation=1, request_text="Find X.")
    agent = an.Agent(tokeniser=None, model=None, message=Messenger(), node=node)
    ex_prompt = agent._build_prompt(["decomposer", "executor"], ["run_code"], [])
    assert "Give the answer itself first." not in ex_prompt
    assert "brief working before a computed answer" in ex_prompt

    # _refuse_root_replan returns False when an abandoned root child has no completed replacement.
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger())
    orch.spec = {"raw_text": "Part one. Part two.", "goal": "Part one and two."}
    orch._request_part_for = lambda desc, emb=None: desc
    orch.root_task_id = "t-root"
    root_node = AgentNode(agent_id="root", role="decomposer", status="waiting",
                          parent_id=None, task="Part one. Part two.", task_id="t-root", generation=0)
    orch.colony.register_agent(root_node)
    orch.live_agents["root"] = an.Agent(tokeniser=None, model=None, message=Messenger(), node=root_node)
    orch.task_graph.add_task(TaskNode(task_id="t1", description="Part one.", status=2, parent_task_id="t-root"))
    orch.task_graph.add_task(TaskNode(task_id="t2", description="Part two.", status=3, parent_task_id="t-root"))
    orch.abandoned_tasks.add("t2")
    # Force _all_parts_answered True to verify the abandoned-child guard explicitly.
    orch._all_parts_answered = lambda: ["Part one.", "Part two."]
    ev = type("Ev", (), {"from_agent": "root", "payload": {"parent_id": "root"}})()
    assert orch._refuse_root_replan(ev) is False

    # prompt_builder_hash ignores unrelated comments/functions in temp copy of repo.
    import shutil, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("agent_node.py", "orchestrator.py", "text_utils.py"):
            shutil.copy2(os.path.join(ROOT, f), os.path.join(tmp, f))
        h1 = serving.prompt_builder_hash(tmp)
        with open(os.path.join(tmp, "orchestrator.py"), "a", encoding="utf-8") as fh:
            fh.write("\n# unrelated comment\ndef unrelated_helper_xyz():\n    return 123\n")
        assert serving.prompt_builder_hash(tmp) == h1
        with open(os.path.join(tmp, "text_utils.py"), "a", encoding="utf-8") as fh:
            fh.write("\ndef record_decision_text(text):\n    return 'CHANGED'\n")
        assert serving.prompt_builder_hash(tmp) != h1
        # _request_part_str shapes prompts and must be tracked by prompt_builder_hash
        shutil.copy2(os.path.join(ROOT, "text_utils.py"), os.path.join(tmp, "text_utils.py"))
        with open(os.path.join(tmp, "agent_node.py"), encoding="utf-8") as fh:
            agent_src = fh.read()
        patched_agent = agent_src.replace("def _request_part_str(self)", "def _request_part_str(self) -> str", 1)
        with open(os.path.join(tmp, "agent_node.py"), "w", encoding="utf-8") as fh:
            fh.write(patched_agent)
        assert serving.prompt_builder_hash(tmp) != h1

    # v1b_spawn runs the real handler: a re-issue of a subtask that was given
    # up on starts nothing (H-7), so the U2 "-redo" gold no longer validates.
    state = R.State(
        role="decomposer", generation=0,
        request="Find A and write B.", task="Find A and write B.", has_spawned=True,
        children=[
            R.child_row("Find A.", "completed", "a", "A is 10."),
            R.child_row("Write B.", "abandoned", "b"),
        ],
    )
    assert V.v1b_spawn(state, 'ACTION: SPAWN\nPAYLOAD: {"subtasks": [{"label": "b-redo", "role": "executor", "task": "Write B.", "dependencies": []}]}') == (
        "V1b batch changed: 0 spawned + 0 queued != 1")


# --------------------------------------------------------------------------- D12

def test_d12_training_eval_ledger_and_gates(tmp_path):
    import families_single as FS
    import fine_tuning as FT
    import generate_eval as GE
    import score_eval as SE
    import text_utils as tu

    assert FT.checkpoint_key({"row_correct": 0.80, "payload_valid": 0.90, "dev_loss": 0.30}) > \
        FT.checkpoint_key({"row_correct": 0.70, "payload_valid": 1.00, "dev_loss": 0.10})
    assert os.path.basename(os.path.normpath("adapters\\v2.2-lora-s0\\")) == "v2.2-lora-s0"

    # Fixed batch invariance across resume filtering.
    items = [(f"r{i}", [1] * (10 + i)) for i in range(12)]
    b_all = GE.batches(items, 5000)
    done = {"r0", "r1", "r5"}
    pending = [b for b in b_all if any(rid not in done for rid, _ in b)]
    assert pending and all(b in b_all for b in pending)

    # ledger_replay non-negative + negative figure preservation.
    for i in range(200):
        sc = FS.ledger_replay(random.Random(f"lr-{i}"), i)
        assert sc.answer >= 0
    assert -500.0 in tu.figure_values("The difference is -500 rupees.")

    # gates handles empty overlap cleanly and None executor_stopped in summary.
    b, a = tmp_path / "b.jsonl", tmp_path / "a.jsonl"
    b.write_text(json.dumps({"id": "1", "class": "E1", "family": "f", "role": "decomposer",
                             "invented": False, "action": "SPAWN", "stopped": True, "valid": True,
                             "action_ok": True, "answer_correct": None, "arith_error": False,
                             "stopped_eos": True, "coverage_ok": True, "nesting_ok": True, "row_correct": True}) + "\n")
    a.write_text(json.dumps({"id": "2", "class": "E1", "family": "f", "role": "decomposer",
                             "invented": False, "action": "SPAWN", "stopped": True, "valid": True,
                             "action_ok": True, "answer_correct": None, "arith_error": False,
                             "stopped_eos": True, "coverage_ok": True, "nesting_ok": True, "row_correct": True}) + "\n")
    with pytest.raises(ValueError, match="no overlapping"):
        SE.gates([str(b)], [str(a)])

    # Notebook checks.
    train_nb = json.load(open(os.path.join(FT2, "train_v2_dora_kaggle.ipynb"), encoding="utf-8"))
    eval_nb = json.load(open(os.path.join(FT2, "eval_v2_kaggle.ipynb"), encoding="utf-8"))
    tsrc = "\n".join("".join(c.get("source", [])) for c in train_nb["cells"])
    esrc = "\n".join("".join(c.get("source", [])) for c in eval_nb["cells"])
    assert "REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'" in tsrc
    assert "transformers==5.22.2 peft==0.21.3 accelerate==1.15.0" in tsrc
    assert "with torch.no_grad():" in tsrc and "'last.old'" in tsrc
    assert "REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'" in esrc
    assert "'base:greedy:0'" in esrc and "'s0:greedy:0'" in esrc


# --------------------------------------------------------------------------- D13 + Rebuilt Dataset Checks

def test_d13_compliance_d_and_rebuilt_dataset_invariants():
    import build as B
    import collections
    import families_single as FS
    import score_eval as S
    import serving

    tok = _tok()
    assert tok.pad_token_id != tok.eos_token_id

    answers = [FS.compliance_choice(random.Random(f"cc-{i}"), i).answer for i in range(120)]
    assert set(answers) == {"A", "B", "C", "D"}

    if not (os.path.exists(TRAIN_PATH) and os.path.exists(DEV_PATH) and os.path.exists(LOCKED_PATH)):
        pytest.skip("rebuilt v2.2 datasets not present")

    train = S.read_jsonl(TRAIN_PATH)
    dev = S.read_jsonl(DEV_PATH)
    locked = S.read_jsonl(LOCKED_PATH)

    # Check canonical prompt uniqueness across splits & exact encode_training_pair lengths on sample.
    seen = set()
    for rows in (train, dev, locked):
        counts = collections.Counter((r["class"], r["family"], " ".join(r["response"].split())) for r in rows)
        assert max(counts.values()) <= B.RESPONSE_CAP, counts.most_common(5)
        for r in rows:
            cp = B.canonical_prompt(r["prompt"])
            assert cp not in seen, r["id"]
            seen.add(cp)
            if r["class"] == "U3":
                assert "[NOTHING TO REPORT" in r["prompt"]
                assert "\n- SPAWN" not in r["prompt"]

    # Check exact token parity on first 30 dev rows.
    for r in dev[:30]:
        enc = serving.encode_training_pair(tok, r["prompt"], r["response"], max_length=4096)
        assert r["tokens"]["prompt"] + r["tokens"]["response"] == len(enc["input_ids"])

    # Check new D11 states and locked N2 are present.
    variants = {r.get("variant") for r in train + dev}
    for want in ("tools_blocked", "disabled_tool", "cycles_capped", "tool_fail", "report"):
        assert want in variants, want
    assert any(r["class"] == "N2" for r in locked)
    assert any('"verify_math"' in r["response"] for r in train + dev)
