"""J-5: two runs that differ in the judge's thinking and in nothing else. Made-up questions, no model."""
import json
import os
import subprocess
import sys

import pytest

from test_h1246_root_causes import ROOT, _Words  # noqa: F401  (puts the tree under test on sys.path)

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(ROOT, "cache_logger"))
import judge_pair as jp  # noqa: E402
import read_logs  # noqa: E402

ITEMS = [{"id": f"T3-9{k}", "tier": "3", "text": f"A shelf holds {k + 2} boxes of 5 jars. How many jars?"} for k in range(2)]
KEYS = {i["id"]: {"id": i["id"], "tier": 3, "split": "dev", "domain": "x", "title": "x", "domain_multiplier": 1.0, "answer_type": "numeric", "answer": 5 * (k + 2), "tolerance": 0,
                   "tolerance_type": "absolute", "unit": "", "text": i["text"]}
        for k, i in enumerate(ITEMS)}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("HIVE_SERVING", "HIVE_LATENT", "HIVE_JUDGE_THINK"):
        monkeypatch.setenv(k, "")


class FakeThinker:
    calls = 0

    def solve(self, request):
        self.calls += 1
        torch.rand(self.calls)          # uses up a different amount every time
        return {"answer_line": None, "fallback_line": "ANSWER: 10", "fallback_scorable": True, "plan": "Multiply.",
                "runs": [{"answer": "10", "capped": False, "tokens": 9}], "seconds": 1.0, "n": 1}


def test_both_arms_get_one_thinker_result_and_the_same_dice_after_it(tmp_path):
    inner = FakeThinker()
    shared = jp.SharedThinker(inner, tmp_path)
    first, dice = shared.solve("q"), torch.rand(3)
    torch.rand(50)
    again, dice2 = shared.solve("q"), torch.rand(3)
    assert inner.calls == 1 and again == dict(first, shared=True) and torch.equal(dice, dice2)
    shared.solve("another")
    assert inner.calls == 2 and not torch.equal(torch.rand(3), dice)


def test_the_judge_does_not_use_up_the_colonys_dice():
    import random
    import numpy as np

    class Fn:
        greedy, last = False, {"tokens": 7}

        def __call__(self, prompt):
            random.random()
            np.random.rand()
            return torch.rand(1000)[-1].item()

        def go_on(self, prompt, written, n):
            return torch.rand(5)[0].item()
    judge = jp.OwnDice(Fn())
    random.seed(3); np.random.seed(3); torch.manual_seed(3)
    plain = (random.random(), np.random.rand(), torch.rand(4))
    random.seed(3); np.random.seed(3); torch.manual_seed(3)
    a, b = judge("p"), judge("other")
    judge.go_on("p", "so far", 5)
    after = (random.random(), np.random.rand(), torch.rand(4))
    assert after[0] == plain[0] and after[1] == plain[1] and torch.equal(after[2], plain[2])
    # Deterministic across fresh instances, but a retry of the identical prompt gets a fresh draw.
    assert a != b and jp.OwnDice(Fn())("p") == a and judge("p") != a
    assert judge.greedy is False and judge.last == {"tokens": 7}


def test_the_settings_differ_in_one_key():
    off, on = jp.config("a", "off"), jp.config("a", "on")
    assert [k for k in off if off[k] != on[k]] == ["judge_think"] and set(off) == set(on)


def test_the_colonys_answer_ships_and_it_gets_the_plan(tmp_path, monkeypatch):
    from colony_state import ColonyState
    from event_queue import Messenger
    from judge import Judge
    from orchestrator import Orchestrator
    from task_graph import TaskGraph
    orch = Orchestrator(ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=Judge(llm_call_fn=lambda p: ""), embed_model=_Words(),
                        thinker=jp.SharedThinker(FakeThinker(), tmp_path))
    monkeypatch.setattr(orch, "_run_colony", lambda spec: "The colony says 35.")
    assert orch.run("How many jars?") == "The colony says 35."
    assert orch.shared_plan == "Multiply." and orch.resolved_by == "colony"


class FakeColony:
    """Right answers unless told otherwise; the thinking judge is the only thing that can change them."""
    spec, task_graph, root_task_id, colony = {}, None, None, None

    def __init__(self, arm, wrong):
        self.arm, self.wrong = arm, wrong
        self.thinker_result = {"runs": [], "fallback_line": "ANSWER: 10", "n": 1}

    def run(self, text):
        assert os.environ["HIVE_JUDGE_THINK"] == ("1" if self.arm == "on" else "0")
        n = 5 * int(text.split("holds ")[1].split()[0])
        said = 7 if (self.arm, n) in self.wrong else n
        print(f"agent=agent_1 role=executor action='REPORT' payload='The answer is {said}.'")
        print(f'  [judge-full] agent_1/root_task_1: {{"verdict": "accept", "arm": "{self.arm}"}}')
        print(f"SUBTASK COMPLETE: agent_1/root_task_1 -- x -- verdict=promote (REASONING: The {self.arm} judge agrees.)")
        return f"The answer is {said}."


def _clean_run_json(commit="a", **overrides):
    base = {"commit": commit, "changed_files": 0, "dtype": "torch.float16", "quantized": False,
            "model": "Qwen/Qwen3-4B", "model_revision": "r1", "adapter_loaded": True,
            "torch": "2.0", "transformers": "5.22.2"}
    base.update(overrides)
    return json.dumps(base)


def pair(tmp_path, wrong, monkeypatch):
    monkeypatch.setattr(read_logs.hive_grader, "load_problems", lambda *a, **k: KEYS)
    jp.start(ITEMS, "a", tmp_path)
    jp.run_pairs(ITEMS, tmp_path, lambda arm, folder: lambda: FakeColony(arm, wrong))
    (tmp_path / "run_w0.json").write_text(_clean_run_json(), encoding="utf-8")
    return jp.collect(tmp_path, ITEMS)


def test_a_whole_pair_run_and_its_score(tmp_path, monkeypatch):
    missing = pair(tmp_path / "p", {("off", 10)}, monkeypatch)
    assert missing == {"off": [], "on": []}
    assert "2 of 2 questions done in both arms" in jp.progress(tmp_path / "p", ITEMS)
    text = jp.score(tmp_path / "p", tmp_path / "out")
    assert "judge off 1, judge on 2 of 2" in text and "gained by thinking ['T3-90'], lost none" in text
    assert "2 whole pairs, 2 the same up to the first critique" not in text      # the REPORT itself differed on one
    assert "only 2 whole pairs (needs 18)" in text and "the thinker alone: 1" in text


def test_a_question_goes_to_one_worker_and_a_stopped_run_goes_on(tmp_path, monkeypatch):
    jp.start(ITEMS, "a", tmp_path)
    assert jp.claim(tmp_path, "T3-90") and not jp.claim(tmp_path, "T3-90")
    made = []

    def make(arm, folder):
        made.append((arm, folder.name))
        return lambda: FakeColony(arm, set())
    jp.run_pairs(ITEMS, tmp_path, make, stop_at=1)
    assert made == []
    jp.run_pairs(ITEMS, tmp_path, make)
    assert made == [("off", "T3-91"), ("on", "T3-91")]       # the other worker has T3-90
    jp.start(ITEMS, "a", tmp_path)                           # cell 2 again after a stop
    jp.run_pairs(ITEMS, tmp_path, make)
    assert made[2:4] == [("off", "T3-90"), ("on", "T3-90")]
    assert jp.collect(tmp_path, ITEMS) == {"off": [], "on": []}
    assert len((tmp_path / "off" / "summary.jsonl").read_text().splitlines()) == 2


def test_a_crashed_question_is_tried_again(tmp_path):
    class Crash(FakeColony):
        def run(self, text):
            raise RuntimeError("out of memory")
    jp.start(ITEMS[:1], "a", tmp_path)
    jp.run_pairs(ITEMS[:1], tmp_path, lambda arm, f: lambda: (Crash if arm == "on" else FakeColony)(arm, set()))
    assert jp.collect(tmp_path, ITEMS[:1]) == {"off": [], "on": ["T3-90"]}
    assert "on ERROR T3-90: RuntimeError: out of memory" in jp.progress(tmp_path, ITEMS[:1])
    jp.start(ITEMS[:1], "a", tmp_path)
    jp.run_pairs(ITEMS[:1], tmp_path, lambda arm, f: lambda: FakeColony(arm, set()))
    assert jp.collect(tmp_path, ITEMS[:1]) == {"off": [], "on": []}
    assert "ERROR" not in jp.progress(tmp_path, ITEMS[:1])


def test_a_worker_leaves_before_kaggle_stops_the_session(tmp_path):
    jp.start(ITEMS, "a", tmp_path)
    code = ("import sys, time; sys.path.insert(0, 'cache_logger'); import judge_pair as j\n"
            "j.set_arm = lambda arm: time.sleep(60)\n"
            f"j.worker(type('A', (), dict(out={str(tmp_path)!r}, name='w0', stop_at=None, leave_at=time.time() + 1)))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=55)
    assert r.returncode == 3 and "hard stop" in r.stdout


def test_sign_test():
    assert jp.sign_test(0, 0) == 1.0 and jp.sign_test(5, 0) == 0.0625 and jp.sign_test(2, 2) == 1.0


def test_the_notebook_has_four_cells_that_compile(tmp_path, monkeypatch):
    monkeypatch.setattr(jp, "NOTEBOOK", tmp_path / "n.ipynb")
    jp.write_notebook(ITEMS)
    code = ["".join(c["source"]) for c in json.loads((tmp_path / "n.ipynb").read_text(encoding="utf-8"))["cells"]]
    assert len(code) == 4 and "judge_pair.py'), 'commit and push first'" in code[0]
    for c in code:
        compile(c.replace("!pip", "#"), "cell", "exec")


def test_start_refuses_changing_settings_over_finished_answers(tmp_path):
    jp.start(ITEMS[:1], "adapter_a", tmp_path)
    jp.run_pairs(ITEMS[:1], tmp_path, lambda arm, f: lambda: FakeColony(arm, set()))
    jp.start(ITEMS[:1], "adapter_a", tmp_path)   # identical settings: allowed
    with pytest.raises(RuntimeError, match="different settings"):
        jp.start(ITEMS[:1], "adapter_b", tmp_path)


def test_score_rejects_dirty_quantized_mismatched_and_stamp_drift(tmp_path, monkeypatch):
    pair(tmp_path / "p", set(), monkeypatch)
    # Dirty working tree
    (tmp_path / "p" / "run_w0.json").write_text(_clean_run_json(changed_files=2), encoding="utf-8")
    assert "uncommitted changes" in jp.score(tmp_path / "p", tmp_path / "out")
    # Quantized model
    (tmp_path / "p" / "run_w0.json").write_text(_clean_run_json(quantized=True), encoding="utf-8")
    assert "quantized" in jp.score(tmp_path / "p", tmp_path / "out")
    # Missing adapter
    (tmp_path / "p" / "run_w0.json").write_text(_clean_run_json(adapter_loaded=False), encoding="utf-8")
    assert "LoRA adapter" in jp.score(tmp_path / "p", tmp_path / "out")
    # Mismatched bench_stamp outside HIVE_JUDGE_THINK
    (tmp_path / "p" / "run_w0.json").write_text(_clean_run_json(), encoding="utf-8")
    (tmp_path / "p" / "off" / "bench_stamp.json").write_text(json.dumps({"HIVE_SERVING": "v2", "HIVE_LATENT": "off", "HIVE_DTYPE": "fp16"}), encoding="utf-8")
    (tmp_path / "p" / "on" / "bench_stamp.json").write_text(json.dumps({"HIVE_SERVING": "v2", "HIVE_LATENT": "off", "HIVE_DTYPE": "bf16", "HIVE_JUDGE_THINK": "1"}), encoding="utf-8")
    assert "bench_stamp.json differs" in jp.score(tmp_path / "p", tmp_path / "out")


def test_score_excludes_unpaired_crashed_logs_from_final_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(read_logs.hive_grader, "load_problems", lambda *a, **k: KEYS)
    jp.start(ITEMS, "a", tmp_path)

    class CrashSecondOn(FakeColony):
        def run(self, text):
            if self.arm == "on" and "3 boxes" in text:
                print("agent=agent_1 role=executor action='REPORT' payload='The answer is 999.'")
                print('  [judge-full] agent_1/root_task_1: {"verdict": "reject"}')
                print("Judge EXECUTE on agent_1/root_task_1: REASONING: wrong.")
                raise RuntimeError("CUDA out of memory")
            return super().run(text)

    jp.run_pairs(ITEMS, tmp_path, lambda arm, f: lambda: CrashSecondOn(arm, set()))
    (tmp_path / "run_w0.json").write_text(_clean_run_json(), encoding="utf-8")
    jp.collect(tmp_path, ITEMS)
    text = jp.score(tmp_path, tmp_path / "out")
    assert "1 whole pairs" in text
    assert "caught 0/0 questions with a wrong answer, rejected a right one on 0/1" in text


def test_progress_and_score_separate_shared_thinker_time_and_flag_thinker_error(tmp_path, monkeypatch):
    monkeypatch.setattr(read_logs.hive_grader, "load_problems", lambda *a, **k: KEYS)
    jp.start(ITEMS, "a", tmp_path)
    for arm in jp.ARMS:
        d = tmp_path / arm
        (d / "logs").mkdir(parents=True, exist_ok=True)
        (d / "answers.jsonl").write_text(
            "".join(json.dumps({"id": it["id"], "answer": f"The answer is {5 * (k + 2)}."}) + "\n"
                    for k, it in enumerate(ITEMS)),
            encoding="utf-8",
        )
        rows = [
            {"id": ITEMS[0]["id"], "status": "ok", "seconds": 360.0 if arm == "off" else 60.0,
             "tier3_accept": 1, "tier3_reject": 0, "tier3_no_verdict": 1, "abandoned": 0,
             "fallback_answer": "ANSWER: 10",
             "usage": {"thinker": {"seconds": 300.0 if arm == "off" else 0.0},
                       "judge": {"calls": 1, "tokens_out": 25, "seconds": 10.0}}},
            {"id": ITEMS[1]["id"], "status": "ok", "seconds": 60.0,
             "tier3_accept": 1, "tier3_reject": 0, "abandoned": 0,
             "thinker_error": "OutOfMemoryError: oom" if arm == "off" else None,
             "usage": {"judge": {"calls": 1, "tokens_out": 25, "seconds": 10.0}}},
        ]
        (d / "summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for it in ITEMS:
            (d / "logs" / f"{it['id']}.log").write_text(
                "agent=agent_1 role=executor action='REPORT' payload='The answer is 10.'\n"
                '  [judge-full] agent_1/root_task_1: {"verdict": "accept"}\n'
                "SUBTASK COMPLETE: agent_1/root_task_1 -- x -- verdict=promote (REASONING: ok)\n",
                encoding="utf-8",
            )
    (tmp_path / "run_w0.json").write_text(_clean_run_json(), encoding="utf-8")
    # Also test progress() when item dirs hold the summary rows
    for arm in jp.ARMS:
        for r in json.loads("[" + ",".join((tmp_path / arm / "summary.jsonl").read_text().splitlines()) + "]"):
            it_dir = tmp_path / arm / "items" / r["id"]
            it_dir.mkdir(parents=True, exist_ok=True)
            (it_dir / "summary.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
            (it_dir / "answers.jsonl").write_text(json.dumps({"id": r["id"], "answer": "ANSWER: 10"}) + "\n", encoding="utf-8")
    prog = jp.progress(tmp_path, ITEMS)
    assert "shared thinker:" in prog and "off THINKER ERROR T3-91: OutOfMemoryError" in prog
    rep = jp.score(tmp_path, tmp_path / "out")
    assert "dropped for thinker_error: ['T3-91']" in rep
    assert "shared thinker: 5 min across 1 pairs" in rep
    assert "0 min of 1 colony min" in rep          # off excluded the 5 min thinker
    assert "2/2" in rep                             # tier3_no_verdict counted in critiques off/on
    assert "no verdict 1" in rep


def test_retry_note_logged_and_counted_for_j8_and_j15(capsys):
    from colony_state import AgentNode, ColonyState
    from event_queue import Event, Messenger
    from judge import Judge
    from orchestrator import Orchestrator
    from task_graph import TaskGraph, TaskNode
    judge = Judge(llm_call_fn=lambda p: "REASONING: 2 * 5 is 10, not 11.\n\nVERDICT: reject")
    orch = Orchestrator(ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger(), judge=judge)
    orch.spec = {"raw_text": "2 boxes of 5 jars.", "supplies_data": True}
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description="2 boxes of 5 jars.", dependencies=set()))
    orch.task_graph.add_task(TaskNode(task_id="t1", description="Count jars", parent_task_id="root", dependencies=set()))
    agent = AgentNode(agent_id="agent_1", role="executor", status="running", parent_id=None, task="Count jars", task_id="t1")
    orch.colony.register_agent(agent)
    ev = Event(type="completion_request", from_agent="agent_1")
    ev.payload.update(agent_id="agent_1", parent_id=None, task_id="t1", result="2 * 5 = 11 jars.")
    orch.handle_completion(ev)
    out = capsys.readouterr().out
    assert "[retry-note] agent_1/t1: REJECTED BY REVIEW -- " in out
    assert len(jp.FIXES["J-15 reason in the retry note"].findall(out)) == 1
    assert len(jp.FIXES["J-8 correction passed on"].findall(out)) == 1
    # Stray abandonment text without [retry-note] must NOT be counted
    banner = "- REJECTED BY REVIEW -- something. Checked by code: 2 * 5 = 10.\n"
    assert len(jp.FIXES["J-15 reason in the retry note"].findall(banner)) == 0
    assert len(jp.FIXES["J-8 correction passed on"].findall(banner)) == 0


def test_launch_clears_stale_claims(tmp_path, monkeypatch):
    jp.start(ITEMS, "a", tmp_path)
    assert jp.claim(tmp_path, "T3-90")
    assert (tmp_path / "claims" / "T3-90").exists()
    sys.path.insert(0, os.path.join(ROOT, "fine_tune_v2"))
    import parallel
    monkeypatch.setattr(parallel, "run_jobs", lambda jobs, sink, ready_marker: {"w0": 0})
    codes = jp.launch(tmp_path, 1, hours=1, leave_after=2)
    assert codes == {"w0": 0}
    assert not (tmp_path / "claims" / "T3-90").exists()


def test_score_empty_logs_do_not_count_as_same_start_and_unscorable_fallback_excluded(tmp_path, monkeypatch):
    pair(tmp_path / "p", set(), monkeypatch)
    # Empty logs for T3-90 must NOT count as same_start
    for arm in jp.ARMS:
        (tmp_path / "p" / arm / "logs" / "T3-90.log").write_text("", encoding="utf-8")
    # Mark T3-90 fallback as non-scorable in off/thinker.jsonl
    (tmp_path / "p" / "off" / "thinker.jsonl").write_text(
        json.dumps({"id": "T3-90", "fallback_scorable": False}) + "\n"
        + json.dumps({"id": "T3-91", "fallback_scorable": True}) + "\n",
        encoding="utf-8",
    )
    rep = jp.score(tmp_path / "p", tmp_path / "out")
    assert "2 whole pairs, 1 the same up to the first critique" in rep
    assert "the thinker alone: 0." in rep


def test_worker_refuses_resume_across_different_commit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import gate_worker
    import thinker as thinker_mod
    jp.start(ITEMS[:1], "a", tmp_path)
    (tmp_path / "run_w0.json").write_text(_clean_run_json(commit="old_commit"), encoding="utf-8")
    fake_main = SimpleNamespace(
        EMBED_MODEL_NAME="x",
        load_model=lambda path: ("m", "t"),
        build_call_fns=lambda m, t: (lambda p: "", lambda p: ""),
    )
    fake_st = SimpleNamespace(SentenceTransformer=lambda *a, **k: "e")
    monkeypatch.setitem(sys.modules, "main", fake_main)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setattr(thinker_mod, "Thinker", lambda *a, **k: FakeThinker())
    monkeypatch.setattr(gate_worker, "colony_factory", lambda *a, **k: (lambda: FakeColony("off", set())))
    monkeypatch.setattr(jp.fire_drill, "describe_run", lambda m: json.loads(_clean_run_json(commit="new_commit")))
    # Sibling worker w1 must refuse when w0 ran on a different commit
    args_w1 = SimpleNamespace(out=str(tmp_path), name="w1", stop_at=None, leave_at=None)
    with pytest.raises(RuntimeError, match="results from another run"):
        jp.worker(args_w1)
    # Same worker w0 resuming over answered items on a different commit must also refuse
    ans_dir = tmp_path / "off" / "items" / ITEMS[0]["id"]
    ans_dir.mkdir(parents=True, exist_ok=True)
    (ans_dir / "answers.jsonl").write_text(json.dumps({"id": ITEMS[0]["id"], "answer": "10"}) + "\n", encoding="utf-8")
    args_w0 = SimpleNamespace(out=str(tmp_path), name="w0", stop_at=None, leave_at=None)
    with pytest.raises(RuntimeError, match="results from another run"):
        jp.worker(args_w0)
    # Fresh folder with 0 answers drops stale run_w*.json on start()
    fresh = tmp_path / "fresh"
    jp.start(ITEMS[:1], "a", fresh)
    (fresh / "run_w0.json").write_text(_clean_run_json(commit="old_commit"), encoding="utf-8")
    jp.start(ITEMS[:1], "a", fresh)
    assert not (fresh / "run_w0.json").exists()
