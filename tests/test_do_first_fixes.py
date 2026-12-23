"""The audit's "do these first" fixes that no older test file covers: seeded
ids, the skipped-step scaler, answer-last REPORTs, cut-off and broken tool
scripts, the two control arms, one worker per GPU, and answer keys on Colab."""
import inspect
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import bench_runner  # noqa: E402
import latent_bridge  # noqa: E402
import text_utils  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph  # noqa: E402
from tools import check_script  # noqa: E402


# --- ids come from the run's seed ------------------------------------------

def _ids(seed):
    random.seed(seed)
    orch = Orchestrator(ColonyState(initial_budget=10, goal_embedding=None), TaskGraph(), Messenger())
    before = random.getstate()
    first = orch._generate_id()
    rest = [orch._id_hex() for _ in range(50)]
    after_first = random.getstate()
    orch._id_hex()
    assert random.getstate() == after_first != before    # one draw per run, not one per id
    return [first] + rest


def test_the_same_seed_gives_the_same_ids():
    a, b, c = _ids(7), _ids(7), _ids(8)
    assert a == b and a != c and len(set(a)) == len(a)


# --- an answer at the end of a REPORT survives -------------------------------

@pytest.mark.parametrize("tail", ["Answer: C", "Final answer: 9.5 kg", "ANSWER: 42", "**Answer: B**",
                                  "The answer is C"])
def test_a_stated_answer_without_a_full_stop_is_kept(tail):
    text = f"Only one order satisfies every rule. {tail}"
    assert text_utils.drop_incomplete_tail(text) == text


@pytest.mark.parametrize("tail", ["The answer is that the", "The answer is a function of", "Answer: 5 times the",
                                  "Answer: 12 +", "Then we add the"])
def test_a_real_fragment_is_still_dropped(tail):
    assert text_utils.drop_incomplete_tail(f"First we sort. {tail}") == "First we sort."


def test_the_trim_before_the_judge_keeps_the_answer_sentence():
    text = "Ann is first. Bob is second. Cy is third. Dee is last. The answer is C."
    assert text_utils.trim_report(text) == "Ann is first. Bob is second. Cy is third. The answer is C."
    assert text_utils.trim_report("One. Two. Three. Four.") == "One. Two. Three."


# --- tool scripts --------------------------------------------------------------

def _agent():
    from test_tool_retry_loop import _make_agent
    agent, _ = _make_agent()
    agent.static_code_rejects = 0      # the helper turns the pre-run check off
    return agent


def _call(code):
    return {"tool_name": "run_code", "args": {"code_string": code}}


@pytest.mark.parametrize("payload", [
    '{"tool_name": "run_code", "args": {"code_string": "x = 1\\nprint(',
    '{"tool_name": "run_code", "args": {"code_string": "d = {1: 2}',   # the cut fell on a brace
])
def test_a_cut_off_call_is_told_it_was_cut_off(payload):
    agent = _agent()
    agent.request_tool(payload)
    assert "TRUNCATED" in agent.fail_reason and "shorter" in agent.fail_reason
    assert agent.node.tool_call_count == 0


def test_a_malformed_call_is_not_called_truncated():
    agent = _agent()
    agent.request_tool("run the code please")
    assert "must be a JSON object" in agent.fail_reason


def test_a_broken_script_is_sent_back_free_twice_then_runs():
    agent = _agent()
    for _ in range(2):
        agent.request_tool(_call("print(total)"))
        assert "'total' (line 1)" in agent.fail_reason and agent.node.tool_call_count == 0
    agent.request_tool(_call("print(total)"))
    assert agent.node.tool_call_count == 1


def test_a_good_script_goes_straight_through():
    agent = _agent()
    agent.request_tool(_call("import math\nprint(math.sqrt(4))"))
    assert agent.node.tool_call_count == 1 and agent.static_code_rejects == 0


@pytest.mark.parametrize("code", [
    "print(sum(x for x in range(3)))",
    "def f(a, *b, **c):\n    return a, b, c\nprint(f(1))",
    "try:\n    1/0\nexcept ZeroDivisionError as e:\n    print(e)",
    "from math import *\nprint(sqrt(4))",
    "class A:\n    x = 1\nprint(A.x)",
    "if (n := 3) > 2:\n    print(n)",
    "match [1, 2]:\n    case [a, *rest]:\n        print(a, rest)",
    "exec('y = 2')\nprint(y)",
    "f = lambda q: q + 1\nprint(f(1), __name__)",
])
def test_valid_scripts_are_not_flagged(code):
    assert check_script(code) == (code, None)


def test_script_problems_name_the_line():
    assert "line 2" in check_script("x = 1\nfor i in range(3) print(i)")[1]
    assert "'y' (line 2)" in check_script("x = 1\nprint(x + y)")[1]


def test_typographic_minus_is_repaired_only_when_it_breaks_the_script():
    assert check_script("print(5 \u2212 2)") == ("print(5 - 2)", None)
    label = "print('a \u2212 b')"
    assert check_script(label) == (label, None)


def test_names_the_domain_preamble_imports_are_known():
    assert check_script("print(np.pi)", "Mechanical Engineering")[1] is None
    assert "'np'" in check_script("print(np.pi)", "General Discourse")[1]


# --- controls -------------------------------------------------------------------

def test_nothink_skips_think_and_keeps_no_latent_memory(monkeypatch):
    monkeypatch.setenv("HIVE_LATENT", "nothink")
    assert latent_bridge.get_latent_mode_for_role("executor") == "nothink"
    assert latent_bridge.is_latent_enabled() is False
    agent = _agent()          # no model: think() would crash if it generated
    assert agent.think(["executor"], ["run_code"], []) == "FORCE_DECIDE"
    assert agent.thought_process == ""


def test_zero_latent_steps_can_be_evaluated():
    pytest.importorskip("transformers")
    import test_latent_next as tl
    from latent import latent_data, train_latent
    tok = train_latent._SmokeTokenizer()
    res = train_latent.eval_gsm8k_latent(tl._make_tiny_qwen3(seed=1), tok, latent_data.make_synthetic_examples(1),
                                         n_latent=0, max_new=2, latent_mode="soft_proj")
    assert res["n"] == 1


def test_the_training_notebook_runs_the_zero_step_control():
    nb = json.loads((ROOT / "latent" / "train_latent_kaggle.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "n_latent=0" in src and "'base_none'" in src


# --- the scaler after an overflow -------------------------------------------------

def test_a_skipped_step_lowers_the_scale_and_training_goes_on(monkeypatch, tmp_path):
    """Before the fix the second step raised "unscale_() has already been called"."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import test_latent_next as tl
    from latent import latent_data, train_latent
    real, made, scales, norms = torch.amp.GradScaler, [], [], []

    def cpu_scaler(*a, **k):
        made.append(real("cpu", init_scale=2.0 ** 10))
        return made[-1]
    clip = torch.nn.utils.clip_grad_norm_

    def spy_clip(params, max_norm):
        scales.append(made[0].get_scale())
        norms.append(float(clip(params, max_norm)))
        return torch.tensor(norms[-1])
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    # The scaler is only built on CUDA: same function, with a CPU one forced in.
    line = 'scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None'
    src = inspect.getsource(train_latent.train_curriculum)
    assert src.count(line) == 1
    space = dict(vars(train_latent), _cpu_scaler=cpu_scaler)
    exec(src.replace(line, "scaler = _cpu_scaler()"), space)
    model = tl._make_tiny_qwen3(seed=2)
    param = next(p for p in model.parameters() if p.requires_grad)
    hits = []

    def overflow_once(grad):
        hits.append(1)
        return torch.full_like(grad, float("inf")) if len(hits) == 1 else grad
    param.register_hook(overflow_once)
    ex = latent_data.make_synthetic_examples(6)
    space["train_curriculum"](model, train_latent._SmokeTokenizer(), ex[:4], ex[4:], str(tmp_path),
                                  stages=(0,), epochs_per_stage=(1.0,), c_latent=1, grad_accum=2,
                                  latent_mode="rms_match", loss_mode="mask_format", eval_max_new=2, log_every=1)
    assert made and len(norms) >= 2
    assert norms[0] == float("inf") and norms[1] < float("inf")
    assert scales[1] == scales[0] / 2


# --- one worker per GPU -------------------------------------------------------------

class _Colony:
    seen = []

    def __init__(self):
        self.thinker_result = self.resolved_by = None

    def run(self, text):
        _Colony.seen.append((text, random.random()))
        return "ANSWER: " + text


def _items(n=5):
    return [{"id": f"T3-{i:02d}", "tier": 3, "text": str(i)} for i in range(n)]


def test_two_shards_match_one_worker_and_merge_in_order(tmp_path):
    def run(out, shard=None):
        _Colony.seen = []
        bench_runner.run_bench(_Colony, _items(), out, seed=24, shard=shard)
        return list(_Colony.seen)
    whole = run(tmp_path / "one")
    parts = run(tmp_path / "s0", (0, 2)) + run(tmp_path / "s1", (1, 2))
    assert sorted(whole) == sorted(parts)                 # same items, same random draws
    dirs = [tmp_path / "s0", tmp_path / "s1"]
    assert bench_runner.merge_shards(_items(), tmp_path / "m", dirs) == []
    ids = [json.loads(l)["id"] for l in (tmp_path / "m" / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ids == [it["id"] for it in _items()]
    assert bench_runner.merge_shards(_items(), tmp_path / "m2", dirs[:1]) == ["T3-01", "T3-03"]
    with pytest.raises(ValueError, match="no shard has"):  # never drops a finished run
        bench_runner.merge_shards(_items(), tmp_path / "one", dirs[:1])


def test_a_bad_shard_is_refused(tmp_path):
    with pytest.raises(ValueError):
        bench_runner.run_bench(_Colony, _items(), tmp_path, shard=(2, 2))


def test_the_worker_builds_the_same_colony_as_the_notebook():
    nb = json.loads((ROOT / "colony_gates_kaggle.ipynb").read_text(encoding="utf-8"))
    cell = "".join(nb["cells"][6]["source"])
    worker = (ROOT / "gate_worker.py").read_text(encoding="utf-8")
    for part in ("ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger()",
                 "phaser=Problem_Phaser(model, tokeniser, embed_model=embedder)",
                 "synthesizer=Synthesizer(llm_call_fn=synth_fn)",
                 "model=model, tokeniser=tokeniser, embed_model=embedder"):
        assert part in cell and part in worker


# --- answer keys stay off Colab ---------------------------------------------------------

def test_colab_refuses_to_start_next_to_the_answer_keys(tmp_path, monkeypatch, capsys):
    from latent import colab_runner
    from test_colab_runner import _catalog
    bench = tmp_path / "bench"
    (bench / "tests").mkdir(parents=True)
    (bench / "tests" / "problems.jsonl").write_text("{}\n", encoding="utf-8")
    assert colab_runner._secret_files_present(bench) == ["tests/problems.jsonl"]
    assert colab_runner._secret_files_present(tmp_path / "none") == []

    cat = tmp_path / "cat"
    cat.mkdir()
    args = ["--run", "g6", "--adapter", "none", "--splits", str(_catalog(cat)), "--items-dir", str(cat),
            "--fixtures-dir", str(cat), "--out-dir", str(tmp_path / "o"), "--grade-locally", "--dry-run"]
    monkeypatch.setattr(colab_runner, "_secret_files_present", lambda: ["tests/problems.jsonl"])
    monkeypatch.setattr(colab_runner, "_on_colab", lambda: True)
    assert colab_runner.main(args) == 1 and "answer keys" in capsys.readouterr().out
    assert colab_runner.main(args + ["--allow-keys", "--nothink-arm"]) == 0
    assert "nothink" in capsys.readouterr().out
    monkeypatch.setattr(colab_runner, "_on_colab", lambda: False)   # your own laptop: fine
    assert colab_runner.main(args) == 0
