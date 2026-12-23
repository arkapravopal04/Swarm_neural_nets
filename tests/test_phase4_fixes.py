"""Regression tests covering all Phase 4 items (E1-E12) and v2.1-s0 adoption."""
import importlib
import json
import os
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench_runner
import colony_gates
import hive_grader as hg
import thinker
import tools
from colony_state import AgentNode, ColonyState
from event_queue import Event, Messenger
from orchestrator import Orchestrator
from task_graph import TaskGraph, TaskNode


def _num(answer, unit, tol=1e-6, pid="X-1"):
    return dict(id=pid, split="main", tier=1, domain="General Discourse",
                domain_multiplier=1.0, answer_type="numeric", answer=answer,
                unit=unit, tolerance=tol)


def _choice(answer="B"):
    return dict(id="X-CH", split="main", tier=1, domain="General Discourse",
                domain_multiplier=1.0, answer_type="choice", answer=answer,
                choices={"A": "alpha plan", "B": "beta plan",
                         "C": "gamma plan", "D": "delta plan"})


# ------------------------------------------------ Adapter v2.1-s0 & main.py

@pytest.mark.skipif(not (ROOT / "adapter" / "adapter_config.json").is_file(),
                    reason="needs local adapter/ directory")
def test_v21_s0_adapter_installed_and_main_auto_enables_v2(monkeypatch):
    adapter_dir = ROOT / "adapter"
    serving_prof = json.loads((adapter_dir / "serving.json").read_text(encoding="utf-8"))
    assert serving_prof["HIVE_SERVING"] == "v2"
    assert "v2.1-lora-full-lr0.0002-s0" in serving_prof["adapter_dir"]
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "adapter_model.safetensors").is_file()
    assert "v2.1-s0" in (adapter_dir / "README.md").read_text(encoding="utf-8")

    # Stub heavy deps so main.load_model() runs without GPU/transformers installed
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _Tok:
        pad_token_id = 0
        eos_token_id = 0
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "chat"

    class _Base:
        def eval(self):
            return self

    class _Peft:
        @staticmethod
        def from_pretrained(base, path):
            return base

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: _Tok())
    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **k: _Base())
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = _Peft
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    fake_faiss = types.ModuleType("faiss")
    fake_faiss.IndexFlatIP = lambda d: object()
    fake_faiss.IndexIDMap = lambda x: object()
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    had_memory_state = "memory_state" in sys.modules
    main_mod = importlib.import_module("main")
    try:
        main_mod.load_model(str(adapter_dir))
        assert os.environ.get("HIVE_SERVING") == "v2"
    finally:
        monkeypatch.delitem(sys.modules, "main", raising=False)
        if not had_memory_state:      # it was loaded against the fake faiss above
            sys.modules.pop("memory_state", None)


# ------------------------------------------------ E1, E2, E6, E10 hive_grader & thinker

def test_e1_abandoned_and_partial_banners_score_zero():
    p = _num(4, "dimensionless")
    d1 = hg.grade_detail(p, "[ABANDONED after 4 attempt(s) -- attempt cap.]\nNo usable output was produced for this subtask.")
    assert d1["score"] == 0.0 and d1["status"] == "missing"

    d2 = hg.grade_detail(p, "[PARTIAL RESULT -- energy exhausted before every subtask finished.]\nThe colony was unable to produce any completed subtask.")
    assert d2["score"] == 0.0 and d2["status"] == "missing"

    d3 = hg.grade_detail(p, "[ABANDONED after 4 attempt(s)]\nFinal answer: 4")
    assert d3["score"] == 1.0


def test_e2_temperature_dimensions_and_thinker_sync():
    assert hg.grade(_num(300, "K", 1e-3), "300 °C") == 0.0
    assert hg.grade(_num(300, "K", 1e-3), "300 °F") == 0.0
    assert hg.grade(_num(273.15, "K", 1e-3), "0 °C") == 1.0
    assert hg.grade(_num(0, "°C", 1e-3), "32 °F") == 1.0

    assert thinker.agree(thinker.parse_vote("0 °C", False), thinker.parse_vote("273.15 K", False))
    assert not thinker.agree(thinker.parse_vote("300 °C", False), thinker.parse_vote("300 K", False))
    assert thinker.parse_vote("5 currency units", False) == ("num", 5.0, None)
    assert thinker.parse_vote("50 microvolts RMS", False) == ("num", 50.0, "microvolts")


def test_e6_units_and_conversions():
    assert hg.grade(_num(11.854, "s"), "11.854 us") == 0.0
    assert hg.grade_detail(_num(5, "micromolar"), "5 um")["status"] == "unit_mismatch"
    assert hg.grade_detail(_num(5, "picomolar"), "5 pm")["status"] == "unit_mismatch"
    assert hg.grade(_num(0.016, "Mb"), "2 kB") == 1.0
    assert hg.grade(_num(16, "kb"), "2 kB") == 1.0
    assert hg.grade_detail(_num(15, "percent"), "15 percentage points")["status"] == "unit_mismatch"
    assert hg.grade_detail(_num(15, "percent"), "15 mA")["status"] == "unit_mismatch"

    for ans, key, unit in [
        ("6 V_rms", 6, "V"),
        ("500 mPa", 0.5, "Pa"),
        ("250 MPA", 250, "MPa"),
        ("500 mHz", 0.5, "Hz"),
        ("10 pF", 1e-11, "F"),
        ("4 mH", 0.004, "H"),
        ("-3 dB", -3, "dB"),
        ("9.81 m/s^2", 9.81, "m/s2"),
        ("2 m^3", 2000, "L"),
        ("500 ng/mL", 0.5, "mg/L"),
        ("20m2", 20, "m^2"),
    ]:
        assert hg.grade(_num(key, unit, 1e-6), ans) == 1.0, (ans, key, unit)


def test_e6_latex_think_bold_and_choice_edge_cases():
    assert hg.grade(_num(-1 / 3, "dimensionless", 1e-6), r"$-\frac{1}{3}$") == 1.0
    assert hg.grade(_num(-1 / 3, "dimensionless", 1e-6), r"$-\frac13$") == 1.0
    assert hg.grade(_num(-1 / 3, "dimensionless", 1e-6), r"$\frac{1}{-3}$") == 1.0
    assert hg.grade(_num(-1.5, "dimensionless", 1e-6), r"$-\sqrt{2.25}$") == 1.0
    assert hg.grade(_num(42, "dimensionless"), "<think>maybe 999</think>\nFinal answer: 42") == 1.0
    assert hg.grade(_num(7, "dimensionless"), "Part 1 **7**") == 1.0
    assert hg.grade(_num(20, "mA"), "Answer: 20 ± 1e-6 mA") == 1.0
    assert hg.grade(_num(1000 / 3, "dimensionless", 1e-6), "1,000/3") == 1.0
    assert hg.grade(_num(1250.5, "dimensionless"), "1 250.5") == 1.0
    assert hg.grade_detail(_num(15, "mA"), "Answer: 15 - 20 mA")["status"] == "invalid_conflicting_answers"
    assert hg.grade(_num(42, "dimensionless"), '{"answer": 1} wait, Final answer: 42') == 1.0

    assert hg.extract_choice("select a conservative approach: option B")[0] == "B"
    assert hg.extract_choice("A avoids excessive latency")[0] == "A"
    assert hg.extract_choice("definitely B")[0] == "B"
    assert hg.extract_choice("(A) foo. (B) bar. Choose B")[0] == "B"


@pytest.mark.skipif(not hg.DEFAULT_BENCH.is_dir(), reason="needs private reasoning_benchmark/")
def test_e10_strict_mode_semantics():
    d_empty = hg.grade_detail(_num(5, "m"), "", strict=True, present=True)
    assert d_empty["status"] == "invalid_numeric_answer"
    probs = hg.load_problems()
    with pytest.raises(hg.InputError):
        hg.grade_all(probs, [{"id": "T1-01", "answer": 1}, {"id": "H1-01", "answer": 1}], strict=True, quiet=True)
    rep = hg.summarize(hg.grade_all(probs, [{"id": "T1-01", "answer": 1}], strict=True, quiet=True), strict=True)["main"]
    assert rep["provisional"] is True and rep["official"] is False


# ------------------------------------------------ E3, E4, E7, E8, E11 bench_runner & gates

def test_e3_e8_e11_bench_runner_mounts_fixtures_in_sandbox_and_enforces_tier0(tmp_path):
    bench = tmp_path / "bench"
    (bench / "fixtures" / "main").mkdir(parents=True)
    (bench / "fixtures" / "main" / "reactor.json").write_text('{"k": 77}', encoding="utf-8")
    out = tmp_path / "run"

    tool_attempts = []

    class _Orch:
        def __init__(self, read_fixture=False):
            self.read_fixture = read_fixture
            self.colony = ColonyState(initial_budget=100, goal_embedding=None)
            self.task_graph = TaskGraph()
            self.messenger = Messenger()
            self.root_task_id = "r0"
            self.spec = {"colony_budget": 100}
            self.abandoned_tasks = set()
            self.respawn_counts = {}
            self.live_agents = {}
            self.tools_enabled = True
            self.item_id = None
            self.tool_calls_executed = 0

        def run(self, text):
            print("stdout line")
            print("stderr line", file=sys.stderr)
            if self.read_fixture:
                res = tools.ToolRegistry.run_code(
                    "import json; print(json.load(open('fixtures/main/reactor.json'))['k'])"
                )
                return f"got {res.get('data', '').strip()}"
            # Tier-0 item checks orchestrator enforcement directly
            orch = Orchestrator(self.colony, self.task_graph, self.messenger,
                                tools_enabled=self.tools_enabled, item_id=self.item_id)
            orch.task_graph.add_task(TaskNode(task_id="t0", description="x", status=1, agent_id="a0"))
            orch.colony.register_agent(AgentNode(agent_id="a0", role="executor", status="running",
                                                 parent_id=None, task="x", task_id="t0"))
            orch.live_agents["a0"] = SimpleNamespace(role="executor", task_id="t0", awaiting=None,
                                                     fail_reason=None, non_terminal_cycles=0, cycles_capped=False)
            allowed = orch._tool_request_allowed(Event(type="tool_request", from_agent="a0",
                                                       payload={"tool_name": "run_code", "args": {}}))
            tool_attempts.append((allowed, orch.tools_enabled, orch.item_id))
            return "42"

    items = [
        {"id": "T5-04", "tier": 5, "unit": "kW", "tool_policy": "allowed", "text": "Use fixture."},
        {"id": "Z0-01", "tier": 0, "tool_policy": "forbidden", "text": "Compute 6*7."},
    ]
    rows = bench_runner.run_bench(
        lambda _idx=[0]: _Orch(read_fixture=(_idx.__setitem__(0, _idx[0] + 1) or _idx[0] == 1)),
        items, out, fixtures_root=bench, manifest={"T5-04": "fixtures/main/reactor.json"},
    )
    ans_rows = [json.loads(l) for l in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ans_rows[0] == {"id": "T5-04", "answer": "got 77"}
    assert "unit" not in ans_rows[0]
    assert tool_attempts == [(False, False, "Z0-01")]
    assert "stderr line" in (out / "logs" / "T5-04.log").read_text(encoding="utf-8")

    # Truncated partial tail on answers.jsonl is healed cleanly on resume
    with open(out / "answers.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "Z0-02", "answer": "trunc')
    done = bench_runner._done_ids(out / "answers.jsonl")
    assert done == {"T5-04", "Z0-01"}


def test_e7_stratified_make_splits():
    domains = [f"Dom{i}" for i in range(13)]
    prompts = {}
    for tier in range(1, 6):
        for i, d in enumerate(domains):
            pid = f"T{tier}-{i + 1:02d}"
            prompts[pid] = {"id": pid, "tier": tier, "domain": d}
    splits = bench_runner.make_splits(prompts, dev_per_tier=10, seed=24)
    val_domains = {prompts[i]["domain"] for i in splits["validation"]}
    assert val_domains == set(domains)


def test_e4_e11_colony_gates_fixes(tmp_path, capsys, monkeypatch):
    # --arm extend & --base extend
    seen = []
    monkeypatch.setattr(colony_gates, "cmd_g6", lambda a: seen.append(("g6", a.arm)))
    colony_gates.main(["g6", "--arm", "dirA", "--arm", "dirB"])
    assert seen == [("g6", ["dirA", "dirB"])]

    # Empty cmd_time & incomplete cmd_g4 / cmd_g6 never print PASS
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir(); d2.mkdir()
    (d1 / "summary.jsonl").write_text("", encoding="utf-8")
    (d1 / "answers.jsonl").write_text(json.dumps({"id": "T1-01", "answer": "7"}) + "\n", encoding="utf-8")
    (d2 / "summary.jsonl").write_text("", encoding="utf-8")
    (d2 / "answers.jsonl").write_text(json.dumps({"id": "T1-01", "answer": "7"}) + "\n", encoding="utf-8")
    colony_gates.cmd_time(SimpleNamespace(dirs=[str(d1)]))
    colony_gates.cmd_g4(SimpleNamespace(arm=[str(d1)], base=[str(d2)]))
    colony_gates.cmd_g6(SimpleNamespace(arm=[str(d1)], baseline=d2 / "answers.jsonl"))
    out = capsys.readouterr().out
    assert "PASS" not in out and "INCOMPLETE" in out

    # SCHOOL_CHECKS meals window bounds to meal clause
    text_bad = "Meals: TBD. Bus costs 40,000, train is 900 x 50 = 45,000; 5 groups of 9; hospital plan."
    assert colony_gates.SCHOOL_CHECKS["meals: a daily figure under 15,000"](text_bad) is False
    text_good = "Meals cost 8,000 per day. Bus beats 45,000 train; 5 groups of 9; hospital plan."
    assert colony_gates.SCHOOL_CHECKS["meals: a daily figure under 15,000"](text_good) is True

    # cmd_judge tolerates None reasoning
    jd = tmp_path / "j"
    jd.mkdir()
    (jd / "judge.jsonl").write_text(json.dumps({"case": "c1", "expect": "accept", "verdict": "accept", "reasoning": None}) + "\n", encoding="utf-8")
    colony_gates.cmd_judge(SimpleNamespace(dirs=[str(jd)]))


# ------------------------------------------------ E5, E9, E12 benchmark & notebooks

def test_e5_e9_e12_benchmark_scripts_manifest_and_notebooks():
    bench_readme = (ROOT / "reasoning_benchmark" / "README.md").read_text(encoding="utf-8")
    assert "Reasoning Benchmark v2" in bench_readme

    sys.path.insert(0, str(ROOT / "reasoning_benchmark" / "scripts"))
    try:
        import grade as official_grade
        assert official_grade.finite_number(10 ** 400) is False
    finally:
        sys.path.pop(0)

    hb_manifest = json.loads((ROOT / "reasoning_benchmark" / "hive_bench" / "candidate_only" / "asset_manifest.json").read_text(encoding="utf-8"))
    assert all(k.startswith("T5-") for k in hb_manifest)
    with zipfile.ZipFile(ROOT / "reasoning_benchmark" / "hive_bench.zip") as z:
        assert json.loads(z.read("hive_bench/candidate_only/asset_manifest.json")) == hb_manifest

    schema = json.loads((ROOT / "reasoning_benchmark" / "schema" / "problem.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["unit"]["minLength"] == 1
    assert any(c.get("if", {}).get("properties", {}).get("tier", {}).get("const") == 5 for c in schema["allOf"])

    nb_hive = json.loads((ROOT / "hive_kaggle.ipynb").read_text(encoding="utf-8"))
    hive_src = "\n".join("".join(c.get("source", [])) for c in nb_hive["cells"])
    assert "transformers==5.22.2" in hive_src
    assert "HIVE_SERVING" in hive_src
    assert "initial_budget=100" in hive_src
    assert "except (ImportError, AttributeError)" in hive_src

    nb_gates = json.loads((ROOT / "colony_gates_kaggle.ipynb").read_text(encoding="utf-8"))
    gates_src = "\n".join("".join(c.get("source", [])) for c in nb_gates["cells"])
    assert "TAG, ADAPTER_SEED = 'v2.1', 0" in gates_src
    assert "run_config.json" in gates_src
    assert "initial_budget=100" in gates_src
    assert "f.flush()" in gates_src
