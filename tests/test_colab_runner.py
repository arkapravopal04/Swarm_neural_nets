"""Unit tests for latent/colab_runner.py gates, run isolation, and single-session mode."""

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from latent import colab_runner  # noqa: E402


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _install_stub_main(monkeypatch, load_model_fn=None, embedder_cls=None):
    fake_main = types.ModuleType("main")
    fake_main.EMBED_MODEL_NAME = "stub-embed"
    fake_main.load_model = load_model_fn or (lambda adapter=None: (object(), object()))
    monkeypatch.setitem(sys.modules, "main", fake_main)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = embedder_cls or (lambda name: object())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    return fake_main, fake_st


_GOOD_SCHOOL = (
    "Take the bus: 40,000 rupees beats 900 x 50 = 45,000 for the train. "
    "Meals cost 12,500 rupees per day, staying under 15,000. "
    "Split into 5 groups of 9 students with one teacher each. "
    "If a student falls ill, a teacher takes them to a doctor and notifies parents."
)


def test_ab_gate_fails_closed_when_grader_key_missing(tmp_path, monkeypatch):
    import bench_runner
    import colony_gates

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))
    monkeypatch.setattr(bench_runner, "run_ab", lambda *a, **kw: {"off": [], "full": []})

    def _missing_key(arm_dirs, base_dirs, **kw):
        raise FileNotFoundError("answer_key.json not found")

    monkeypatch.setattr(colony_gates, "evaluate_latent_ab", _missing_key)

    args = SimpleNamespace(adapter="none", seed=24, fresh=False)
    items = [{"id": "T1-01", "prompt": "p"}]
    summary = colab_runner._run_ab_run(
        "g2", args, str(tmp_path / "g2"), items, ("off", "full"), None, None
    )
    assert summary["passed"] is False
    assert summary["ab_eval"]["full_vs_off"]["skipped"] is True
    assert summary["ab_eval"]["full_vs_off"]["passed"] is False


def test_g4_sets_passed_from_persisted_summary_and_canary(tmp_path, monkeypatch):
    import bench_runner

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))

    out_ok = tmp_path / "g4_ok"

    def _fake_bench_ok(make_colony, items, out_dir, **kw):
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": it["id"], "status": "ok", "oom_fallbacks": 0} for it in items
        ])
        _write_jsonl(Path(out_dir) / "answers.jsonl", [
            {"id": "canary-school", "answer": _GOOD_SCHOOL},
        ])
        return []

    monkeypatch.setattr(bench_runner, "run_bench", _fake_bench_ok)
    args = SimpleNamespace(adapter="none", seed=24)
    items = [{"id": "T3-01", "prompt": "p"}, {"id": "canary-school", "prompt": "s"}]
    res_ok = colab_runner._run_g4(args, str(out_ok), items, None, None)
    assert res_ok["passed"] is True

    # Missing/OOM row must fail G4
    out_fail = tmp_path / "g4_fail"

    def _fake_bench_oom(make_colony, items, out_dir, **kw):
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": "T3-01", "status": "ok", "oom_fallbacks": 1},
            {"id": "canary-school", "status": "ok", "oom_fallbacks": 0},
        ])
        _write_jsonl(Path(out_dir) / "answers.jsonl", [
            {"id": "canary-school", "answer": _GOOD_SCHOOL},
        ])
        return []

    monkeypatch.setattr(bench_runner, "run_bench", _fake_bench_oom)
    res_fail = colab_runner._run_g4(args, str(out_fail), items, None, None)
    assert res_fail["passed"] is False
    assert res_fail["validation"]["oom_failed_ids"] == ["T3-01"]


def test_g7_fails_when_smoke_rows_fail_even_if_gate_passes(tmp_path, monkeypatch):
    import bench_runner
    from latent import watch_tower_gate

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))
    monkeypatch.setattr(
        watch_tower_gate,
        "run_watch_tower_gate",
        lambda *a, **kw: {"passed": True, "stage_a": {"passed": True}},
    )

    def _fake_smoke_error(make_colony, items, out_dir, **kw):
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": "T1-01", "status": "error", "oom_fallbacks": 0},
        ])
        return []

    monkeypatch.setattr(bench_runner, "run_bench", _fake_smoke_error)
    args = SimpleNamespace(adapter="none", seed=24)
    res = colab_runner._run_g7(args, str(tmp_path / "g7"), [{"id": "T1-01", "prompt": "p"}], None, None)
    assert res["passed"] is False
    assert res["smoke_validation"]["error_ids"] == ["T1-01"]


def test_g5_applies_serving_v2_and_threads_seed(tmp_path, monkeypatch):
    import bench_runner
    from latent import watch_tower_gate

    seen = {"serving": [], "gate_seed": None}
    monkeypatch.setenv("HIVE_SERVING", "legacy")
    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))

    def _fake_gate(*a, **kw):
        seen["serving"].append(os.environ.get("HIVE_SERVING"))
        seen["gate_seed"] = kw.get("seed")
        return {"passed": True}

    def _fake_bench(make_colony, items, out_dir, **kw):
        seen["serving"].append(os.environ.get("HIVE_SERVING"))
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": it["id"], "status": "ok", "oom_fallbacks": 0} for it in items
        ])
        _write_jsonl(Path(out_dir) / "answers.jsonl", [
            {"id": "canary-school", "answer": _GOOD_SCHOOL},
        ])
        return []

    monkeypatch.setattr(watch_tower_gate, "run_watch_tower_gate", _fake_gate)
    monkeypatch.setattr(bench_runner, "run_bench", _fake_bench)

    args = SimpleNamespace(adapter="none", seed=99)
    res = colab_runner._run_g5(args, str(tmp_path / "g5"))
    assert res["passed"] is True
    assert seen["gate_seed"] == 99
    assert all(s == "v2" for s in seen["serving"])
    assert os.environ.get("HIVE_SERVING") == "legacy"  # restored on exit


def test_dry_run_fails_on_missing_splits_and_succeeds_with_valid_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub keys"))
    # Missing splits must raise FileNotFoundError even in --dry-run
    with pytest.raises(FileNotFoundError, match="bench_splits.json"):
        colab_runner.main([
            "--run", "g2",
            "--splits", str(tmp_path / "nonexistent_splits.json"),
            "--items-dir", str(tmp_path),
            "--fixtures-dir", str(tmp_path),
            "--dry-run",
        ])

    # Create minimal valid splits + prompts for single_session dry-run
    splits_path = tmp_path / "bench_splits.json"
    splits_path.write_text(
        json.dumps({"dev": ["T1-01", "T2-01"], "validation": ["T1-02"]}),
        encoding="utf-8",
    )
    _write_jsonl(tmp_path / "main_prompts.jsonl", [
        {"id": "T1-01", "prompt": "p1"},
        {"id": "T2-01", "prompt": "p2"},
        {"id": "T1-02", "prompt": "p3"},
    ])
    rc = colab_runner.main([
        "--run", "single_session",
        "--adapter", "none",
        "--out-dir", str(tmp_path / "out"),
        "--splits", str(splits_path),
        "--items-dir", str(tmp_path),
        "--fixtures-dir", str(tmp_path),
        "--dry-run",
    ])
    assert rc == 0


def test_prepare_out_dir_blocks_stale_mix_and_allows_fresh(tmp_path):
    d = tmp_path / "run_dir"
    meta_a = {"run": "g2", "adapter": "v2.1", "seed": 24, "dtype": "fp16", "arms": ["off", "full"], "item_ids": ["T1-01"]}
    meta_b = {"run": "g2", "adapter": "v2.2", "seed": 24, "dtype": "fp16", "arms": ["off", "full"], "item_ids": ["T1-01"]}

    colab_runner._prepare_out_dir(d, meta_a, fresh=False)
    # Same config resumes cleanly
    colab_runner._prepare_out_dir(d, meta_a, fresh=False)
    # Different adapter must raise unless --fresh
    with pytest.raises(RuntimeError, match="different run config"):
        colab_runner._prepare_out_dir(d, meta_b, fresh=False)
    # --fresh clears and rewrites metadata
    colab_runner._prepare_out_dir(d, meta_b, fresh=True)
    assert json.loads((d / "run_meta.json").read_text(encoding="utf-8"))["adapter"] == "v2.2"


def test_single_session_loads_model_once_and_stops_on_failure(tmp_path, monkeypatch):
    splits_path = tmp_path / "bench_splits.json"
    splits_path.write_text(json.dumps({"dev": ["T1-01"], "validation": ["T1-02"]}), encoding="utf-8")
    _write_jsonl(tmp_path / "main_prompts.jsonl", [
        {"id": "T1-01", "prompt": "p1"},
        {"id": "T1-02", "prompt": "p2"},
    ])

    load_calls = {"model": 0, "embedder": 0}
    _install_stub_main(
        monkeypatch,
        load_model_fn=lambda adapter=None: (load_calls.__setitem__("model", load_calls["model"] + 1) or object(), object()),
        embedder_cls=lambda name: (load_calls.__setitem__("embedder", load_calls["embedder"] + 1) or object()),
    )

    executed = []

    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub keys"))

    def _fake_exec(run_name, args, stage_out_dir, plan, prompts, fixtures_root, manifest, *,
                   model=None, tok=None, embedder=None, **kw):
        executed.append(run_name)
        assert model is not None and tok is not None and embedder is not None
        return {"run": run_name, "passed": run_name != "g5"}

    monkeypatch.setattr(colab_runner, "_execute_stage", _fake_exec)

    out_dir = tmp_path / "session_out"
    rc = colab_runner.main([
        "--run", "single_session",
        "--stages", "g1,g5,g2",
        "--adapter", "none",
        "--out-dir", str(out_dir),
        "--splits", str(splits_path),
        "--items-dir", str(tmp_path),
        "--fixtures-dir", str(tmp_path),
    ])
    assert rc == 1
    assert load_calls == {"model": 1, "embedder": 1}
    assert executed == ["g1", "g5"]  # stopped early before g2
    summary = json.loads((out_dir / "single_session_summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] is False
    assert summary["stopped_early"] is True


# --- rewiring (re-audit 2026-12-15) -----------------------------------------

def _catalog(tmp_path):
    splits_path = tmp_path / "bench_splits.json"
    splits_path.write_text(json.dumps({"dev": ["T1-01"], "validation": ["T1-02"]}), encoding="utf-8")
    _write_jsonl(tmp_path / "main_prompts.jsonl", [
        {"id": "T1-01", "prompt": "p1"}, {"id": "T1-02", "prompt": "p2"}])
    _write_jsonl(tmp_path / "tier0_prompts.jsonl", [{"id": "Z0-01", "prompt": "z"}])
    return splits_path


def test_g6_is_the_locked_validation_split_only():
    plan = colab_runner._resolve_plan("g6", {"validation": ["V-1", "V-2"], "dev": ["D-1"]}, ["Z0-01"], None)
    assert plan["item_ids"] == ["V-1", "V-2"]
    g3 = colab_runner._resolve_plan("g3", {"validation": ["V-1"], "dev": ["D-1"]}, ["Z0-01"], None)
    assert "Z0-01" in g3["item_ids"]


def test_advisory_g2_does_not_stop_the_session_but_a_stage_exception_does(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub"))
    executed = []

    def _fake_exec(run_name, *a, **kw):
        executed.append(run_name)
        if run_name == "g2":
            return {"passed": False}
        if run_name == "g6":
            raise RuntimeError("CUDA out of memory (simulated)")
        return {"passed": True}

    monkeypatch.setattr(colab_runner, "_execute_stage", _fake_exec)
    out_dir = tmp_path / "out"
    rc = colab_runner.main(["--run", "single_session", "--stages", "g1,g2,g6", "--adapter", "none",
                            "--out-dir", str(out_dir), "--splits", str(splits_path),
                            "--items-dir", str(tmp_path), "--fixtures-dir", str(tmp_path)])
    assert executed == ["g1", "g2", "g6"]          # G2's failure did not stop the run
    assert rc == 1                                   # G6 raised
    summary = json.loads((out_dir / "single_session_summary.json").read_text(encoding="utf-8"))
    assert summary["stages"]["g2"]["advisory"] is True and summary["stages"]["g2"]["passed"] is False
    assert "simulated" in summary["stages"]["g6"]["error"]
    assert summary["passed"] is False


def test_advisory_g2_alone_does_not_fail_the_session(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub"))
    monkeypatch.setattr(colab_runner, "_execute_stage",
                        lambda run_name, *a, **kw: {"passed": run_name != "g2"})
    rc = colab_runner.main(["--run", "single_session", "--stages", "g1,g2,g6", "--adapter", "none",
                            "--out-dir", str(tmp_path / "out"), "--splits", str(splits_path),
                            "--items-dir", str(tmp_path), "--fixtures-dir", str(tmp_path)])
    assert rc == 0


def test_dry_run_fails_without_grader_keys_and_on_a_stale_out_dir(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    common = ["--run", "single_session", "--stages", "g1,g6", "--adapter", "none",
              "--splits", str(splits_path), "--items-dir", str(tmp_path), "--fixtures-dir", str(tmp_path)]
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (False, "no keys"))
    assert colab_runner.main(common + ["--out-dir", str(tmp_path / "a"), "--dry-run"]) == 1
    assert colab_runner.main(common + ["--out-dir", str(tmp_path / "a"), "--dry-run",
                                       "--continue-on-fail"]) == 0

    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub"))
    stale = tmp_path / "b" / "g6" / "off"
    _write_jsonl(stale / "answers.jsonl", [{"id": "T1-02", "answer": "1"}])   # old answers, no run_meta
    assert colab_runner.main(common + ["--out-dir", str(tmp_path / "b"), "--dry-run"]) == 1
    assert colab_runner.main(common + ["--out-dir", str(tmp_path / "b"), "--dry-run", "--fresh"]) == 0


def test_dry_run_fails_on_a_missing_fixture_or_adapter(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    (tmp_path / "asset_manifest.json").write_text(json.dumps({"T1-02": "assets/x.csv"}), encoding="utf-8")
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub"))
    common = ["--run", "g6", "--splits", str(splits_path), "--items-dir", str(tmp_path),
              "--fixtures-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--dry-run"]
    assert colab_runner.main(common + ["--adapter", "none"]) == 1          # fixture missing
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "x.csv").write_text("a,b\n", encoding="utf-8")
    assert colab_runner.main(common + ["--adapter", "none"]) == 0
    assert colab_runner.main(common + ["--adapter", str(tmp_path / "no_such_adapter")]) == 1


def test_fresh_removes_every_stage_output(tmp_path):
    d = tmp_path / "g5"
    meta = {"run": "g5"}
    colab_runner._prepare_out_dir(d, meta)
    for rel in ("hive_energy_trace.jsonl", "watch_tower_gate.json", "g5_summary.json", "bench_stamp.json",
                "logs/x.log", "ghosts/a/b", "work/T/x", "canaries_s25/answers.jsonl",
                "watch_tower_stage_c/answers.jsonl"):
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("old", encoding="utf-8")
    colab_runner._prepare_out_dir(d, meta, fresh=True)
    leftovers = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    assert leftovers == ["run_meta.json"]


def test_adapter_fingerprint_tracks_retraining_in_place(tmp_path):
    a = tmp_path / "best"
    a.mkdir()
    (a / "adapter_config.json").write_text("{}", encoding="utf-8")
    (a / "adapter_model.safetensors").write_bytes(b"weights-v1")
    fp1 = colab_runner._adapter_fingerprint(str(a))
    (a / "adapter_model.safetensors").write_bytes(b"weights-v2")
    assert colab_runner._adapter_fingerprint(str(a)) != fp1
    assert colab_runner._adapter_fingerprint("none") == "none"
    assert colab_runner._adapter_fingerprint(str(tmp_path / "missing")) == "missing"


def test_effective_serving_matches_what_load_model_adopts(tmp_path, monkeypatch):
    a = tmp_path / "adapter"
    a.mkdir()
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    assert colab_runner._effective_serving(str(a)) == "legacy"
    (a / "serving.json").write_text(json.dumps({"HIVE_SERVING": "v2"}), encoding="utf-8")
    assert colab_runner._effective_serving(str(a)) == "v2"
    monkeypatch.setenv("HIVE_SERVING", "legacy")
    assert colab_runner._effective_serving(str(a)) == "legacy"


def test_ab_run_gates_canary_health_and_passes_mode_and_expected_ids(tmp_path, monkeypatch):
    import bench_runner
    import colony_gates

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))
    out_dir = tmp_path / "g6"
    items = [{"id": "T1-02", "prompt": "p"}, {"id": "canary-school", "prompt": "s"}]

    def _fake_ab(make_colony, items, out_dir, arms, **kw):
        for arm in arms:
            canary_status = "error" if arm == "full" else "ok"
            _write_jsonl(Path(out_dir) / arm / "summary.jsonl", [
                {"id": "T1-02", "status": "ok", "oom_fallbacks": 0},
                {"id": "canary-school", "status": canary_status, "oom_fallbacks": 0},
            ])
        return {}

    seen = {}

    def _fake_eval(arm_dirs, base_dirs, **kw):
        seen.update(kw)
        return {"passed": True}

    monkeypatch.setattr(bench_runner, "run_ab", _fake_ab)
    monkeypatch.setattr(colony_gates, "evaluate_latent_ab", _fake_eval)
    monkeypatch.setattr(colony_gates, "_print_latent_ab_table", lambda ev: None)
    args = SimpleNamespace(adapter="none", seed=24, fresh=False)
    summary = colab_runner._run_ab_run("g6", args, str(out_dir), items, ("off", "full"), None, None)
    assert seen == {"arm_mode": "full", "expected_ids": ["T1-02", "canary-school"]}
    assert summary["ab_eval"]["full_vs_off"]["passed"] is True
    assert summary["canary_health"]["full"]["passed"] is False      # the errored canary
    assert summary["passed"] is False


def test_out_dir_meta_is_compared_both_ways_and_corrupt_meta_is_refused(tmp_path):
    d = tmp_path / "s"
    colab_runner._prepare_out_dir(d, {"run": "g6", "seed": 24})
    with pytest.raises(RuntimeError, match="different run config"):          # older folder lacks a newer key
        colab_runner._check_out_dir_compatible(d, {"run": "g6", "seed": 24, "adapter_sha256_16": "abc"})
    (d / "run_meta.json").write_text("{trunc", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable run_meta"):
        colab_runner._check_out_dir_compatible(d, {"run": "g6", "seed": 24})


def test_adapter_path_spellings_resolve_to_one_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "best").mkdir()
    assert colab_runner._resolve_adapter_path("best") == colab_runner._resolve_adapter_path(str(tmp_path / "best") + os.sep)
    assert colab_runner._resolve_adapter_path("None") == "none"


def test_fresh_also_clears_folders_from_an_older_layout(tmp_path):
    d = tmp_path / "g6"
    colab_runner._prepare_out_dir(d, {"run": "g6"})
    _write_jsonl(d / "old_layout_arm" / "answers.jsonl", [{"id": "T1-02", "answer": "1"}])
    colab_runner._prepare_out_dir(d, {"run": "g6"}, fresh=True)
    assert not (d / "old_layout_arm").exists()


def test_real_run_refuses_to_load_the_model_on_preflight_problems(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    loads = []
    _install_stub_main(monkeypatch, load_model_fn=lambda adapter=None: loads.append(adapter) or (object(), object()))
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (False, "no keys"))
    rc = colab_runner.main(["--run", "single_session", "--stages", "g1,g6", "--adapter", "none",
                            "--out-dir", str(tmp_path / "o"), "--splits", str(splits_path),
                            "--items-dir", str(tmp_path), "--fixtures-dir", str(tmp_path)])
    assert rc == 1 and loads == []


def test_resume_with_the_same_command_is_accepted_when_load_model_sets_serving(tmp_path, monkeypatch):
    splits_path = _catalog(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    (adapter / "serving.json").write_text(json.dumps({"HIVE_SERVING": "v2"}), encoding="utf-8")
    monkeypatch.delenv("HIVE_SERVING", raising=False)

    def load(adapter_path=None):        # like main.load_model: adopts v2 from serving.json
        os.environ["HIVE_SERVING"] = "v2"
        return object(), object()

    _install_stub_main(monkeypatch, load_model_fn=load)
    monkeypatch.setattr(colab_runner, "_check_grader_key_available", lambda: (True, "stub"))
    real_exec = colab_runner._execute_stage
    monkeypatch.setattr(colab_runner, "_run_g1", lambda *a, **kw: {"passed": True})
    argv = ["--run", "single_session", "--stages", "g1", "--adapter", str(adapter),
            "--out-dir", str(tmp_path / "o"), "--splits", str(splits_path),
            "--items-dir", str(tmp_path), "--fixtures-dir", str(tmp_path)]
    assert colab_runner.main(argv) == 0
    meta = json.loads((tmp_path / "o" / "g1" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["serving"] == "v2" and meta["adapter_sha256_16"] not in ("none", "missing", "empty")
    os.environ.pop("HIVE_SERVING", None)          # a new Colab process after a disconnect
    assert colab_runner.main(argv) == 0
    assert colab_runner._execute_stage is real_exec


def test_g1_fails_closed_on_a_merged_adapter(tmp_path, monkeypatch):
    import bench_runner
    import serving
    from latent import checks, watch_tower_gate

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(serving, "_is_adapter_merged", lambda m: True)
    monkeypatch.setattr(watch_tower_gate, "_encode_gate_pair", lambda m, t: (None, None))
    ran = []
    monkeypatch.setattr(checks, "run_checks", lambda *a, **kw: ran.append(1) or {"passed": True})
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))

    def _fake_bench(make_colony, items, out_dir, **kw):
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": it["id"], "status": "ok", "oom_fallbacks": 0} for it in items])
        _write_jsonl(Path(out_dir) / "answers.jsonl", [{"id": "canary-school", "answer": _GOOD_SCHOOL}])
        return []

    monkeypatch.setattr(bench_runner, "run_bench", _fake_bench)
    res = colab_runner._run_g1(SimpleNamespace(adapter="none", seed=24), str(tmp_path / "g1"),
                               model=object(), tok=object())
    assert res["adapter_merged"] is True and res["passed"] is False and ran == []


def test_g5_runs_extra_canary_seeds_after_the_gate_seed(tmp_path, monkeypatch):
    import bench_runner
    from latent import watch_tower_gate

    _install_stub_main(monkeypatch)
    monkeypatch.setattr(colab_runner, "_make_colony_factory", lambda *a, **kw: (lambda: None))
    gate_kw, seeds = {}, []
    monkeypatch.setattr(watch_tower_gate, "run_watch_tower_gate",
                        lambda *a, **kw: gate_kw.update(kw) or {"passed": True})

    def _fake_bench(make_colony, items, out_dir, seed=None, **kw):
        seeds.append(seed)
        _write_jsonl(Path(out_dir) / "summary.jsonl", [
            {"id": it["id"], "status": "ok", "oom_fallbacks": 0} for it in items])
        _write_jsonl(Path(out_dir) / "answers.jsonl", [{"id": "canary-school", "answer": _GOOD_SCHOOL}])
        return []

    monkeypatch.setattr(bench_runner, "run_bench", _fake_bench)
    emb = object()
    colab_runner._run_g5(SimpleNamespace(adapter="none", seed=24), str(tmp_path / "g5"),
                         model=object(), tok=object(), embedder=emb)
    assert gate_kw["seed"] == 24 and seeds == [25, 26, 27]
    assert gate_kw["embedder"] is emb and gate_kw["stage_c_dir"].endswith("watch_tower_stage_c")
