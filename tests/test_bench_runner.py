"""PATCH 70 (FINISH_PLAN.md M0): bench_runner -- splits, the colony's prompt,
resume, one failing item not ending the batch, and the files written."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bench_runner  # noqa: E402

ITEM = {"id": "T1-03", "tier": 1, "domain": "Electrical", "answer_type": "numeric", "unit": "mA",
        "text": ("An ideal 12 V DC source is connected across a 600 ohm resistor. What current "
                 "flows, in milliamperes?\n\nAccepted absolute error: at most 1e-06 mA. Return a "
                 "JSON object with id \"T1-03\" and answer set to a finite JSON number in the "
                 "stated units.")}
CHOICE = {"id": "T1-10", "tier": 1, "domain": "Software", "answer_type": "choice",
          "text": ("Which single test exposes the defect?\n\nReturn a JSON object with id \"T1-10\" "
                   "and answer set to the selected label A, B, C or D.")}


def test_colony_text_drops_only_the_format_sentence():
    assert bench_runner.colony_text(ITEM).endswith("Accepted absolute error: at most 1e-06 mA.")
    assert "JSON" not in bench_runner.colony_text(ITEM)
    assert bench_runner.colony_text(CHOICE) == "Which single test exposes the defect?"
    assert bench_runner.colony_text({"text": "Plan a picnic."}) == "Plan a picnic."


def test_a_choice_item_shows_its_options_on_one_line():
    item = {"id": "T4-11", "answer_type": "choice",
            "choices": {"B": "Notice Thursday 10:00.", "A": "No notice; no client report."},
            "text": ("Which pair is correct?\n\nReturn a JSON object with id \"T4-11\" and answer "
                     "set to the selected label A, B, C or D.")}
    from text_utils import request_asks
    text = bench_runner.colony_text(item)
    assert text == ("Which pair is correct?\n\nOptions: A) No notice; no client report; "
                    "B) Notice Thursday 10:00. Answer with the letter of the correct option.")
    assert request_asks(text) == ["Which pair is correct?"]


def test_the_tee_answers_stream_attributes():
    import io
    tee = bench_runner._Tee(io.StringIO(), io.StringIO())
    assert tee.isatty() is False


def test_splits_are_balanced_and_disjoint():
    prompts = {}
    for tier in (1, 2):
        for d in range(13):
            for k in range(2 if d < 2 else 1):
                pid = f"T{tier}-{d:02d}{k}"
                prompts[pid] = {"id": pid, "tier": tier, "domain": f"D{d}"}
    s = bench_runner.make_splits(prompts, dev_per_tier=10, seed=1)
    assert not set(s["dev"]) & set(s["validation"])
    for tier in (1, 2):
        dev = [p for p in s["dev"] if prompts[p]["tier"] == tier]
        assert len(dev) == 10 and len({prompts[p]["domain"] for p in dev}) == 10
    assert bench_runner.make_splits(prompts, seed=1) == s  # seeded


class _Graph:
    def __init__(self):
        self.tasks = {}


class _Colony:
    def __init__(self):
        self.verdict_counts = {"tier3_accept": 2}
        self.budget_remaining = 99


class _Orch:
    def __init__(self, answer=None, boom=False):
        self.answer, self.boom = answer, boom
        self.colony, self.task_graph, self.root_task_id = _Colony(), _Graph(), None
        self.spec = {"colony_budget": 500}
        self.abandoned_tasks, self.respawn_counts, self.live_agents = set(), {}, {}

    def run(self, text):
        print("colony saw:", text)
        if self.boom:
            raise RuntimeError("model fell over")
        return self.answer


def _rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_run_writes_answers_summary_and_logs(tmp_path):
    orchs = iter([_Orch(answer="The current is 20 mA."), _Orch(boom=True), _Orch(answer="B")])
    items = [ITEM, {"id": "T9-99", "text": "x"}, CHOICE]
    rows = bench_runner.run_bench(lambda: next(orchs), items, tmp_path)
    assert [r["status"] for r in rows] == ["ok", "error", "ok"]
    assert "model fell over" in rows[1]["error"]
    answers = _rows(tmp_path / "answers.jsonl")
    assert answers == [
        {"id": "T1-03", "answer": "The current is 20 mA."},
        {"id": "T1-10", "answer": "B"},
    ]
    summaries = _rows(tmp_path / "summary.jsonl")
    assert summaries[1]["status"] == "error" and "model fell over" in summaries[1]["error"]
    assert rows[0]["budget"] == 500 and rows[0]["tier3_accept"] == 2
    log = (tmp_path / "logs" / "T1-03.log").read_text(encoding="utf-8")
    assert "colony saw:" in log and "JSON" not in log.split("colony saw:")[1]
    assert "RuntimeError" in (tmp_path / "logs" / "T9-99.log").read_text(encoding="utf-8")


def test_resume_skips_answered_items(tmp_path):
    bench_runner.run_bench(lambda: _Orch(answer="20 mA"), [ITEM], tmp_path)
    calls = []

    def make():
        calls.append(1)
        return _Orch(answer="B")

    rows = bench_runner.run_bench(make, [ITEM, CHOICE], tmp_path)
    assert [r["id"] for r in rows] == ["T1-10"] and len(calls) == 1
    assert [a["id"] for a in _rows(tmp_path / "answers.jsonl")] == ["T1-03", "T1-10"]


def test_fixture_is_mounted_at_its_relative_path(tmp_path):
    root = tmp_path / "bench"
    (root / "fixtures" / "main").mkdir(parents=True)
    (root / "fixtures" / "main" / "reactor.json").write_text("{}", encoding="utf-8")
    item = {"id": "T5-04", "text": "Use the reactor data."}
    bench_runner.run_bench(lambda: _Orch(answer="ok"), [item], tmp_path / "out",
                           fixtures_root=root, manifest={"T5-04": "fixtures/main/reactor.json"})
    assert (tmp_path / "out" / "work" / "T5-04" / "fixtures" / "main" / "reactor.json").exists()


def test_committed_splits_cover_the_main_set():
    with open(os.path.join(os.path.dirname(bench_runner.__file__), "bench_splits.json"),
              encoding="utf-8") as f:
        s = json.load(f)
    assert len(s["dev"]) == 50 and len(s["validation"]) == 25
    assert not set(s["dev"]) & set(s["validation"])
    for pid in ("T1-03", "T2-11", "T3-14", "T4-11"):  # run 24's items are dev items
        assert pid in s["dev"]


class _LatentOrch(_Orch):
    def _build_latent_telemetry(self):
        return {
            "mode": "full",
            "latent_steps_total": 5,
            "text_think_tokens_total": 10,
            "kv_joins": 1,
            "kv_compressions": 0,
            "peak_kv_slots_gpu": 12,
            "peak_kv_slots_cpu": 0,
            "oom_fallbacks": 0,
            "tier3_accept_rate": 1.0,
            "forward_passes_total": 20,
            "peak_agent_kv_slots": 4,
        }


def test_summary_with_and_without_latent_telemetry():
    orch = _LatentOrch(answer="ok")
    row = bench_runner._summary(ITEM, orch, "ok", 1.0, 100.0)
    assert row["latent_mode"] == "full"
    assert row["latent_steps_total"] == 5

    orch_plain = _Orch(answer="ok")
    row_plain = bench_runner._summary(ITEM, orch_plain, "ok", 1.0, 100.0)
    assert "latent_mode" not in row_plain


def test_run_ab_arms_and_env_restoration(tmp_path):
    os.environ.pop("HIVE_LATENT", None)
    captured = {}

    def make():
        captured[os.environ.get("HIVE_LATENT")] = True
        return _Orch(answer="ok")

    res = bench_runner.run_ab(make, [ITEM], tmp_path, arms=("off", "full"))
    assert "off" in res and "full" in res
    assert (tmp_path / "off").exists()
    assert (tmp_path / "full").exists()
    assert captured.get("off") and captured.get("full")
    assert "HIVE_LATENT" not in os.environ


def test_merge_shards_checks_stamps_joins_traces_cleanly_and_skips_absent_thinker(tmp_path):
    s0, s1 = tmp_path / "s0", tmp_path / "s1"
    for sd, iid, seed in ((s0, "T1-03", 24), (s1, "T1-10", 24)):
        sd.mkdir()
        (sd / "answers.jsonl").write_text(json.dumps({"id": iid, "answer": "ok"}) + "\n", encoding="utf-8")
        (sd / "summary.jsonl").write_text(json.dumps({"id": iid, "status": "ok"}) + "\n", encoding="utf-8")
        (sd / "energy_trace.jsonl").write_text(json.dumps({"item_id": iid}), encoding="utf-8")  # no trailing \n
        (sd / bench_runner.RUN_STAMP_FILE).write_text(json.dumps({"seed": seed}), encoding="utf-8")
    out = tmp_path / "merged"
    assert bench_runner.merge_shards([ITEM, CHOICE], out, [s0, s1]) == []
    assert not (out / "thinker.jsonl").exists()
    trace_rows = [json.loads(l) for l in (out / "energy_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["item_id"] for r in trace_rows] == ["T1-03", "T1-10"]

    # Mismatched shard stamps must be refused
    (s1 / bench_runner.RUN_STAMP_FILE).write_text(json.dumps({"seed": 99}), encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="mismatch"):
        bench_runner.merge_shards([ITEM, CHOICE], tmp_path / "bad_merge", [s0, s1])



def test_run_ab_restores_env_when_an_arm_raises(tmp_path, monkeypatch):
    # run_bench swallows per-item errors, so make the arm itself raise to
    # exercise run_ab's finally (a colony raising would not reach it).
    import pytest
    monkeypatch.setenv("HIVE_LATENT", "kv")
    monkeypatch.setenv("HIVE_LATENT_EXECUTOR_MODE", "off")

    def boom(*a, **kw):
        assert os.environ["HIVE_LATENT"] == "full"
        assert "HIVE_LATENT_EXECUTOR_MODE" not in os.environ
        raise RuntimeError("arm failed")

    monkeypatch.setattr(bench_runner, "run_bench", boom)
    with pytest.raises(RuntimeError, match="arm failed"):
        bench_runner.run_ab(lambda: None, [ITEM], tmp_path, arms=("full",))
    assert os.environ["HIVE_LATENT"] == "kv"
    assert os.environ["HIVE_LATENT_EXECUTOR_MODE"] == "off"


def test_run_ab_arms_run_uniform_without_the_executor_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HIVE_LATENT_EXECUTOR_MODE", "off")
    seen = []

    def make():
        seen.append((os.environ.get("HIVE_LATENT"), os.environ.get("HIVE_LATENT_EXECUTOR_MODE")))
        return _Orch(answer="ok")

    bench_runner.run_ab(make, [ITEM], tmp_path, arms=("off", "full"))
    assert seen == [("off", None), ("full", None)]
    assert os.environ["HIVE_LATENT_EXECUTOR_MODE"] == "off"


def test_run_bench_refuses_to_resume_under_a_different_config(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("HIVE_LATENT", "full")
    bench_runner.run_bench(lambda: _Orch(answer="ok"), [ITEM], tmp_path)
    stamp = json.loads((tmp_path / bench_runner.RUN_STAMP_FILE).read_text(encoding="utf-8"))
    assert stamp["HIVE_LATENT"] == "full"
    # Same config: resumes (nothing new to run)
    assert bench_runner.run_bench(lambda: _Orch(answer="ok"), [ITEM], tmp_path) == []
    monkeypatch.setenv("HIVE_LATENT", "off")
    with pytest.raises(RuntimeError, match="different config"):
        bench_runner.run_bench(lambda: _Orch(answer="ok"), [ITEM, CHOICE], tmp_path)
    with pytest.raises(RuntimeError, match="different config"):
        bench_runner.run_bench(lambda: _Orch(answer="ok"), [ITEM], tmp_path, seed=7)


def test_a_missing_fixture_is_one_items_error_not_the_end_of_the_batch(tmp_path):
    manifest = {ITEM["id"]: "assets/missing.csv"}
    rows = bench_runner.run_bench(lambda: _Orch(answer="ok"), [ITEM, CHOICE], tmp_path / "out",
                                  fixtures_root=str(tmp_path / "fixtures"), manifest=manifest)
    by_id = {r["id"]: r for r in rows}
    assert by_id[ITEM["id"]]["status"] == "error"
    assert "fixture mount failed" in by_id[ITEM["id"]]["error"]
    assert by_id[CHOICE["id"]]["status"] == "ok"



def test_run_stamp_normalises_equivalent_spellings(monkeypatch):
    for k in list(os.environ):
        if k.startswith("HIVE_"):
            monkeypatch.delenv(k, raising=False)
    a = bench_runner._run_stamp(24)
    monkeypatch.setenv("HIVE_LATENT", "OFF")
    monkeypatch.setenv("HIVE_DTYPE", "float16")
    monkeypatch.setenv("HIVE_ENTITY_NOTE", "0")
    monkeypatch.setenv("HIVE_SERVING", "legacy")
    assert bench_runner._run_stamp(24) == a
    import torch
    if not torch.cuda.is_available():
        monkeypatch.setenv("HIVE_DTYPE", "auto")      # resolves to fp16 without a GPU
        assert bench_runner._run_stamp(24) == a
    monkeypatch.setenv("HIVE_LATENT_STEPS_EXECUTOR", "8")     # any HIVE_LATENT* knob counts
    assert bench_runner._run_stamp(24) != a


def test_heal_jsonl_and_done_ids_accept_str_path_and_unicode_line_separators(tmp_path):
    p = tmp_path / "answers.jsonl"
    # Non-existent str path must return empty set without AttributeError
    assert bench_runner._done_ids(str(p)) == set()
    # ensure_ascii=False writes U+2028 / U+2029 literally inside the JSON string
    bench_runner._append(p, {"id": "T3-01", "answer": "line1\u2028line2\u2029end"})
    bench_runner._upsert_jsonl(str(p), {"id": "T3-02", "answer": "ok"})
    assert bench_runner._done_ids(str(p)) == {"T3-01", "T3-02"}
    rows = bench_runner._heal_jsonl(str(p))
    assert [r["id"] for r in rows] == ["T3-01", "T3-02"]
    assert rows[0]["answer"] == "line1\u2028line2\u2029end"

