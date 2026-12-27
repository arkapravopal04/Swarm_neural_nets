"""
bench_runner.py -- PATCH 70 (FINISH_PLAN.md M0). Runs the colony over a list
of Reasoning Benchmark v2 items and keeps everything on disk.

    run_bench(make_colony, items, out_dir)

  make_colony()  -> a fresh Orchestrator, built by the caller (the notebook
                    holds the loaded model). Called once per item, so no item
                    sees another's task graph, budget or failure memory.
  items          -> prompt rows ({"id", "text", ...}); canaries are rows too.
  out_dir        -> runs/<run_id>/ with
                      answers.jsonl   {"id", "answer", "unit"} -- the colony's
                                      final text; hive_grader.py parses it
                      summary.jsonl   one score-free row per item
                      logs/<id>.log   everything the item printed
                      work/<id>/      the item's fixture, at its relative path

Resumable: an item already in answers.jsonl is skipped, so a session that
dies at item 40 restarts at 41. An item that raises is recorded with status
"error" and the batch goes on. Grading is local, with hive_grader.py, against
keys that never reach Kaggle.

Not here yet (later M0 / M2): the structured event recorder, tier 0 with the
tool registry disabled, and an answer taken from the tool output.
"""
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

# The two everyday prompts every run keeps as answer-quality checks.
CANARIES = [
    {"id": "canary-garden", "canary": True,
     "text": ("A community garden has 12 plots and 20 members who want one, decide how to "
              "allocate plots fairly, set a yearly fee so that 9,000 rupees of costs are "
              "covered, split watering duty across the summer months, and decide what to do "
              "with members who stop tending their plot.")},
    {"id": "canary-school", "canary": True,
     "text": ("A school is taking 45 students and 5 teachers on a 3-day trip with a budget of "
              "180,000 rupees. Choose between a bus that costs 40,000 rupees in total and a "
              "train at 900 rupees per person, plan meals so that each day stays under 15,000 "
              "rupees, split the students into groups with one teacher each, and decide what "
              "to do if a student falls ill during the trip.")},
]


# The export's output-format sentence ("Return a JSON object with id ... and
# answer set to ..."). The runner writes the JSON itself, and the word JSON
# alone switched every item's software-framing guard off.
_FORMAT_SENTENCE_RE = re.compile(
    r"\s*Return a JSON object with id \"[^\"]+\" and [^\n]*?\.(?=\s*$|\s*\n)")


def colony_text(item):
    """The prompt the colony sees: the item's text without the format
    sentence. Tolerance and unit sentences stay. A choice item's options live
    in a separate field, so they are added here, on one line (each line of a
    request can become a request part)."""
    text = _FORMAT_SENTENCE_RE.sub("", item["text"]).rstrip()
    choices = item.get("choices")
    if choices:
        options = "; ".join(f"{k}) {str(v).rstrip('. ')}" for k, v in sorted(choices.items()))
        text += f"\n\nOptions: {options}. Answer with the letter of the correct option."
    return text


def load_prompts(path):
    """Prompt rows from a candidate export (JSONL), by id."""
    with open(path, encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}


def make_splits(prompts, dev_per_tier=10, seed=24):
    """{"dev": [...], "validation": [...]} for main tiers 1-5, balanced by
    domain: each tier fills `dev` with distinct domains prioritized toward domains
    that already have validation coverage so every domain reaches validation."""
    rng = random.Random(seed)
    out = {"seed": seed, "dev": [], "validation": []}
    val_domain_counts = {}
    for tier in sorted({r["tier"] for r in prompts.values()}):
        by_domain = {}
        for r in sorted(prompts.values(), key=lambda r: r["id"]):
            if r["tier"] == tier:
                by_domain.setdefault(r["domain"], []).append(r["id"])
        domains = sorted(by_domain)
        rng.shuffle(domains)
        # Prefer putting domains with higher validation counts into dev first so
        # underrepresented domains remain available for validation.
        domains.sort(key=lambda d: -val_domain_counts.get(d, 0))
        for ids in by_domain.values():
            rng.shuffle(ids)
        dealt = []
        while any(by_domain.values()):
            for d in domains:
                if by_domain[d]:
                    dealt.append(by_domain[d].pop())
        dev_ids = dealt[:dev_per_tier]
        val_ids = dealt[dev_per_tier:]
        for vid in val_ids:
            dom = prompts[vid]["domain"]
            val_domain_counts[dom] = val_domain_counts.get(dom, 0) + 1
        out["dev"] += sorted(dev_ids)
        out["validation"] += sorted(val_ids)
    return out


class _Tee:
    """Writes to the item's log file and to the real stdout."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.log.write(s)
        return self.stream.write(s)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):  # encoding, isatty, fileno: the real stream's
        return getattr(self.stream, name)


def _heal_jsonl(path, id_key="id"):
    """Load valid JSONL rows, healing a truncated final line or missing trailing newline."""
    path = Path(path)
    if not path.exists():
        return []
    # Iterate lines (not str.splitlines()) so Unicode line separators (\u2028/\u2029)
    # inside ensure_ascii=False JSON strings are never split mid-object.
    with open(path, encoding="utf-8-sig") as f:
        raw_lines = list(f)
    kept_lines, rows = [], []
    repaired = False
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if id_key is not None and not isinstance(row, dict):
                raise TypeError("expected JSON object")
            if id_key is not None and id_key not in row:
                raise KeyError(id_key)
        except (ValueError, KeyError, TypeError):
            if idx == len(raw_lines) - 1 or all(not l.strip() for l in raw_lines[idx + 1:]):
                repaired = True
                break
            raise
        if not line.endswith("\n"):
            repaired = True
            line = line + "\n"
        kept_lines.append(line)
        rows.append(row)
    if repaired:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(kept_lines)
    return rows


def _done_ids(answers_path):
    return {r["id"] for r in _heal_jsonl(answers_path, id_key="id")}


def _upsert_jsonl(path, row, id_key="id"):
    """Append row, or replace an existing row with the same id (e.g. error retried on resume)."""
    path = Path(path)
    rows = _heal_jsonl(path, id_key=id_key) if path.exists() else []
    rid = row.get(id_key)
    if any(r.get(id_key) == rid for r in rows):
        updated = [row if r.get(id_key) == rid else r for r in rows]
        with open(path, "w", encoding="utf-8") as f:
            for item in updated:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return
    _append(path, row)


def _append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _summary(item, orch, status, seconds, peak_mb, error=None):
    """Score-free numbers for one item (FINISH_PLAN.md ground rules)."""
    colony = getattr(orch, "colony", None)
    counts = dict(getattr(colony, "verdict_counts", {}) or {})
    spec = getattr(orch, "spec", None) or {}
    root = getattr(orch, "task_graph", None)
    root_task = root.tasks.get(orch.root_task_id) if root is not None and orch.root_task_id else None
    return {
        "id": item["id"], "tier": item.get("tier"), "canary": bool(item.get("canary")),
        "status": status, "error": error,
        "root_status": getattr(root_task, "status", None),
        "seconds": round(seconds, 1), "peak_vram_mb": peak_mb,
        "budget": spec.get("colony_budget"),
        "energy_left": getattr(colony, "budget_remaining", None),
        "abandoned": len(getattr(orch, "abandoned_tasks", ()) or ()),
        "respawns": sum((getattr(orch, "respawn_counts", {}) or {}).values()),
        "tier3_accept": counts.get("tier3_accept", 0),
        "tier3_reject": counts.get("tier3_reject", 0),
        "tier3_no_verdict": counts.get("tier3_no_verdict", 0),
        "tier3_asked_again": counts.get("tier3_asked_again", 0),
        "tier3_second_look": counts.get("tier3_second_look", 0),                  # J-10
        "tier3_second_look_reject": counts.get("tier3_second_look_reject", 0),
        "tier3_same_report": counts.get("tier3_same_report", 0),
        "root_gate": counts.get("root_gate_accepted", 0),
        "arith_dispute": counts.get("tier3_arith_dispute", 0),
        "live_agents_at_end": len(getattr(orch, "live_agents", {}) or {}),
        # P1: how the root split the request (1 = a single question passed
        # down whole, R4), and which roles it asked for -- over all of the
        # root's attempts, so read it with root_respawns.
        "root_children": ([getattr(t, "required_role", None) for t in root.tasks.values()
                           if getattr(t, "parent_task_id", None) == orch.root_task_id]
                          if root is not None and getattr(orch, "root_task_id", None) is not None else []),
        "root_respawns": (getattr(orch, "respawn_counts", {}) or {}).get(getattr(orch, "root_task_id", None), 0),
        "tool_calls": getattr(orch, "tool_calls_executed", 0),
        # A script stopped by the clock can finish on a faster machine: the one
        # thing in a run its seed does not fix.
        "tool_timeouts": counts.get("tool_timeout", 0),
        # Real tokens and seconds per kind of call. "budget" and "energy_left"
        # above are not GPU cost.
        "usage": orch.usage.summary() if hasattr(getattr(orch, "usage", None), "summary") else {},
        **_thinker_fields(orch),
        **(_safe_latent_telemetry(orch)),
    }


def _safe_latent_telemetry(orch):
    if orch is not None and callable(getattr(orch, "_build_latent_telemetry", None)):
        try:
            res = orch._build_latent_telemetry()
            if isinstance(res, dict):
                t = dict(res)
                latent_mode = t.get("latent_mode") or t.get("mode")
                if latent_mode is not None:
                    t["latent_mode"] = latent_mode
                return t
        except Exception as e:
            print(f"[bench_runner] WARNING: _build_latent_telemetry failed: {type(e).__name__}: {e}")
            return {"telemetry_error": f"{type(e).__name__}: {e}"}
    return {}


def _thinker_fields(orch):
    """THINK_FIRST.md P4: who settled the item, and the thinker's own best
    answer (the gate's compute-matched baseline). Empty without a thinker."""
    result = getattr(orch, "thinker_result", None)
    if result is None:
        return {}
    runs = result.get("runs") or []
    return {
        "resolved_by": getattr(orch, "resolved_by", None),
        "thinker_error": result.get("error"),
        "thinker_seconds": result.get("seconds"),
        "thinker_n": result.get("n"),
        "thinker_answers": [r.get("answer") for r in runs],
        "thinker_capped": [r.get("capped") for r in runs],
        "thinker_tokens": [r.get("tokens") for r in runs],
        "fallback_answer": result.get("fallback_line"),
        "plan_source": result.get("plan_source"),
        # Set when the thinker's answer shipped instead of the colony's.
        "colony_answer": getattr(orch, "colony_answer", None),
        "colony_error": getattr(orch, "colony_error", None),
    }


def _mount_fixture(item, fixtures_root, manifest, work):
    rel = (manifest or {}).get(item["id"])
    if not rel or not fixtures_root:
        return None
    src = Path(fixtures_root) / rel
    dst = work / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


# Env settings that change what a run measures. A folder answered under one
# set must not be resumed under another: the answers would silently mix.
# Every HIVE_LATENT* knob (steps per role, think mode, top-k/p, stop_cos, ...)
# is included by prefix; values are normalised so equivalent spellings match.
_STAMP_ENV_KEYS = (
    "HIVE_SERVING", "HIVE_DTYPE", "HIVE_ADAPTER_PATH", "HIVE_ENTITY_NOTE", "HIVE_BASE_REVISION",
    "HIVE_BUDGET_OVERRIDE", "HIVE_THINK_FALLBACK",
)
_STAMP_ENV_PREFIXES = ("HIVE_LATENT", "HIVE_JUDGE_THINK")
RUN_STAMP_FILE = "bench_stamp.json"


def _stamp_value(key, raw):
    v = (raw or "").strip()
    if key == "HIVE_ADAPTER_PATH":
        return os.path.normpath(os.path.abspath(v)) if v and v.lower() != "none" else v.lower()
    v = v.lower()
    if key == "HIVE_LATENT":
        return v or "off"
    if key == "HIVE_LATENT_KV_COMPRESS":
        return "" if v in ("", "drop") else v
    if key == "HIVE_DTYPE":
        if v == "auto":   # record what main.load_model resolves it to
            try:
                import torch
                if torch.cuda.is_available():
                    try:
                        native = torch.cuda.is_bf16_supported(including_emulation=False)
                    except TypeError:
                        native = torch.cuda.get_device_capability()[0] >= 8
                    return "bf16" if native else "fp16"
            except Exception:
                pass
            return "fp16"
        return {"": "fp16", "float16": "fp16", "bfloat16": "bf16"}.get(v, v)
    if key == "HIVE_SERVING":
        return v or "legacy"   # unset serves legacy (serving.is_v2)
    if key == "HIVE_ENTITY_NOTE":
        return v or "0"
    if key == "HIVE_THINK_FALLBACK":
        return "0" if v in ("0", "false", "off", "no") else "1"   # thinker.ship_fallback
    if key == "HIVE_JUDGE_THINK":
        return "1" if v in ("1", "true", "on", "yes") else ""
    return v


def _run_stamp(seed):
    keys = set(_STAMP_ENV_KEYS) | {"HIVE_LATENT"}
    keys |= {k for k in os.environ if k.startswith(_STAMP_ENV_PREFIXES)}
    # The judge-think settings only shape a run when the thinking judge is
    # actually on (serving.judge_thinking: v2 serving and HIVE_JUDGE_THINK on).
    # Otherwise leave them out, so an off run matches a stamp from before them.
    judge_think_on = (
        (os.environ.get("HIVE_SERVING") or "legacy").strip().lower() == "v2"
        and _stamp_value("HIVE_JUDGE_THINK", os.environ.get("HIVE_JUDGE_THINK")) == "1"
    )
    if not judge_think_on:
        keys = {k for k in keys if not k.startswith("HIVE_JUDGE_THINK")}
    stamp = {}
    for k in sorted(keys):
        v = _stamp_value(k, os.environ.get(k))
        if v or k in _STAMP_ENV_KEYS or k == "HIVE_LATENT":
            stamp[k] = v
    stamp["seed"] = int(seed)
    stamp["item_seed"] = "sha256(seed:id)"
    return stamp


def _check_run_stamp(out, seed, *, resuming):
    """Write out/bench_stamp.json; refuse to resume a folder whose stamp differs."""
    path = Path(out) / RUN_STAMP_FILE
    new = _run_stamp(seed)
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if resuming and old is not None and old != new:
            diff = {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if old.get(k) != new.get(k)}
            raise RuntimeError(
                f"{out} holds answers from a different config {diff}; "
                "use a fresh out_dir instead of resuming")
        if resuming and old is None:
            raise RuntimeError(f"{out}: unreadable {RUN_STAMP_FILE}; use a fresh out_dir")
    elif resuming:
        print(f"[bench] WARNING: {out} has answers but no {RUN_STAMP_FILE} (older run); "
              "resuming on trust -- prefer a fresh out_dir.")
    path.write_text(json.dumps(new, indent=1, sort_keys=True), encoding="utf-8")


def item_seed(seed, item_id):
    """One item's seed, from the run seed and the item's id. It used to be
    seed*1000 + the item's place in the list, so a subset or a reordered list
    ran the same item on another seed."""
    digest = hashlib.sha256(f"{int(seed)}:{item_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def run_bench(make_colony, items, out_dir, fixtures_root=None, manifest=None, seed=24, shard=None):
    """Run every item not yet answered in out_dir. Returns the summary rows
    written this call. shard=(k, n) runs only every n-th item from the k-th,
    for one worker per GPU. An item's seed comes from its id (item_seed), so
    shards, subsets and reordered lists all give it the same one."""
    if shard is not None and not 0 <= shard[0] < shard[1]:
        raise ValueError(f"shard={shard!r}: expected (k, n) with 0 <= k < n")
    out = Path(out_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    answers_path, summary_path = out / "answers.jsonl", out / "summary.jsonl"
    done = _done_ids(answers_path)
    _check_run_stamp(out, seed, resuming=bool(done))
    _heal_jsonl(summary_path, id_key="id")
    _heal_jsonl(out / "thinker.jsonl", id_key="id")
    try:
        import torch
    except Exception:  # no torch: runs on CPU stand-ins in tests
        torch = None
    try:
        import numpy as np
    except Exception:
        np = None
    try:
        import tools as _tools
    except Exception:
        _tools = None
    written = []
    for i, item in enumerate(items):
        if shard is not None and i % shard[1] != shard[0]:
            continue
        if item["id"] in done:
            print(f"[bench] {item['id']}: already answered -- skipped (resume).")
            continue
        this_seed = item_seed(seed, item["id"])
        random.seed(this_seed)
        if np is not None:
            np.random.seed(this_seed)
        if torch is not None:
            torch.manual_seed(this_seed)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        work = out / "work" / item["id"]
        if work.exists():
            # An interrupted attempt left files the sandbox would show to this one.
            k = 1
            while (stale := work.with_name(f"{work.name}.attempt{k}")).exists():
                k += 1
            work.rename(stale)
        work.mkdir(parents=True, exist_ok=True)
        artifacts_dir = work / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        # A missing fixture is this item's error, not the end of the batch.
        fixture, mount_error = None, None
        try:
            fixture = _mount_fixture(item, fixtures_root, manifest, work)
        except Exception as e:
            mount_error = f"fixture mount failed: {type(e).__name__}: {e}"
        orch, answer, status, error = None, None, "ok", None
        t0 = time.time()
        old_roots = (
            (getattr(_tools, "SAFE_READ_ROOT", None),
             getattr(_tools, "SAFE_WRITE_ROOT", None),
             getattr(_tools, "SANDBOX_FIXTURE_ROOT", None))
            if _tools is not None else None
        )
        if _tools is not None:
            _tools.SAFE_READ_ROOT = str(work)
            _tools.SAFE_WRITE_ROOT = str(artifacts_dir)
            _tools.SANDBOX_FIXTURE_ROOT = str(work) if fixture else None
        with open(out / "logs" / f"{item['id']}.log", "w", encoding="utf-8") as log:
            real_stdout, real_stderr = sys.stdout, sys.stderr
            sys.stdout = _Tee(real_stdout, log)
            sys.stderr = _Tee(real_stderr, log)
            try:
                print(f"[bench] item {item['id']} (tier {item.get('tier')}) seed={this_seed}"
                      + (f" fixture={fixture}" if fixture else ""))
                if mount_error:
                    raise RuntimeError(mount_error)
                orch = make_colony()
                if getattr(orch, "item_id", None) is None:
                    orch.item_id = item["id"]
                if item.get("tool_policy") == "forbidden":
                    orch.tools_enabled = False
                answer = orch.run(colony_text(item))
            except Exception as e:  # one bad item must not end the batch
                status, error = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc(file=sys.stdout)
            finally:
                sys.stdout = real_stdout
                sys.stderr = real_stderr
                if _tools is not None and old_roots is not None:
                    _tools.SAFE_READ_ROOT, _tools.SAFE_WRITE_ROOT, _tools.SANDBOX_FIXTURE_ROOT = old_roots
        peak = None
        if torch is not None and torch.cuda.is_available():
            peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        row = _summary(item, orch, status, time.time() - t0, peak, error)
        _upsert_jsonl(summary_path, row)
        if getattr(orch, "thinker_result", None):
            # THINK_FIRST.md P4: the full thinker runs, Watch Tower data later.
            _upsert_jsonl(out / "thinker.jsonl", {"id": item["id"], **orch.thinker_result})
        if status == "ok":
            _append(answers_path, {"id": item["id"], "answer": None if answer is None else str(answer)})
            done.add(item["id"])
        written.append(row)
        print(f"[bench] {item['id']}: {status} in {row['seconds']}s "
              f"(root status {row['root_status']}, abandoned {row['abandoned']}).")
        del orch
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return written


def merge_shards(items, out_dir, shard_dirs):
    """Join shard folders into out_dir, rows in `items` order. Returns the ids
    with no answer. The shard folders are left as they are."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = {it["id"]: i for i, it in enumerate(items)}
    answered = set()
    in_shards = {r["id"] for d in shard_dirs for r in _heal_jsonl(Path(d) / "answers.jsonl")}
    only_here = [r["id"] for r in _heal_jsonl(out / "answers.jsonl") if r["id"] not in in_shards]
    if only_here:
        raise ValueError(f"{out} already holds answers no shard has ({only_here[:5]}...): "
                         "merging would drop them. Use a new folder.")
    # Validate bench_stamp.json consistency across shards before mutating out_dir.
    stamps = []
    for d in shard_dirs:
        sp = Path(d) / RUN_STAMP_FILE
        if sp.exists():
            stamps.append((str(d), json.loads(sp.read_text(encoding="utf-8"))))
    if len(stamps) >= 2:
        ref_dir, ref_stamp = stamps[0]
        for other_dir, other_stamp in stamps[1:]:
            if other_stamp != ref_stamp:
                raise ValueError(
                    f"Shard {RUN_STAMP_FILE} mismatch between {ref_dir} and {other_dir}: "
                    f"{ref_stamp} != {other_stamp}"
                )
    for name in ("answers.jsonl", "summary.jsonl", "thinker.jsonl"):
        rows, found_any = [], False
        for d in shard_dirs:
            if (Path(d) / name).exists():
                found_any = True
                rows += _heal_jsonl(Path(d) / name, id_key="id")
        if name == "thinker.jsonl" and not found_any:
            continue
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name}: the same item is in two shards")
        rows.sort(key=lambda r: order.get(r["id"], len(order)))
        tmp_path = out / f"{name}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(tmp_path, out / name)
        if name == "answers.jsonl":
            answered = set(ids)
    traces = [(Path(d) / "energy_trace.jsonl").read_text(encoding="utf-8")
              for d in shard_dirs if (Path(d) / "energy_trace.jsonl").exists()]
    if traces:
        joined = "".join(t if t.endswith("\n") else t + "\n" for t in traces if t)
        tmp_trace = out / "energy_trace.jsonl.tmp"
        tmp_trace.write_text(joined, encoding="utf-8")
        os.replace(tmp_trace, out / "energy_trace.jsonl")
    (out / "logs").mkdir(exist_ok=True)
    for d in shard_dirs:
        for log in (Path(d) / "logs").glob("*.log"):
            shutil.copy2(log, out / "logs" / log.name)
    if stamps:
        tmp_stamp = out / f"{RUN_STAMP_FILE}.tmp"
        tmp_stamp.write_text(json.dumps(stamps[0][1], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_stamp, out / RUN_STAMP_FILE)
    return [i for i in order if i not in answered]


def run_ab(make_colony, items, out_dir, arms=("off", "full"), fixtures_root=None, manifest=None, seed=24, **kwargs):
    results = {}
    old_val = os.environ.get("HIVE_LATENT")
    # The executor override would make a "full" arm's executors run another
    # mode while the arm is labelled full: run_ab arms are uniform.
    old_exec = os.environ.pop("HIVE_LATENT_EXECUTOR_MODE", None)
    if old_exec is not None and old_exec.strip():
        print(f"[bench] run_ab: ignoring HIVE_LATENT_EXECUTOR_MODE={old_exec!r} for the A/B arms.")
    try:
        for arm in arms:
            os.environ["HIVE_LATENT"] = str(arm)
            arm_out = Path(out_dir) / str(arm)
            results[arm] = run_bench(make_colony, items, arm_out, fixtures_root=fixtures_root, manifest=manifest, seed=seed, **kwargs)
    finally:
        if old_val is None:
            os.environ.pop("HIVE_LATENT", None)
        else:
            os.environ["HIVE_LATENT"] = old_val
        if old_exec is not None:
            os.environ["HIVE_LATENT_EXECUTOR_MODE"] = old_exec
    return results


if __name__ == "__main__":
    # python bench_runner.py splits <main_prompts.jsonl>  -> writes bench_splits.json
    if len(sys.argv) == 3 and sys.argv[1] == "splits":
        splits = make_splits(load_prompts(sys.argv[2]))
        with open(Path(__file__).with_name("bench_splits.json"), "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=1)
        print({k: len(v) for k, v in splits.items() if k != "seed"})
    else:
        print(__doc__)
