#!/usr/bin/env python3
"""
colab_runner.py - Clean, portable Colab A100 / GCP / Kaggle CLI runner for Project Hive runs.

Supports individual runs (G1-G7) and single-session end-to-end execution:
  --run single_session   Runs g1 -> g5 -> g2 -> g6 in ONE process (single model load),
                         fail-fast by default, checkpoint-resumable on Drive.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import bench_runner  # noqa: E402
import latent_pool  # noqa: E402

_DEFAULT_ITEMS_DIR = (
    os.path.join(_ROOT, "reasoning_benchmark", "candidate_only")
    if os.path.isdir(os.path.join(_ROOT, "reasoning_benchmark", "candidate_only"))
    else os.path.join(_ROOT, "fixtures")
)
_DEFAULT_FIXTURES_DIR = (
    os.path.join(_ROOT, "reasoning_benchmark")
    if os.path.isdir(os.path.join(_ROOT, "reasoning_benchmark", "fixtures"))
    else os.path.join(_ROOT, "fixtures")
)
_DEFAULT_SPLITS_PATH = os.path.join(_ROOT, "bench_splits.json")
SINGLE_SESSION_DEFAULT_STAGES = ("g1", "g5", "g2", "g6")
VALID_SINGLE_RUNS = ("g1", "g2", "g3", "g4", "g5", "g6", "g7")
# G2 is 12 items on one seed (one item = 8.3pp against a 2pp gate): an early
# signal, not a verdict. Its result is recorded but never stops the session
# or decides the overall verdict.
ADVISORY_STAGES = ("g2",)


def _resolve_adapter_path(adapter_arg):
    """The adapter path load_model will actually use (CLI value or env default)."""
    if adapter_arg:
        raw = str(adapter_arg)
    else:
        try:
            import main as hive_main
            raw = hive_main._adapter_path_from_env()
        except Exception:
            raw = os.environ.get("HIVE_ADAPTER_PATH") or os.path.join(_ROOT, "adapter")
    if raw.strip().lower() == "none":
        return "none"
    # "best", "best/" and an absolute path are the same adapter for resume checks.
    return os.path.normpath(os.path.abspath(raw))


def _adapter_fingerprint(adapter_path):
    """sha256 over the adapter's config + weight files, so a folder retrained in
    place is not mistaken for the adapter that produced earlier answers."""
    if not adapter_path or str(adapter_path).strip().lower() == "none":
        return "none"
    root = Path(adapter_path)
    if not root.is_dir():
        return "missing"
    files = sorted(
        p for p in root.iterdir()
        if p.is_file() and (p.suffix in (".safetensors", ".bin") or p.name in ("adapter_config.json", "serving.json"))
    )
    if not files:
        return "empty"
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode("utf-8"))
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def _effective_serving(adapter_path):
    """The serving mode the run will use: HIVE_SERVING, else what main.load_model
    adopts from the adapter's serving.json ('v2'), else legacy."""
    raw = (os.environ.get("HIVE_SERVING") or "").strip().lower()
    if raw:
        return raw
    if adapter_path and str(adapter_path).strip().lower() != "none":
        prof_path = Path(adapter_path) / "serving.json"
        if prof_path.is_file():
            try:
                prof = json.loads(prof_path.read_text(encoding="utf-8"))
                if isinstance(prof, dict) and prof.get("HIVE_SERVING") == "v2":
                    return "v2"
            except (OSError, ValueError):
                return "unreadable-serving.json"
    return "legacy"


def _resolved_dtype_label():
    """The dtype main.load_model will pick, as a label ('fp16' / 'bf16')."""
    raw = (os.environ.get("HIVE_DTYPE") or "").strip().lower()
    if raw in ("", "fp16", "float16"):
        return "fp16"
    if raw in ("bf16", "bfloat16"):
        return "bf16"
    if raw == "auto":
        return "bf16" if get_gpu_info()[2] else "fp16"
    return f"invalid:{raw}"


def get_gpu_info():
    """Return (gpu_name, vram_gb, bf16_native) without importing torch at module import time."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            try:
                has_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                has_bf16 = torch.cuda.get_device_capability()[0] >= 8
            return name, round(total_mem, 1), has_bf16
    except Exception:
        pass
    return "CPU / No CUDA", 0.0, False


def load_bench_splits(splits_path=None, fixtures_dir=None):
    """Load bench_splits.json (lists of item IDs under 'dev' and 'validation')."""
    if splits_path and os.path.abspath(splits_path) != os.path.abspath(_DEFAULT_SPLITS_PATH):
        if os.path.isfile(splits_path):
            with open(splits_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    candidates = []
    if splits_path:
        candidates.append(splits_path)
    candidates.append(_DEFAULT_SPLITS_PATH)
    if fixtures_dir:
        candidates.append(os.path.join(fixtures_dir, "bench_splits.json"))
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


def group_by_tier(item_ids):
    """Group item IDs (e.g. 'T1-01') by tier prefix ('T1')."""
    grouped = {}
    for item_id in item_ids:
        tier = str(item_id).split("-")[0]
        grouped.setdefault(tier, []).append(item_id)
    return grouped


def select_stratified_ids(item_ids, tiers, per_tier):
    """Pick up to `per_tier` item IDs per tier from `item_ids`."""
    grouped = group_by_tier(item_ids)
    selected = []
    for tier in tiers:
        selected.extend(grouped.get(tier, [])[:per_tier])
    return selected


def load_items_catalog(items_dir):
    """Load prompt dicts, Tier-0 IDs, and asset manifest from `items_dir`."""
    prompts = {}
    tier0_ids = []
    manifest = None

    if not items_dir or not os.path.isdir(items_dir):
        return prompts, tier0_ids, manifest

    main_path = os.path.join(items_dir, "main_prompts.jsonl")
    if not os.path.isfile(main_path):
        alt = os.path.join(items_dir, "candidate_only", "main_prompts.jsonl")
        if os.path.isfile(alt):
            main_path = alt
    if os.path.isfile(main_path):
        prompts.update(bench_runner.load_prompts(main_path))

    for t0_name in ("tier0_prompts.jsonl", "tier0.jsonl"):
        t0_path = os.path.join(items_dir, t0_name)
        if not os.path.isfile(t0_path):
            t0_path = os.path.join(items_dir, "candidate_only", t0_name)
        if os.path.isfile(t0_path):
            t0_prompts = bench_runner.load_prompts(t0_path)
            prompts.update(t0_prompts)
            tier0_ids = sorted(t0_prompts.keys())
            break

    manifest_path = os.path.join(items_dir, "asset_manifest.json")
    if not os.path.isfile(manifest_path):
        manifest_path = os.path.join(items_dir, "candidate_only", "asset_manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    return prompts, tier0_ids, manifest


def _resolve_fixtures_root(fixtures_dir, manifest):
    """Resolve the base directory against which manifest relative paths exist."""
    if not manifest or not fixtures_dir:
        return fixtures_dir
    sample_rel = next(iter(manifest.values()), None)
    if not sample_rel:
        return fixtures_dir
    if os.path.exists(os.path.join(fixtures_dir, sample_rel)):
        return fixtures_dir
    parent = os.path.dirname(os.path.abspath(fixtures_dir))
    if os.path.exists(os.path.join(parent, sample_rel)):
        return parent
    return fixtures_dir


def _resolve_items(selected_ids, prompts, *, include_canaries=False):
    """Resolve selected IDs into prompt rows (raising if missing) plus optional CANARIES."""
    missing = [iid for iid in selected_ids if iid not in prompts]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} prompt(s) in --items-dir (first 5: {missing[:5]}). "
            "Pass --items-dir pointing to the directory with main_prompts.jsonl."
        )
    items = [dict(prompts[iid]) for iid in selected_ids]
    if include_canaries:
        items.extend(dict(c) for c in bench_runner.CANARIES)
    return items


@contextlib.contextmanager
def _env_override(**updates):
    """Temporarily set environment variables, restoring original values on exit."""
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _json_safe(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    return str(obj)


def _write_json(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2)


def _prepare_out_dir(out_dir, run_meta: dict, *, fresh: bool = False):
    """Ensure `out_dir` cannot silently mix stale answers from a different config.

    If `fresh` is True, removes existing jsonl/meta artifacts in `out_dir` (and arm
    subdirectories) before writing the new `run_meta.json`.
    Otherwise, if `run_meta.json` exists and mismatches `run_meta`, or if `answers.jsonl`
    exists without a `run_meta.json`, raises RuntimeError.
    """
    out_path = Path(out_dir)
    meta_path = out_path / "run_meta.json"
    if fresh and out_path.exists():
        _wipe_stage_outputs(out_path)
    _check_out_dir_compatible(out_dir, run_meta)
    out_path.mkdir(parents=True, exist_ok=True)
    if not meta_path.exists():
        _write_json(meta_path, run_meta)


# Everything a stage writes; --fresh removes all of it so no stale verdict,
# log or trace survives into the new run.
_STAGE_OUTPUT_FILES = (
    "answers.jsonl", "summary.jsonl", "thinker.jsonl", "run_meta.json", "bench_stamp.json",
    "hive_energy_trace.jsonl", "watch_tower_gate.json",
)
_STAGE_OUTPUT_DIRS = ("off", "kv", "full", "nothink", "canaries", "smoke", "logs", "work", "ghosts", "watch_tower_stage_c")


def _wipe_stage_outputs(out_path):
    out_path = Path(out_path)
    for name in _STAGE_OUTPUT_FILES:
        p = out_path / name
        if p.exists():
            p.unlink()
    for p in out_path.glob("g*_summary.json"):
        p.unlink()
    for sub in _STAGE_OUTPUT_DIRS:
        sub_p = out_path / sub
        if sub_p.is_dir():
            shutil.rmtree(sub_p)
    for seed_sub in out_path.glob("canaries_s*"):
        if seed_sub.is_dir():
            shutil.rmtree(seed_sub)
    # Any other folder still holding bench output (an older layout) goes too,
    # or the stale-answers check would refuse the fresh run it just wiped for.
    for marker in sorted(out_path.rglob("*.jsonl")):
        if marker.name in ("answers.jsonl", "summary.jsonl") and marker.exists():
            parent = marker.parent
            if parent == out_path:
                marker.unlink()
            elif parent.is_dir():
                shutil.rmtree(parent)


def _check_out_dir_compatible(out_dir, run_meta):
    """Raise if out_dir already holds results from another config. Read-only."""
    out_path = Path(out_dir)
    meta_path = out_path / "run_meta.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, ValueError) as e:
            raise RuntimeError(
                f"Output directory {out_dir!r} has an unreadable run_meta.json ({type(e).__name__}: {e}). "
                "Pass --fresh to overwrite or use a new --out-dir."
            ) from e
        if not isinstance(existing, dict):
            existing = {}
        mismatch = {
            k: (existing.get(k), run_meta.get(k))
            for k in set(run_meta) | set(existing)
            if existing.get(k) != run_meta.get(k)
        }
        if mismatch:
            raise RuntimeError(
                f"Output directory {out_dir!r} contains results from a different run config "
                f"(mismatches: {mismatch}). Pass --fresh to overwrite or use a new --out-dir "
                "(a folder from an older runner version lacks the newer keys and also mismatches)."
            )
    elif out_path.is_dir():
        stale_files = sorted(str(p) for p in out_path.rglob("answers.jsonl"))
        if stale_files:
            raise RuntimeError(
                f"Output directory {out_dir!r} has existing answers without run_meta.json "
                f"({stale_files[:5]}). Pass --fresh to overwrite or use a new --out-dir."
            )


def _make_colony_factory(model, tok, out_dir, *, embedder=None):
    import main as hive_main
    from sentence_transformers import SentenceTransformer
    from colony_state import ColonyState
    from event_queue import Messenger
    from judge import Judge
    from memory_state import MemoryStore
    from orchestrator import Orchestrator
    from problem_phaser import Problem_Phaser
    from synthesizer import Synthesizer
    from task_graph import TaskGraph

    if embedder is None:
        embedder = SentenceTransformer(hive_main.EMBED_MODEL_NAME)
    judge_fn, synth_fn = hive_main.build_call_fns(model, tok)
    energy_trace_path = os.path.join(out_dir, "hive_energy_trace.jsonl")
    budget_override = hive_main._budget_override_from_env()   # same rule as main.build_orchestrator

    def make_colony():
        memory_store = MemoryStore(
            ghost_persist_path=os.path.join(out_dir, "ghosts", uuid.uuid4().hex[:8]),
            embed_model=embedder,
        )
        return Orchestrator(
            ColonyState(initial_budget=100, goal_embedding=None),
            TaskGraph(),
            Messenger(),
            phaser=Problem_Phaser(model, tok, embed_model=embedder),
            judge=Judge(llm_call_fn=judge_fn),
            memory_store=memory_store,
            synthesizer=Synthesizer(llm_call_fn=synth_fn),
            model=model,
            tokeniser=tok,
            embed_model=embedder,
            energy_trace_path=energy_trace_path,
            budget_override=budget_override,
        )

    return make_colony


def _score_school_canary(canary_dir):
    """Evaluate colony_gates.SCHOOL_CHECKS against canary-school in answers.jsonl."""
    import colony_gates

    ans_path = Path(canary_dir) / "answers.jsonl"
    school_answer = ""
    if ans_path.exists():
        for row in colony_gates.read_jsonl(ans_path):
            if row.get("id") == "canary-school":
                school_answer = row.get("answer") or ""
                break
    flags = {k: bool(fn(school_answer)) for k, fn in colony_gates.SCHOOL_CHECKS.items()}
    pass_count = sum(1 for v in flags.values() if v)
    return flags, pass_count, len(colony_gates.SCHOOL_CHECKS)


def _validate_bench_dir(bench_dir, expected_items, *, check_school_canary=True) -> dict:
    """Validate persisted summary.jsonl (and optional canary-school) for completeness & health."""
    import colony_gates

    expected_ids = [it["id"] for it in expected_items]
    sum_path = Path(bench_dir) / "summary.jsonl"
    rows = colony_gates._latest_summary_rows(sum_path) if sum_path.exists() else []
    by_id = {r.get("id"): r for r in rows if r.get("id")}

    missing_ids = [iid for iid in expected_ids if iid not in by_id]
    error_ids = [iid for iid in expected_ids if iid in by_id and by_id[iid].get("status") != "ok"]
    oom_failed_ids = []
    telemetry_error_ids = []
    for iid in expected_ids:
        row = by_id.get(iid)
        if row is None:
            continue
        if row.get("telemetry_error"):
            telemetry_error_ids.append(iid)
        raw_oom = row.get("oom_fallbacks")
        if raw_oom is None or int(raw_oom) > 0:
            oom_failed_ids.append(iid)

    school_info = None
    school_ok = True
    if check_school_canary and "canary-school" in expected_ids:
        flags, pass_count, total_checks = _score_school_canary(bench_dir)
        school_ok = pass_count == total_checks
        school_info = {
            "checks": flags,
            "pass_count": pass_count,
            "total": total_checks,
            "passed": school_ok,
        }

    passed = (
        bool(expected_ids)
        and not missing_ids
        and not error_ids
        and not oom_failed_ids
        and not telemetry_error_ids
        and school_ok
    )
    return {
        "passed": passed,
        "n_expected": len(expected_ids),
        "n_found": len(expected_ids) - len(missing_ids),
        "missing_ids": missing_ids,
        "error_ids": error_ids,
        "oom_failed_ids": oom_failed_ids,
        "telemetry_error_ids": telemetry_error_ids,
        "school_canary": school_info,
        "rows": [by_id[iid] for iid in expected_ids if iid in by_id],
    }


def _try_eval_latent_ab(arm_dirs, base_dirs, *, arm_mode=None, expected_ids=None):
    """Run colony_gates.evaluate_latent_ab, failing closed on missing keys or errors."""
    import colony_gates
    try:
        return colony_gates.evaluate_latent_ab(
            arm_dirs, base_dirs, arm_mode=arm_mode, expected_ids=expected_ids,
        )
    except FileNotFoundError as e:
        return {
            "skipped": True,
            "passed": False,
            "reason": f"missing_grader_key: {e}",
        }
    except Exception as e:
        return {
            "skipped": False,
            "passed": False,
            "error": f"{type(e).__name__}: {e}",
        }


def _resolve_plan(run_name, splits, tier0_ids, current_latent):
    """Resolve item IDs, canary IDs, arms, and description for a run (G1-G7)."""
    dev_ids = list(splits.get("dev") or [])
    val_ids = list(splits.get("validation") or [])
    canary_ids = [c["id"] for c in bench_runner.CANARIES]

    if run_name == "g1":
        return {
            "description": "latent/checks.py (adapter OFF) + CANARIES in HIVE_LATENT=full, HIVE_SERVING=v2 + SCHOOL_CHECKS",
            "item_ids": [],
            "canary_ids": canary_ids,
            "arms": ("full",),
            "serving": "v2",
            "requires_split": None,
            "extras": ["checks.run_checks(adapter_off)"],
        }
    if run_name == "g2":
        sel = select_stratified_ids(dev_ids, ("T1", "T2", "T3", "T4"), 3)
        return {
            "description": "Stratified 12-item dev subset (3/tier T1-T4) + CANARIES across arms=('off', 'kv', 'full')",
            "item_ids": sel,
            "canary_ids": canary_ids,
            "arms": ("off", "kv", "full"),
            "serving": "auto",
            "requires_split": "dev",
            "extras": [],
        }
    if run_name == "g3":
        sel = dev_ids + list(tier0_ids)
        return {
            "description": "Full dev split (+ Tier 0 if present) across arms=('off', 'full')",
            "item_ids": sel,
            "canary_ids": [],
            "arms": ("off", "full"),
            "serving": "auto",
            "requires_split": "dev",
            "extras": [f"tier0={len(tier0_ids)}"],
        }
    if run_name == "g4":
        sel = [iid for iid in dev_ids if iid.split("-")[0] in ("T3", "T4")]
        return {
            "description": "T3-T4 items from dev + CANARIES in HIVE_LATENT=full",
            "item_ids": sel,
            "canary_ids": canary_ids,
            "arms": ("full",),
            "serving": "auto",
            "requires_split": "dev",
            "extras": [],
        }
    if run_name == "g5":
        return {
            "description": "watch_tower_gate.run_watch_tower_gate + 3-seed CANARIES in HIVE_LATENT=full, HIVE_SERVING=v2",
            "item_ids": [],
            "canary_ids": canary_ids,
            "arms": ("full",),
            "serving": "v2",
            "requires_split": None,
            "extras": ["watch_tower_gate", "canary_seeds=3"],
        }
    if run_name == "g6":
        # Locked validation only: hive_grader keeps main / holdout / tier0 as
        # separate scores, and Tier 0 already runs as dev work in G3.
        sel = list(val_ids)
        return {
            "description": "Locked validation split + CANARIES across arms=('off', 'full')",
            "item_ids": sel,
            "canary_ids": canary_ids,
            "arms": ("off", "full"),
            "serving": "auto",
            "requires_split": "validation",
            "extras": [],
        }
    if run_name == "g7":
        sel = select_stratified_ids(dev_ids, ("T1", "T2", "T3", "T4"), 2)
        return {
            "description": "watch_tower_gate + 8-item Tier 1-4 smoke + CANARIES (without overriding HIVE_LATENT)",
            "item_ids": sel,
            "canary_ids": canary_ids,
            "arms": (current_latent or "<unset>",),
            "serving": "auto",
            "requires_split": "dev",
            "extras": ["watch_tower_gate"],
        }
    raise ValueError(f"Unsupported run: {run_name}")


def _validate_plan_prereqs(run_name, plan, splits, prompts):
    """Fail early if required splits or prompt files are missing (used by both dry-run and real runs)."""
    req = plan.get("requires_split")
    if req is not None:
        if not splits or not splits.get(req):
            raise FileNotFoundError(
                f"Run {run_name.upper()} requires non-empty '{req}' split in bench_splits.json, "
                "but bench_splits.json was missing or had no items for that split."
            )
        if not plan.get("item_ids"):
            raise ValueError(
                f"Run {run_name.upper()} resolved 0 prompt items from '{req}' split."
            )
    if plan.get("item_ids"):
        _resolve_items(plan["item_ids"], prompts, include_canaries=bool(plan.get("canary_ids")))


def _secret_files_present(bench_dir=None):
    """Benchmark files that must not be on the machine that runs model-written
    code: the answer keys and the sealed hold-out."""
    import hive_grader
    root = Path(bench_dir) if bench_dir else Path(hive_grader.DEFAULT_BENCH)
    names = (*hive_grader.KEY_FILES, "holdout", "references", "fixtures/holdout",
             "candidate_only/holdout_prompts.jsonl")
    return [n for n in names if (root / n).exists()]


def _on_colab():
    return os.path.isdir("/content")


def _check_grader_key_available():
    """Return (available: bool, detail: str) by probing hive_grader.load_problems()."""
    try:
        import hive_grader
        problems = hive_grader.load_problems()
        if problems:
            return True, f"hive_grader loaded {len(problems)} keyed problem(s)"
        return False, "hive_grader.load_problems() returned 0 problems"
    except FileNotFoundError as e:
        return False, f"Missing private grading keys ({e}) — A/B gates will fail closed unless keys are present"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _run_g1(args, out_dir, *, model=None, tok=None, embedder=None):
    import main as hive_main
    import serving
    from latent import checks, watch_tower_gate

    with _env_override(HIVE_SERVING="v2", HIVE_LATENT="full"):
        if model is None or tok is None:
            model, tok = hive_main.load_model(args.adapter)
        a_ids, b_ids = watch_tower_gate._encode_gate_pair(model, tok)
        adapter_merged = bool(serving._is_adapter_merged(model))
        if adapter_merged:
            # The checks are defined on the adapter-OFF model; a merged adapter
            # cannot be switched off, so they would silently run adapter-ON.
            check_res = {"passed": False, "reason": "adapter is merged; adapter-off checks cannot run"}
            print("[G1] FAIL: adapter is merged into the base weights.", flush=True)
        else:
            with serving.adapter_off(model, force=True):
                check_res = checks.run_checks(model, a_ids, b_ids, verbose=True)

        make_colony = _make_colony_factory(model, tok, out_dir, embedder=embedder)
        canary_dir = os.path.join(out_dir, "canaries")
        canary_items = list(bench_runner.CANARIES)
        bench_runner.run_bench(
            make_colony,
            canary_items,
            canary_dir,
            seed=args.seed,
        )
        canary_val = _validate_bench_dir(canary_dir, canary_items, check_school_canary=True)
        school_flags, pass_count, total_checks = _score_school_canary(canary_dir)
        print(f"[G1] SCHOOL_CHECKS: {pass_count}/{total_checks} passed -> {school_flags}", flush=True)
        passed = bool(check_res.get("passed")) and bool(canary_val["passed"]) and not adapter_merged

        summary = {
            "run": "g1",
            "out_dir": out_dir,
            "adapter": _resolve_adapter_path(args.adapter),
            "adapter_merged": adapter_merged,
            "seed": args.seed,
            "env": {"HIVE_LATENT": "full", "HIVE_SERVING": "v2"},
            "passed": passed,
            "checks": check_res,
            "canaries": canary_val["rows"],
            "canary_validation": {k: v for k, v in canary_val.items() if k != "rows"},
            "school_checks": school_flags,
            "school_pass_count": pass_count,
            "school_total": total_checks,
        }
        _write_json(os.path.join(out_dir, "g1_summary.json"), summary)
        return summary


def _run_ab_run(run_name, args, out_dir, items, arms, fixtures_root, manifest, *, model=None, tok=None, embedder=None):
    import main as hive_main

    if model is None or tok is None:
        model, tok = hive_main.load_model(args.adapter)
    make_colony = _make_colony_factory(model, tok, out_dir, embedder=embedder)
    ab_results = bench_runner.run_ab(
        make_colony,
        items,
        out_dir,
        arms=arms,
        fixtures_root=fixtures_root,
        manifest=manifest,
        seed=args.seed,
    )
    eval_summary = {}
    base_dir = os.path.join(out_dir, "off")
    for arm in arms:
        if arm == "off":
            continue
        ev = _try_eval_latent_ab(
            [os.path.join(out_dir, arm)],
            [base_dir],
            arm_mode=arm,
            expected_ids=[it["id"] for it in items],
        )
        eval_summary[f"{arm}_vs_off"] = ev
        if not ev.get("skipped") and not ev.get("error"):
            import colony_gates
            colony_gates._print_latent_ab_table(ev)
        else:
            print(
                f"[{run_name.upper()}] {arm}_vs_off evaluation FAILED CLOSED: "
                f"{ev.get('reason') or ev.get('error')}",
                flush=True,
            )

    # Canaries are ungraded, so the A/B gate skips them; their health (ran,
    # no error / OOM / telemetry failure) is still gated here, per arm.
    canary_items = [it for it in items if str(it["id"]).startswith("canary-")]
    canary_health = {}
    for arm in arms:
        if canary_items:
            v = _validate_bench_dir(os.path.join(out_dir, arm), canary_items, check_school_canary=False)
            flags, pass_count, total_checks = _score_school_canary(os.path.join(out_dir, arm))
            canary_health[arm] = {
                **{k: val for k, val in v.items() if k != "rows"},
                "school_checks_info": {"pass_count": pass_count, "total": total_checks, "checks": flags},
            }
            if not v["passed"]:
                print(f"[{run_name.upper()}] canary health FAILED in arm {arm}: "
                      f"missing={v['missing_ids']} errors={v['error_ids']} oom={v['oom_failed_ids']} "
                      f"telemetry={v['telemetry_error_ids']}", flush=True)
    canaries_ok = all(c["passed"] for c in canary_health.values())

    # The no-think control is there to be read, not to pass or fail the stage.
    gated = {k: ev for k, ev in eval_summary.items() if k != "nothink_vs_off"}
    non_skipped = [ev for ev in gated.values() if not ev.get("skipped") and not ev.get("error")]
    passed = (
        bool(gated)
        and len(non_skipped) == len(gated)
        and all(bool(ev.get("passed")) for ev in non_skipped)
        and canaries_ok
    )
    summary = {
        "run": run_name,
        "out_dir": out_dir,
        "adapter": _resolve_adapter_path(args.adapter),
        "seed": args.seed,
        "arms": list(arms),
        "n_items": len(items),
        "item_ids": [it["id"] for it in items],
        "passed": passed,
        "results": ab_results,
        "ab_eval": eval_summary,
        "canary_health": canary_health,
    }
    _write_json(os.path.join(out_dir, f"{run_name}_summary.json"), summary)
    return summary


def _run_g4(args, out_dir, items, fixtures_root, manifest, *, model=None, tok=None, embedder=None):
    import main as hive_main

    with _env_override(HIVE_LATENT="full"):
        if model is None or tok is None:
            model, tok = hive_main.load_model(args.adapter)
        make_colony = _make_colony_factory(model, tok, out_dir, embedder=embedder)
        bench_runner.run_bench(
            make_colony,
            items,
            out_dir,
            fixtures_root=fixtures_root,
            manifest=manifest,
            seed=args.seed,
        )
    val = _validate_bench_dir(out_dir, items, check_school_canary=True)
    summary = {
        "run": "g4",
        "out_dir": out_dir,
        "adapter": _resolve_adapter_path(args.adapter),
        "seed": args.seed,
        "env": {"HIVE_LATENT": "full"},
        "n_items": len(items),
        "item_ids": [it["id"] for it in items],
        "passed": bool(val["passed"]),
        "validation": {k: v for k, v in val.items() if k != "rows"},
        "results": val["rows"],
    }
    _write_json(os.path.join(out_dir, "g4_summary.json"), summary)
    return summary


def _run_g5(args, out_dir, *, model=None, tok=None, embedder=None):
    import main as hive_main
    from latent import watch_tower_gate

    with _env_override(HIVE_SERVING="v2", HIVE_LATENT="full"):
        if model is None or tok is None:
            model, tok = hive_main.load_model(args.adapter)
        gate_out = os.path.join(out_dir, "watch_tower_gate.json")
        verdict = watch_tower_gate.run_watch_tower_gate(
            model,
            tok,
            adapter_path=_resolve_adapter_path(args.adapter),
            out_path=gate_out,
            seed=args.seed,
            embedder=embedder,
            stage_c_dir=os.path.join(out_dir, "watch_tower_stage_c"),
        )

        make_colony = _make_colony_factory(model, tok, out_dir, embedder=embedder)
        canary_items = list(bench_runner.CANARIES)
        seed_runs = []
        for idx in range(3):
            s = args.seed + 1 + idx   # Stage C already ran args.seed
            seed_dir = os.path.join(out_dir, f"canaries_s{s}")
            bench_runner.run_bench(
                make_colony,
                canary_items,
                seed_dir,
                seed=s,
            )
            seed_val = _validate_bench_dir(seed_dir, canary_items, check_school_canary=True)
            flags, pass_count, total_checks = _score_school_canary(seed_dir)
            print(f"[G5 seed={s}] SCHOOL_CHECKS: {pass_count}/{total_checks} passed (valid={seed_val['passed']})", flush=True)
            seed_runs.append({
                "seed": s,
                "out_dir": seed_dir,
                "passed": bool(seed_val["passed"]),
                "rows": seed_val["rows"],
                "validation": {k: v for k, v in seed_val.items() if k != "rows"},
                "school_checks": flags,
                "school_pass_count": pass_count,
                "school_total": total_checks,
            })

    passed = bool(verdict.get("passed")) and all(sr["passed"] for sr in seed_runs)
    summary = {
        "run": "g5",
        "out_dir": out_dir,
        "adapter": _resolve_adapter_path(args.adapter),
        "seed": args.seed,
        "env": {"HIVE_LATENT": "full", "HIVE_SERVING": "v2"},
        "passed": passed,
        "watch_tower_gate": verdict,
        "canary_seeds": seed_runs,
    }
    _write_json(os.path.join(out_dir, "g5_summary.json"), summary)
    return summary


def _run_g7(args, out_dir, items, fixtures_root, manifest, *, model=None, tok=None, embedder=None):
    import main as hive_main
    from latent import watch_tower_gate

    if model is None or tok is None:
        model, tok = hive_main.load_model(args.adapter)
    gate_out = os.path.join(out_dir, "watch_tower_gate.json")
    verdict = watch_tower_gate.run_watch_tower_gate(
        model,
        tok,
        adapter_path=_resolve_adapter_path(args.adapter),
        out_path=gate_out,
        seed=args.seed,
        embedder=embedder,
        stage_c_dir=os.path.join(out_dir, "watch_tower_stage_c"),
    )

    make_colony = _make_colony_factory(model, tok, out_dir, embedder=embedder)
    smoke_dir = os.path.join(out_dir, "smoke")
    bench_runner.run_bench(
        make_colony,
        items,
        smoke_dir,
        fixtures_root=fixtures_root,
        manifest=manifest,
        seed=args.seed,
    )
    smoke_val = _validate_bench_dir(smoke_dir, items, check_school_canary=True)
    passed = bool(verdict.get("passed")) and bool(smoke_val["passed"])
    summary = {
        "run": "g7",
        "out_dir": out_dir,
        "adapter": _resolve_adapter_path(args.adapter),
        "seed": args.seed,
        "env": {"HIVE_LATENT": os.environ.get("HIVE_LATENT")},
        "passed": passed,
        "watch_tower_gate": verdict,
        "smoke_validation": {k: v for k, v in smoke_val.items() if k != "rows"},
        "n_items": len(items),
        "item_ids": [it["id"] for it in items],
        "results": smoke_val["rows"],
    }
    _write_json(os.path.join(out_dir, "g7_summary.json"), summary)
    return summary


def _build_run_meta(run_name, args, plan, *, adapter_fp=None):
    adapter_path = _resolve_adapter_path(args.adapter)
    return {
        "run": run_name,
        "adapter": adapter_path,
        "adapter_sha256_16": adapter_fp if adapter_fp is not None else _adapter_fingerprint(adapter_path),
        "seed": int(args.seed),
        "dtype": _resolved_dtype_label(),
        "serving": _effective_serving(adapter_path),
        "entity_note": (os.environ.get("HIVE_ENTITY_NOTE") or "0").strip(),
        "arms": list(plan["arms"]),
        "item_ids": list(plan["item_ids"]) + list(plan["canary_ids"]),
    }


def _execute_stage(run_name, args, stage_out_dir, plan, prompts, fixtures_root, manifest, *, model=None, tok=None, embedder=None, adapter_fp=None):
    run_meta = _build_run_meta(run_name, args, plan, adapter_fp=adapter_fp)
    _prepare_out_dir(stage_out_dir, run_meta, fresh=bool(getattr(args, "fresh", False)))

    if run_name == "g1":
        return _run_g1(args, stage_out_dir, model=model, tok=tok, embedder=embedder)
    if run_name in ("g2", "g3", "g6"):
        items = _resolve_items(
            plan["item_ids"],
            prompts,
            include_canaries=bool(plan["canary_ids"]),
        )
        return _run_ab_run(
            run_name, args, stage_out_dir, items, plan["arms"], fixtures_root, manifest,
            model=model, tok=tok, embedder=embedder,
        )
    if run_name == "g4":
        items = _resolve_items(plan["item_ids"], prompts, include_canaries=True)
        return _run_g4(
            args, stage_out_dir, items, fixtures_root, manifest,
            model=model, tok=tok, embedder=embedder,
        )
    if run_name == "g5":
        return _run_g5(args, stage_out_dir, model=model, tok=tok, embedder=embedder)
    if run_name == "g7":
        items = _resolve_items(plan["item_ids"], prompts, include_canaries=True)
        return _run_g7(
            args, stage_out_dir, items, fixtures_root, manifest,
            model=model, tok=tok, embedder=embedder,
        )
    raise ValueError(f"Unsupported run: {run_name}")


def _parse_stages(raw_stages):
    if not raw_stages:
        return list(SINGLE_SESSION_DEFAULT_STAGES)
    stages = [s.strip().lower() for s in str(raw_stages).split(",") if s.strip()]
    invalid = [s for s in stages if s not in VALID_SINGLE_RUNS]
    if invalid:
        raise ValueError(f"Invalid stage(s) in --stages: {invalid}; valid: {VALID_SINGLE_RUNS}")
    return stages


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Project Hive Colab/GCP/Kaggle CLI Runner")
    parser.add_argument(
        "--run",
        required=True,
        choices=list(VALID_SINGLE_RUNS) + ["single_session", "all"],
        help="Scheduled GPU run (g1-g7) or 'single_session' / 'all' for one-day end-to-end run",
    )
    parser.add_argument(
        "--stages",
        default=None,
        help="Comma-separated stages for --run single_session (default: g1,g5,g2,g6)",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory path")
    parser.add_argument("--adapter", default=None, help="Adapter path (default: use main._adapter_path_from_env())")
    parser.add_argument("--items-dir", default=_DEFAULT_ITEMS_DIR, help="Items directory path")
    parser.add_argument("--fixtures-dir", default=_DEFAULT_FIXTURES_DIR, help="Fixtures directory path")
    parser.add_argument("--splits", default=_DEFAULT_SPLITS_PATH, help="Path to bench_splits.json")
    parser.add_argument("--seed", type=int, default=24, help="Random seed")
    parser.add_argument("--fresh", action="store_true", help="Clear previous outputs in out-dir before running")
    parser.add_argument(
        "--continue-on-fail",
        action="store_true",
        help="In single_session mode, continue running remaining stages even if an earlier stage fails",
    )
    parser.add_argument(
        "--grade-locally",
        action="store_true",
        help="Grading keys are not on this machine: run A/B inference anyway (the in-session "
             "A/B verdict fails closed) and grade later with colony_gates.py latent_ab",
    )
    parser.add_argument(
        "--allow-keys",
        action="store_true",
        help="Start on Colab even though answer keys or the hold-out are on this machine "
             "(the code sandbox is not a safe wall in front of them)",
    )
    parser.add_argument(
        "--nothink-arm",
        action="store_true",
        help="Add HIVE_LATENT=nothink (think() skipped, no latent steps) to the A/B stages as a "
             "control; reported against 'off', never part of the verdict",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate plan, splits, and prompt files without loading model")

    args = parser.parse_args(argv)
    is_single_session = args.run in ("single_session", "all")
    stages = _parse_stages(args.stages) if is_single_session else [args.run]

    out_dir = args.out_dir
    if not out_dir:
        run_label = "single_session" if is_single_session else args.run
        env_out = os.environ.get("HIVE_OUT_DIR")
        if env_out:
            out_dir = os.path.join(env_out, run_label)
        elif os.path.isdir("/content/drive/MyDrive"):
            out_dir = f"/content/drive/MyDrive/hive_out/{run_label}"
        else:
            out_dir = f"./colab_out/{run_label}"

    gpu_name, vram_gb, bf16 = get_gpu_info()
    hot_gpu_slots = latent_pool.recommended_hot_gpu_slots()
    dtype_env = (os.environ.get("HIVE_DTYPE") or "default(fp16)").strip()
    dtype_resolved = _resolved_dtype_label()
    adapter_path = _resolve_adapter_path(args.adapter)

    print("=" * 70)
    print(f"PROJECT HIVE COLAB RUNNER | RUN: {args.run.upper()} | STAGES: {','.join(s.upper() for s in stages)}")
    print("=" * 70)
    print(f"GPU Name:        {gpu_name}")
    print(f"VRAM GB:         {vram_gb} GB")
    print(f"Native bf16:     {bf16} (HIVE_DTYPE={dtype_env} -> {dtype_resolved})")
    print(f"Hot GPU Slots:   {hot_gpu_slots}")
    print(f"Output Dir:      {out_dir}")
    print(f"Adapter:         {adapter_path}")
    print(f"Items Dir:       {args.items_dir}")
    print(f"Fixtures Dir:    {args.fixtures_dir}")
    print(f"Splits Path:     {args.splits}")
    print(f"Seed:            {args.seed}")
    print(f"Fresh:           {args.fresh}" + ("  (WIPES existing stage outputs -- drop --fresh to resume)" if args.fresh else ""))
    print(f"Dry Run:         {args.dry_run}")
    print("=" * 70, flush=True)

    splits = load_bench_splits(args.splits, fixtures_dir=args.fixtures_dir)
    prompts, tier0_ids, manifest = load_items_catalog(args.items_dir)
    fixtures_root = _resolve_fixtures_root(args.fixtures_dir, manifest)

    plans = {}
    for st in stages:
        plan = _resolve_plan(st, splits, tier0_ids, os.environ.get("HIVE_LATENT"))
        if args.nothink_arm and st in ("g2", "g3", "g6"):
            plan["arms"] = tuple(plan["arms"]) + ("nothink",)
        _validate_plan_prereqs(st, plan, splits, prompts)
        plans[st] = plan
        all_ids = plan["item_ids"] + plan["canary_ids"]
        tier_counts = {t: len(ids) for t, ids in sorted(group_by_tier(plan["item_ids"]).items())}
        print(f"[Plan {st.upper()}] {plan['description']}", flush=True)
        print(f"  Arms / Modes:  {plan['arms']}", flush=True)
        print(f"  Prompt Items:  {len(plan['item_ids'])} {tier_counts}", flush=True)
        print(f"  Canaries:      {len(plan['canary_ids'])} {plan['canary_ids']}", flush=True)
        if plan["extras"]:
            print(f"  Extras:        {plan['extras']}", flush=True)

    preflight_problems = []
    if any(st in ("g2", "g3", "g6") for st in stages):
        key_ok, key_detail = _check_grader_key_available()
        print(f"[Grader Key]     {'FOUND: ' + key_detail if key_ok else 'WARNING: ' + key_detail}", flush=True)
        if not key_ok and not (args.grade_locally or args.continue_on_fail):
            preflight_problems.append(
                f"grader keys unavailable ({key_detail}); A/B stages would fail closed. "
                "Upload the keys, or pass --grade-locally and grade the A/B folders on your machine.")

    if _on_colab() and not args.allow_keys:
        secret = _secret_files_present()
        if secret:
            preflight_problems.append(
                f"answer keys or hold-out files are on this machine: {', '.join(secret)}. Model-written "
                "code runs here. Delete them and use --grade-locally (or pass --allow-keys).")

    if str(adapter_path).strip().lower() != "none" and not os.path.isdir(adapter_path):
        preflight_problems.append(f"adapter folder not found: {adapter_path}")
    adapter_fp = _adapter_fingerprint(adapter_path)
    print(f"Adapter sha256:  {adapter_fp}", flush=True)

    for st in stages:
        for iid in plans[st]["item_ids"]:
            rel = (manifest or {}).get(iid)
            if rel and not os.path.exists(os.path.join(fixtures_root or "", rel)):
                preflight_problems.append(f"{st.upper()}: fixture for {iid} missing: {rel}")
        st_dir = os.path.join(out_dir, st) if is_single_session else out_dir
        if not args.fresh:
            try:
                _check_out_dir_compatible(st_dir, _build_run_meta(st, args, plans[st], adapter_fp=adapter_fp))
            except RuntimeError as e:
                preflight_problems.append(str(e))

    if preflight_problems:
        print(f"[Preflight] {len(preflight_problems)} problem(s):", flush=True)
        for prob in preflight_problems[:20]:
            print(f"  - {prob}", flush=True)

    if args.dry_run:
        total_items = sum(len(plans[st]["item_ids"]) + len(plans[st]["canary_ids"]) for st in stages)
        if preflight_problems:
            print(f"[Dry Run] {args.run.upper()} plan NOT ready ({len(preflight_problems)} problem(s) above).",
                  flush=True)
            return 1
        print(
            f"[Dry Run] {args.run.upper()} plan verified across {len(stages)} stage(s) "
            f"({total_items} total stage-items).",
            flush=True,
        )
        return 0
    if preflight_problems:
        print("[Preflight] refusing to start; fix the problems above (or run --dry-run).", flush=True)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    if not is_single_session:
        st = stages[0]
        summary = _execute_stage(st, args, out_dir, plans[st], prompts, fixtures_root, manifest,
                                 adapter_fp=adapter_fp)
        passed = bool(summary.get("passed", False)) if isinstance(summary, dict) else False
        return 0 if passed else 1

    # Single-session mode: load model + embedder ONCE and run all stages in sequence.
    import main as hive_main
    from sentence_transformers import SentenceTransformer

    t_session = time.perf_counter()
    model, tok = hive_main.load_model(args.adapter)
    embedder = SentenceTransformer(hive_main.EMBED_MODEL_NAME)

    stage_summaries = {}
    stage_timings = {}
    overall_passed = True
    stopped_early = False

    for st in stages:
        st_dir = os.path.join(out_dir, st)
        print("\n" + "#" * 70)
        print(f"# SINGLE SESSION STAGE: {st.upper()} -> {st_dir}")
        print("#" * 70, flush=True)
        t0 = time.perf_counter()
        stage_error = None
        try:
            summary = _execute_stage(
                st, args, st_dir, plans[st], prompts, fixtures_root, manifest,
                model=model, tok=tok, embedder=embedder, adapter_fp=adapter_fp,
            )
        except Exception as e:   # record it: the session summary must still be written
            import traceback
            traceback.print_exc()
            stage_error = f"{type(e).__name__}: {e}"
            summary = {"passed": False, "error": stage_error}
        elapsed_s = round(time.perf_counter() - t0, 1)
        st_passed = bool(summary.get("passed", False)) if isinstance(summary, dict) else False
        advisory = st in ADVISORY_STAGES
        stage_summaries[st] = {"passed": st_passed, "elapsed_s": elapsed_s, "out_dir": st_dir,
                               "advisory": advisory, **({"error": stage_error} if stage_error else {})}
        stage_timings[st] = elapsed_s
        print(f"[Stage {st.upper()}] {'PASS' if st_passed else 'FAIL'} in {elapsed_s}s"
              + (" (advisory: does not gate the session)" if advisory else "")
              + (f" -- {stage_error}" if stage_error else ""), flush=True)
        if not st_passed and advisory and not stage_error:
            continue
        if not st_passed:
            overall_passed = False
            if not args.continue_on_fail:
                stopped_early = True
                print(f"[Single Session] Stopping early after {st.upper()} failure (pass --continue-on-fail to run all).", flush=True)
                break

    session_summary = {
        "run": "single_session",
        "stages_requested": stages,
        "stages_completed": list(stage_summaries.keys()),
        "stopped_early": stopped_early,
        "passed": overall_passed and len(stage_summaries) == len(stages),
        "elapsed_s": round(time.perf_counter() - t_session, 1),
        "adapter": adapter_path,
        "adapter_sha256_16": adapter_fp,
        "seed": args.seed,
        "dtype": dtype_resolved,
        "dtype_env": dtype_env,
        "gpu": {"name": gpu_name, "vram_gb": vram_gb, "bf16_native": bf16},
        "stages": stage_summaries,
    }
    _write_json(os.path.join(out_dir, "single_session_summary.json"), session_summary)

    print("\n" + "=" * 70)
    print(f"SINGLE SESSION VERDICT: {'PASS (GO)' if session_summary['passed'] else 'FAIL (NO-GO)'} | total={session_summary['elapsed_s']}s")
    for st, info in stage_summaries.items():
        label = "PASS" if info["passed"] else ("FAIL*" if info.get("advisory") else "FAIL")
        print(f"  {st.upper():<6} {label:<6} ({info['elapsed_s']}s) -> {info['out_dir']}")
    if any(info.get("advisory") and not info["passed"] for info in stage_summaries.values()):
        print("  * advisory stage (12-item early signal); it does not decide the verdict.")
    print("=" * 70, flush=True)
    return 0 if session_summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
