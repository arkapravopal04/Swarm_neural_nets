"""watch_tower_gate.py -- Watch Tower Latent Gate (Phase 3 Ticket T3.2).

Single callable CLI that validates an unmerged Watch Tower LoRA adapter +
base model across three stages before promotion/merge:
  Stage A (Adapter Safety): unmerged check, adapter-off finite logits, finite W_a,
      and (when an adapter is required) an OFF -> ON -> OFF toggle: the adapter is
      live, its logits are finite, and switching it off restores the output.
  Stage B (Latent Structural Checks): checks.run_checks() with adapter OFF.
  Stage C (Colony Canary Smoke): canary-school (and canary-garden unless --fast)
      under HIVE_LATENT=full, HIVE_SERVING=v2.

Usage:
    python latent/watch_tower_gate.py [--adapter <path>] [--out <json_path>] [--fast] [--skip-canary]

--skip-canary runs Stages A and B only; the verdict is then NOT promotable
(passed=False), because only Stage C runs the adapter inside a colony.
"""

import argparse
import contextlib
import inspect
import json
import math
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import bench_runner  # noqa: E402
import colony_gates  # noqa: E402
import serving  # noqa: E402

if __package__:
    from . import checks, kv
else:
    from latent import checks, kv


DEFAULT_OUT_PATH = "watch_tower_latent_gate.json"

_GATE_A_TEXT = (
    "<|im_start|>user\n"
    "A tank holds 840 litres and drains at 35 litres per minute. A second pump adds "
    "12 litres per minute. How long until the tank is empty?<|im_end|>\n"
    "<|im_start|>assistant\n"
    "The net outflow is 35 - 12 = 23 litres per minute. Starting from 840 litres, "
    "the time to empty is 840 / 23, which is about 36.52 minutes.<|im_end|>\n"
)

_GATE_B_TEXT = (
    "<|im_start|>user\n"
    "From your work above, how many minutes until the tank is empty?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def _model_device(model):
    params = getattr(model, "parameters", None)
    if callable(params):
        try:
            first = next(params(), None)
            if first is not None and hasattr(first, "device"):
                return first.device
        except Exception:
            pass
    return torch.device(getattr(model, "device", "cpu"))


def _adapter_is_merged(model) -> bool:
    fn = getattr(serving, "_is_adapter_merged", None)
    if callable(fn):
        return bool(fn(model))
    return bool(getattr(model, "merged", False))


@contextlib.contextmanager
def _adapter_off_ctx(model):
    if _adapter_is_merged(model):
        raise TypeError("Adapter is merged in-place; cannot run with adapter disabled.")
    if hasattr(model, "disable_adapter"):
        with serving.adapter_off(model, force=True):
            yield
    elif getattr(model, "hive_no_adapter", False):
        yield
    else:
        yield


def _encode_gate_pair(model, tok):
    """Build (a_ids, b_ids) tensors on model's device safely across real and stub tokenizers."""
    dev = _model_device(model)
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)

    def _tok_ids(text):
        if tok is None:
            return None
        ids = None
        if hasattr(tok, "encode"):
            try:
                ids = tok.encode(text, add_special_tokens=False)
            except TypeError:
                ids = tok.encode(text)
        elif callable(tok):
            out = tok(text, add_special_tokens=False)
            ids = out["input_ids"] if isinstance(out, dict) else out
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        if not ids:
            return None
        if vocab_size:
            ids = [int(t) % int(vocab_size) for t in ids]
        else:
            ids = [int(t) for t in ids]
        return torch.tensor([ids], dtype=torch.long, device=dev)

    a_ids = _tok_ids(_GATE_A_TEXT)
    b_ids = _tok_ids(_GATE_B_TEXT)
    if a_ids is None or a_ids.shape[1] < 20 or b_ids is None or b_ids.shape[1] < 4:
        v = int(vocab_size or 512)
        gen = torch.Generator(device="cpu").manual_seed(0)
        a_ids = torch.randint(0, v, (1, 48), generator=gen).to(dev)
        b_ids = torch.randint(0, v, (1, 10), generator=gen).to(dev)
    return a_ids, b_ids


def _run_stage_a(model, sample_ids, adapter_path=None, base_logits=None) -> dict:
    """Stage A: Adapter safety (unmerged, adapter loaded when requested, finite adapter-off logits, finite W_a)."""
    unmerged = not _adapter_is_merged(model)
    # An adapter is required when a path was named, and also whenever the model
    # carries one (main.load_model(None) loads the default adapter): what is
    # loaded is what gets promoted, so it is what must be checked.
    named = bool(adapter_path and str(adapter_path).strip().lower() != "none")
    carried = hasattr(model, "disable_adapter") and not getattr(model, "hive_no_adapter", False)
    require_adapter = named or carried
    if unmerged:
        off_res = checks.check_adapter_off_kl(
            model,
            base_logits,
            sample_ids,
            require_adapter=require_adapter,
        )
    else:
        off_res = {"finite": False, "max_kl": None, "kl_checked": False, "adapter_loaded": False, "passed": False}

    if require_adapter and unmerged and off_res.get("passed"):
        toggle = checks.check_adapter_toggle(model, sample_ids)
    elif require_adapter:
        toggle = {"passed": False, "reason": "adapter-off check failed or adapter merged"}
    else:
        toggle = {"skipped": True, "reason": "no adapter required", "passed": True}

    wa, wa_rel_diff = kv.compute_wa(model)
    wa_finite = bool(torch.isfinite(wa).all()) and math.isfinite(float(wa_rel_diff))
    passed = bool(unmerged and off_res.get("passed") and toggle.get("passed") and wa_finite)
    return {
        "adapter_required": require_adapter,
        "adapter_toggle": toggle,
        "adapter_path": adapter_path,
        "adapter_unmerged": unmerged,
        "adapter_loaded": bool(off_res.get("adapter_loaded", hasattr(model, "disable_adapter"))),
        "adapter_off_finite": bool(off_res.get("finite")),
        "adapter_off_kl": off_res.get("max_kl"),
        "adapter_off_kl_checked": bool(off_res.get("kl_checked", False)),
        "wa_finite": wa_finite,
        "wa_rel_diff": float(wa_rel_diff),
        "wa_shape": list(wa.shape),
        "passed": passed,
    }


def _run_stage_b(model, a_ids, b_ids) -> dict:
    """Stage B: Latent structural checks with adapter OFF."""
    with _adapter_off_ctx(model):
        res = checks.run_checks(model, a_ids, b_ids, verbose=True)
    return dict(res)


def _select_canary_items(fast: bool):
    selected = ["canary-school"] if fast else ["canary-school", "canary-garden"]
    by_id = {c["id"]: dict(c) for c in bench_runner.CANARIES}
    return [by_id[cid] for cid in selected if cid in by_id]


def _default_run_canaries(model, tok, canary_items, canary_dir, *, seed: int = 24, embedder=None):
    import main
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
        embedder = SentenceTransformer(main.EMBED_MODEL_NAME)
    judge_fn, synth_fn = main.build_call_fns(model, tok)
    budget_override = main._budget_override_from_env()   # same rule as main.build_orchestrator
    energy_trace_path = os.path.join(canary_dir, "hive_energy_trace.jsonl")

    def make_colony():
        memory_store = MemoryStore(
            ghost_persist_path=os.path.join(canary_dir, "ghosts", uuid.uuid4().hex[:8]),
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

    return bench_runner.run_bench(make_colony, canary_items, canary_dir, seed=seed)


def _invoke_run_canaries(fn, canary_items, canary_dir):
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if has_varargs or len(pos) >= 2:
        return fn(canary_items, canary_dir)
    if len(pos) == 1:
        return fn(canary_items)
    return fn()


def _read_jsonl_if_exists(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize_canary_outputs(raw, canary_dir: Path):
    summaries = {}
    answers = {}

    if isinstance(raw, dict):
        if "summary" in raw or "answers" in raw:
            for row in raw.get("summary") or []:
                if isinstance(row, dict) and "id" in row:
                    summaries[row["id"]] = dict(row)
            ans = raw.get("answers") or {}
            if isinstance(ans, dict):
                answers.update({k: ("" if v is None else str(v)) for k, v in ans.items()})
            elif isinstance(ans, list):
                for row in ans:
                    if isinstance(row, dict) and "id" in row:
                        answers[row["id"]] = "" if row.get("answer") is None else str(row.get("answer"))
        else:
            for item_id, payload in raw.items():
                if isinstance(payload, dict):
                    row = {"id": item_id, **payload}
                    summaries[item_id] = row
                    if "answer" in payload:
                        answers[item_id] = "" if payload["answer"] is None else str(payload["answer"])
    elif isinstance(raw, list):
        for row in raw:
            if isinstance(row, dict) and "id" in row:
                summaries[row["id"]] = dict(row)
                if "answer" in row:
                    answers[row["id"]] = "" if row["answer"] is None else str(row["answer"])

    for row in _read_jsonl_if_exists(canary_dir / "summary.jsonl"):
        if "id" in row:
            summaries.setdefault(row["id"], row)
            summaries[row["id"]].update(row)
    for row in _read_jsonl_if_exists(canary_dir / "answers.jsonl"):
        if "id" in row:
            answers[row["id"]] = "" if row.get("answer") is None else str(row.get("answer"))

    return summaries, answers


def _run_stage_c(model, tok, *, fast: bool, run_canaries_fn=None, seed: int = 24,
                 embedder=None, stage_c_dir=None) -> dict:
    """Stage C: Colony canary smoke under HIVE_LATENT=full, HIVE_SERVING=v2.

    With stage_c_dir the canary logs and answers are kept there (evidence for a
    failed gate); otherwise a temporary directory is used.
    """
    canary_items = _select_canary_items(fast)
    old_latent = os.environ.get("HIVE_LATENT")
    old_serving = os.environ.get("HIVE_SERVING")
    os.environ["HIVE_LATENT"] = "full"
    os.environ["HIVE_SERVING"] = "v2"
    try:
        if stage_c_dir is not None:
            Path(stage_c_dir).mkdir(parents=True, exist_ok=True)
            dir_ctx = contextlib.nullcontext(str(stage_c_dir))
        else:
            dir_ctx = tempfile.TemporaryDirectory(prefix="watch_tower_canary_")
        with dir_ctx as tmpdir:
            canary_dir = Path(tmpdir)
            if run_canaries_fn is not None:
                raw = _invoke_run_canaries(run_canaries_fn, canary_items, str(canary_dir))
            else:
                raw = _default_run_canaries(model, tok, canary_items, str(canary_dir), seed=seed,
                                            embedder=embedder)
            summaries, answers = _normalize_canary_outputs(raw, canary_dir)
    finally:
        if old_latent is None:
            os.environ.pop("HIVE_LATENT", None)
        else:
            os.environ["HIVE_LATENT"] = old_latent
        if old_serving is None:
            os.environ.pop("HIVE_SERVING", None)
        else:
            os.environ["HIVE_SERVING"] = old_serving

    item_results = {}
    all_passed = True
    for item in canary_items:
        cid = item["id"]
        row = summaries.get(cid)
        if row is None:
            item_results[cid] = {
                "present": False,
                "status": "missing",
                "oom_fallbacks": None,
                "passed": False,
            }
            all_passed = False
            continue
        status = row.get("status")
        status_ok = status == "ok"
        raw_oom = row.get("oom_fallbacks")
        has_telemetry_err = bool(row.get("telemetry_error"))
        if raw_oom is None or has_telemetry_err:
            oom_fallbacks = None
            oom_ok = False
        else:
            oom_fallbacks = int(raw_oom)
            oom_ok = oom_fallbacks == 0
        entry = {
            "present": True,
            "status": status,
            "oom_fallbacks": oom_fallbacks,
            "telemetry_error": row.get("telemetry_error"),
        }
        item_ok = status_ok and oom_ok
        if cid == "canary-school":
            ans_text = answers.get(cid) if cid in answers else (row.get("answer") or "")
            school_flags = {k: bool(fn(ans_text or "")) for k, fn in colony_gates.SCHOOL_CHECKS.items()}
            school_ok = all(school_flags.values())
            entry["school_checks"] = school_flags
            entry["school_passed"] = school_ok
            item_ok = item_ok and school_ok
        elif cid == "canary-garden":
            ans_text = answers.get(cid) if cid in answers else (row.get("answer") or "")
            stripped_len = len(str(ans_text or "").strip())
            non_empty_ok = stripped_len >= 20
            entry["answer_len"] = stripped_len
            entry["answer_nonempty"] = non_empty_ok
            item_ok = item_ok and non_empty_ok
        entry["passed"] = bool(item_ok)
        item_results[cid] = entry
        if not item_ok:
            all_passed = False

    return {
        "fast": bool(fast),
        "seed": int(seed),
        "out_dir": str(stage_c_dir) if stage_c_dir is not None else None,
        "env": {"HIVE_LATENT": "full", "HIVE_SERVING": "v2"},
        "items": item_results,
        "passed": bool(all_passed and item_results),
    }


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


def _write_verdict(out_path, verdict: dict) -> None:
    if not out_path:
        return
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_json_safe(verdict), f, indent=2)


def run_watch_tower_gate(
    model,
    tok,
    *,
    adapter_path=None,
    out_path=None,
    fast=False,
    run_canaries_fn=None,
    skip_canary=False,
    seed: int = 24,
    base_logits=None,
    embedder=None,
    stage_c_dir=None,
) -> dict:
    """Run the 3-stage Watch Tower Latent Gate and write the JSON verdict.

    Fails closed: an exception in any stage is recorded in the verdict
    (passed=False) and the verdict file is still written.
    """
    t0 = time.perf_counter()

    def _failed(stage_name, err, **stages):
        verdict = {"passed": False, "promotable": False, "error": {"stage": stage_name, "detail": err}}
        for name in ("stage_a", "stage_b", "stage_c"):
            verdict[name] = stages.get(name) or {"skipped": True, "reason": f"{stage_name}_error", "passed": False}
        verdict["elapsed_s"] = round(time.perf_counter() - t0, 3)
        _write_verdict(out_path, verdict)
        return verdict

    try:
        a_ids, b_ids = _encode_gate_pair(model, tok)
        sample_ids = a_ids[:, :min(16, a_ids.shape[1])]
        stage_a = _run_stage_a(model, sample_ids, adapter_path=adapter_path, base_logits=base_logits)
    except Exception as e:
        return _failed("stage_a", f"{type(e).__name__}: {e}")
    if not stage_a["passed"]:
        stage_b = {"skipped": True, "reason": "stage_a_failed", "passed": False}
        stage_c = {"skipped": True, "reason": "stage_a_failed", "passed": False}
        verdict = {
            "passed": False,
            "promotable": False,
            "stage_a": stage_a,
            "stage_b": stage_b,
            "stage_c": stage_c,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        _write_verdict(out_path, verdict)
        return verdict

    try:
        stage_b = _run_stage_b(model, a_ids, b_ids)
    except Exception as e:
        return _failed("stage_b", f"{type(e).__name__}: {e}", stage_a=stage_a)
    if not stage_b["passed"]:
        stage_c = {"skipped": True, "reason": "stage_b_failed", "passed": False}
        verdict = {
            "passed": False,
            "promotable": False,
            "stage_a": stage_a,
            "stage_b": stage_b,
            "stage_c": stage_c,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        _write_verdict(out_path, verdict)
        return verdict

    if skip_canary:
        # Stages A/B never run the adapter inside a colony: without Stage C the
        # adapter is not shown safe, so a skipped canary is never a PASS.
        stage_c = {"skipped": True, "reason": "skip_canary", "passed": False}
    else:
        try:
            stage_c = _run_stage_c(model, tok, fast=fast, run_canaries_fn=run_canaries_fn, seed=seed,
                                   embedder=embedder, stage_c_dir=stage_c_dir)
        except Exception as e:
            return _failed("stage_c", f"{type(e).__name__}: {e}", stage_a=stage_a, stage_b=stage_b)

    passed = bool(stage_a["passed"] and stage_b["passed"] and stage_c["passed"])
    verdict = {
        "passed": passed,
        "promotable": passed,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "stage_c": stage_c,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    _write_verdict(out_path, verdict)
    return verdict


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None, help="Path to unmerged LoRA adapter (or 'none' for base model)")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output JSON verdict path")
    ap.add_argument("--seed", type=int, default=24, help="Random seed for Stage C canary smoke")
    ap.add_argument("--fast", action="store_true", help="Run canary-school only in Stage C (skip canary-garden)")
    ap.add_argument("--skip-canary", action="store_true", help="Skip Stage C colony canary smoke")
    args = ap.parse_args(argv)

    import main as hive_main
    adapter_path = args.adapter or hive_main._adapter_path_from_env()   # what load_model will load
    model, tok = hive_main.load_model(adapter_path)
    verdict = run_watch_tower_gate(
        model,
        tok,
        adapter_path=adapter_path,
        out_path=args.out,
        fast=args.fast,
        skip_canary=args.skip_canary,
        seed=args.seed,
    )
    tag = lambda ok: "PASS" if ok else "FAIL"
    print(f"Stage A (adapter safety):    {tag(verdict['stage_a']['passed'])}")
    print(f"Stage B (latent structural): {tag(verdict['stage_b']['passed'])}")
    c_skipped = bool(verdict["stage_c"].get("reason") == "skip_canary")
    c_status = "SKIP (not promotable)" if c_skipped else tag(verdict["stage_c"]["passed"])
    print(f"Stage C (colony canary):     {c_status}")
    if verdict.get("error"):
        print(f"Error in {verdict['error']['stage']}: {verdict['error']['detail']}")
    print(f"Watch Tower Gate: {tag(verdict['passed'])} ({verdict['elapsed_s']:.2f}s) -> {args.out}")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
