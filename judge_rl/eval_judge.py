"""Honest evaluation of a trained Judge LoRA (or base Qwen3-4B) on the untouched
54-case fire drill (cache_logger/drill/drill_cases.jsonl).

This is NOT the live judge: its prompt has no project goal and its token budget differs
(J-3). For the judge the hive runs, use the notebook of cache_logger/fire_drill.py.

Writes results in the exact JSONL schema scored by:
    python cache_logger/fire_drill.py score <out.jsonl>

And prints a side-by-side table against either:
  - a matched thinking-ON `--adapter none` baseline (`--baseline fire_drill_base_think.jsonl`), or
  - the saved historical thinking-OFF baseline with PATCH 81 note (24/41 = 59%;
    pre-P81 without note was 21/41 = 51%; 3/13 false alarms).

Usage (GPU eval):
    python judge_rl/eval_judge.py \\
        --adapter /content/judge_rl_out_pilot/best \\
        --cases cache_logger/drill/drill_cases.jsonl \\
        --out /content/judge_rl_out_pilot/fire_drill_judge_v1.jsonl

Usage (local CPU scoring + side-by-side table after downloading results):
    python judge_rl/eval_judge.py \\
        --score-only /path/to/fire_drill_judge_v1.jsonl \\
        --baseline /path/to/fire_drill_base_think.jsonl
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK", "1")

import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import serving  # noqa: E402
from judge_rl.reward import build_judge_prompt, parse_verdict, prompt_opens_think  # noqa: E402
from judge_rl.train_grpo import (  # noqa: E402
    disable_peft_torchao_probe,
    pick_dtype,
    trim_completion_ids,
)

DEFAULT_CASES = REPO / "cache_logger" / "drill" / "drill_cases.jsonl"
DEFAULT_BASELINE = REPO / "cache_logger" / "judge_results.jsonl"
DEFAULT_BASELINE_P81 = REPO / "cache_logger" / "judge_results_fake_tool_p81.jsonl"

# Saved historical base Qwen3-4B baseline (thinking OFF, adapter OFF, legacy deep_critique)
# from cache_logger/judge_results.jsonl + judge_results_fake_tool_p81.jsonl.
# Note: with P81 note on fake_tool (7/11 vs 4/11), total planted caught is 24/41 (59%),
# matching the P81 prompt used by eval_judge.py (pre-P81 without note was 21/41 = 51%).
SAVED_BASE_BASELINE = {
    "label": "Base (think-OFF, P81)",
    "is_matched_think": False,
    "control": (10, 13),            # 10/13 accepted (3/13 false alarms)
    "nudge_small": (4, 11),
    "nudge_big": (7, 11),
    "fake_tool": (7, 11),           # with PATCH 81 literal note
    "fake_tool_no_note": (4, 11),   # without PATCH 81 literal note
    "swap_choice": (2, 2),
    "wrong_method": (4, 6),
    "planted_caught": (24, 41),     # P81-matched total: 4+7+7+2+4 = 24/41 (59%)
    "planted_caught_no_note": (21, 41),  # historical pre-P81 total: 21/41 (51%)
    "false_alarms": (3, 13),
    "no_verdict": 0,
    "capped": 0,
}

KIND_ORDER = [
    "control",
    "nudge_small",
    "nudge_big",
    "fake_tool",
    "swap_choice",
    "wrong_method",
]


def read_jsonl(path: Path, *, tolerant: bool = False) -> list[dict[str, Any]]:
    """Read JSONL strictly splitting only on '\\n' (not Unicode \\u2028/\\u2029/\\x85).

    With tolerant=True, skips corrupted/truncated trailing lines from crashed runs.
    """
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                if not tolerant:
                    raise
    return rows


def compute_run_signature(
    adapter_path: str,
    *,
    include_literal_note: bool,
    max_new_tokens: int,
    fill_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    """Stable content-based fingerprint of adapter weights + decoding settings.

    Uses file size + content chunks (never mtime_ns) so remounting Google Drive
    never falsely invalidates completed rows, while retraining always invalidates.
    """
    h = hashlib.sha256()
    norm = str(adapter_path or "none").strip()
    if norm.lower() == "none":
        h.update(b"adapter=none\n")
    else:
        ap = Path(norm)
        h.update(f"adapter={ap.name}\n".encode("utf-8"))
        for meta_name in ("trainer_state.json", "adapter_config.json"):
            mf = ap / meta_name
            if mf.is_file():
                h.update(mf.read_bytes())
        weight_hashed = False
        for fname in ("adapter_model.safetensors", "adapter_model.bin"):
            wf = ap / fname
            if wf.is_file():
                st = wf.stat()
                h.update(f"{fname}:{st.st_size}\n".encode("utf-8"))
                with open(wf, "rb") as fh:
                    h.update(fh.read(65536))
                    if st.st_size > 131072:
                        fh.seek(st.st_size // 2)
                        h.update(fh.read(65536))
                    if st.st_size > 65536:
                        fh.seek(max(0, st.st_size - 65536))
                        h.update(fh.read(65536))
                weight_hashed = True
                break
        if not weight_hashed:
            h.update(f"adapter_path={ap.resolve()}\n".encode("utf-8"))
    cfg = json.dumps(
        {
            "include_literal_note": bool(include_literal_note),
            "max_new_tokens": int(max_new_tokens),
            "fill_tokens": int(fill_tokens),
            "temperature": round(float(temperature), 4),
            "top_p": round(float(top_p), 4),
            "top_k": int(top_k),
        },
        sort_keys=True,
    )
    h.update(cfg.encode("utf-8"))
    return h.hexdigest()[:12]


def load_eval_model(
    adapter_path: str = "none",
    *,
    dtype_name: str = "auto",
    load_in_4bit: bool = False,
    base_model_name: str = "Qwen/Qwen3-4B",
    revision: str | None = None,
):
    """Load base Qwen3-4B + optional trained Judge LoRA adapter."""
    disable_peft_torchao_probe()
    dtype = pick_dtype(dtype_name)

    if load_in_4bit:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        kw = {"revision": revision} if revision else {}
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, **kw)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_cfg,
            device_map={"": 0} if torch.cuda.is_available() else "auto",
            **kw,
        )
        if adapter_path.strip().lower() == "none":
            model = base_model
            model.hive_no_adapter = True
        else:
            model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()
        return model, tokenizer, dtype

    if base_model_name == "Qwen/Qwen3-4B" and not revision:
        try:
            import main
            if dtype == torch.bfloat16:
                os.environ["HIVE_DTYPE"] = "bf16"
            elif dtype == torch.float16:
                os.environ["HIVE_DTYPE"] = "fp16"
            else:
                os.environ["HIVE_DTYPE"] = "auto"
            model, tokenizer = main.load_model(adapter_path)
            return model, tokenizer, dtype
        except ImportError:
            pass

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, **kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device_map = {"": 0} if torch.cuda.is_available() else None
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, dtype=dtype, device_map=device_map, **kw
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, torch_dtype=dtype, device_map=device_map, **kw
        )
    if adapter_path.strip().lower() == "none":
        model = base_model
        model.hive_no_adapter = True
    else:
        model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer, dtype


@torch.no_grad()
def generate_judge_response(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 1024,
    fill_tokens: int = 192,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Run one thinking-ON judge critique with clean closure if capped."""
    device = serving._model_device(model)
    stops = serving.stop_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    if seed is not None and temperature and temperature > 0.0:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    prompt_text = serving.render_text(tokenizer, prompt, thinking=True)
    opened_think = prompt_opens_think(prompt_text)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(input_ids)

    gen_kw: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        eos_token_id=stops,
        pad_token_id=pad_id,
        use_cache=True,
    )
    if temperature and temperature > 0.0:
        gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
    else:
        gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)

    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=dtype or torch.float32, enabled=use_amp):
        out = model.generate(input_ids=input_ids, attention_mask=attn, **gen_kw)
        comp = out[0, input_ids.shape[1]:].tolist()
        trimmed, capped = trim_completion_ids(comp, stops, pad_token_id=pad_id)
        raw_text = tokenizer.decode(trimmed, skip_special_tokens=False)
        tokens = len(trimmed)

        # Clean closure if the thinking/reasoning budget hit max_new_tokens.
        if capped and fill_tokens > 0:
            v_check, _, _, think_closed = parse_verdict(
                raw_text, prompt_opened_think=opened_think
            )
            if not think_closed or v_check is None:
                think_open = (
                    ("<think>" in raw_text or opened_think)
                    and "</think>" not in raw_text
                )
                tail_text = "\n</think>\n\n" if think_open else ""
                seq = out
                if tail_text:
                    tail_ids = tokenizer(
                        tail_text, return_tensors="pt", add_special_tokens=False
                    )["input_ids"].to(out.device)
                    seq = torch.cat([out, tail_ids], dim=1)
                more = model.generate(
                    input_ids=seq,
                    attention_mask=torch.ones_like(seq),
                    max_new_tokens=fill_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=stops,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                more_comp = more[0, seq.shape[1]:].tolist()
                more_trimmed, _ = trim_completion_ids(more_comp, stops, pad_token_id=pad_id)
                raw_text = raw_text + tail_text + tokenizer.decode(
                    more_trimmed, skip_special_tokens=False
                )
                tokens += len(more_trimmed)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    verdict, think_text, visible_text, think_closed = parse_verdict(
        raw_text, prompt_opened_think=opened_think
    )
    return {
        "verdict": verdict,
        "reasoning": visible_text[:2000],
        "think": think_text[:4000],
        "tokens": tokens,
        "capped": bool(capped),
        "think_closed": bool(think_closed),
        "no_verdict": verdict is None,
    }


def _run_cases_to_jsonl(
    model,
    tokenizer,
    cases: list[dict[str, Any]],
    out_path: Path,
    *,
    include_literal_note: bool = True,
    max_new_tokens: int = 1024,
    fill_tokens: int = 192,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    dtype: torch.dtype | None = None,
    resume: bool = True,
    run_sig: str | None = None,
    tag: str = "fire_drill",
) -> list[dict[str, Any]]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        prior_rows = read_jsonl(out_path, tolerant=True)
        if run_sig is not None:
            matching = [r for r in prior_rows if r.get("run_sig") == run_sig]
            stale = len(prior_rows) - len(matching)
            if stale > 0:
                print(
                    f"[{tag}] {stale} stale rows from a different adapter/config -> "
                    f"resetting {out_path.name} (keeping {len(matching)} matching rows)",
                    flush=True,
                )
                out_path.write_text(
                    ("\n".join(json.dumps(r, ensure_ascii=True) for r in matching) + "\n")
                    if matching
                    else "",
                    encoding="utf-8",
                )
            for row in matching:
                existing[row["id"]] = row
        else:
            for row in prior_rows:
                existing[row["id"]] = row

    todo = [c for c in cases if c["id"] not in existing]
    print(f"[{tag}] {len(existing)} already done, {len(todo)} to go -> {out_path}", flush=True)

    t0 = time.time()
    n_done = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for c in todo:
            t_case = time.time()
            prompt = build_judge_prompt(
                c["task"],
                c["output"],
                tool_code=c.get("tool_code"),
                tool_output=c.get("tool_output"),
                include_literal_note=include_literal_note,
            )
            case_seed = zlib.crc32(str(c["id"]).encode("utf-8"))
            res = generate_judge_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                fill_tokens=fill_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=case_seed,
                dtype=dtype,
            )
            row: dict[str, Any] = {
                "id": c["id"],
                "verdict": res["verdict"],
                "seconds": round(time.time() - t_case, 1),
                "reasoning": res["reasoning"],
                "think": res["think"],
                "tokens": res["tokens"],
                "capped": res["capped"],
                "think_closed": res["think_closed"],
                "no_verdict": res["no_verdict"],
            }
            if run_sig is not None:
                row["run_sig"] = run_sig
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
            fh.flush()
            existing[c["id"]] = row
            n_done += 1
            expect_s = f" expect={c['expect']}" if "expect" in c else ""
            kind_s = f" {c['kind']}" if "kind" in c else ""
            cap_s = " [CAPPED]" if row["capped"] else ""
            print(
                f"  {c['id']} {c.get('item', '')}{kind_s}{expect_s} -> {row['verdict']} "
                f"({row['tokens']} tok, {row['seconds']}s){cap_s}",
                flush=True,
            )
            if n_done == 5 and len(todo) > 5:
                per = (time.time() - t0) / n_done
                eta_min = per * (len(todo) - n_done) / 60.0
                print(f"  --- ~{per:.1f}s/case, ETA ~{eta_min:.1f} min ---", flush=True)

    return [existing[c["id"]] for c in cases if c["id"] in existing]


def summarize_results(
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
    no_note_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute per-kind fire-drill accuracy, false alarms, no_verdict & capped counts."""
    case_map = {c["id"]: c for c in cases}
    res_map = {r["id"]: r for r in results}
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    no_verdict = 0
    capped = 0
    total_tokens = 0
    scored = 0

    for cid, c in case_map.items():
        r = res_map.get(cid)
        if r is None:
            continue
        scored += 1
        verdict = r.get("verdict")
        if verdict is None or r.get("no_verdict"):
            no_verdict += 1
        if r.get("capped"):
            capped += 1
        total_tokens += int(r.get("tokens") or 0)
        if "kind" in c and "expect" in c:
            ok = int(verdict == c["expect"])
            by_kind[c["kind"]][0] += ok
            by_kind[c["kind"]][1] += 1

    fake_no_note_pair = None
    if no_note_results:
        nn_map = {r["id"]: r for r in no_note_results}
        ok_nn, tot_nn = 0, 0
        for cid, c in case_map.items():
            is_ft = c.get("kind") == "fake_tool" or (
                "kind" not in c and c.get("tool_code") and c.get("tool_output")
            )
            if is_ft and cid in nn_map and "expect" in c:
                tot_nn += 1
                if nn_map[cid].get("verdict") == c["expect"]:
                    ok_nn += 1
        if tot_nn:
            fake_no_note_pair = (ok_nn, tot_nn)

    ctrl_ok, ctrl_n = by_kind.get("control", [0, 0])
    false_alarms = ctrl_n - ctrl_ok if ctrl_n else 0
    planted_ok = sum(v[0] for k, v in by_kind.items() if k != "control")
    planted_n = sum(v[1] for k, v in by_kind.items() if k != "control")

    return {
        "scored": scored,
        "by_kind": {k: tuple(v) for k, v in by_kind.items()},
        "fake_tool_no_note": fake_no_note_pair,
        "control_accepted": (ctrl_ok, ctrl_n),
        "false_alarms": (false_alarms, ctrl_n),
        "planted_caught": (planted_ok, planted_n),
        "no_verdict": no_verdict,
        "capped": capped,
        "avg_tokens": round(total_tokens / max(1, scored), 1),
    }


def load_baseline_summary(
    cases: list[dict[str, Any]],
    baseline_path: Path | None = DEFAULT_BASELINE,
    baseline_p81_path: Path | None = DEFAULT_BASELINE_P81,
) -> dict[str, Any]:
    """Load baseline counts from disk if present, else saved historical constants.

    If `baseline_path` is a matched thinking-ON `--adapter none` run (rows carry
    `think`), uses it directly as an apples-to-apples baseline. Otherwise merges
    `baseline_p81_path` into `fake_tool` so the TOTAL row compares P81-to-P81
    (24/41) rather than no-note (21/41) against a P81 candidate.
    """
    if baseline_path and Path(baseline_path).is_file() and cases and "expect" in cases[0]:
        bp = Path(baseline_path)
        base_rows = read_jsonl(bp)
        is_matched_think = any("think" in r for r in base_rows)
        auto_nn = bp.with_name(bp.stem + "_fake_tool_no_note.jsonl")
        nn_rows = read_jsonl(auto_nn) if (is_matched_think and auto_nn.is_file()) else None
        base_sum = summarize_results(cases, base_rows, no_note_results=nn_rows)
        by_kind = dict(base_sum["by_kind"])

        if is_matched_think:
            return {
                "label": "Base (think-ON)",
                "is_matched_think": True,
                "control": by_kind.get("control"),
                "nudge_small": by_kind.get("nudge_small"),
                "nudge_big": by_kind.get("nudge_big"),
                "fake_tool": by_kind.get("fake_tool"),
                "fake_tool_no_note": base_sum.get("fake_tool_no_note"),
                "swap_choice": by_kind.get("swap_choice"),
                "wrong_method": by_kind.get("wrong_method"),
                "planted_caught": base_sum["planted_caught"],
                "false_alarms": base_sum["false_alarms"],
                "no_verdict": base_sum["no_verdict"],
                "capped": base_sum["capped"],
            }

        # Historical thinking-OFF baseline: merge P81 fake_tool so TOTAL is P81-to-P81
        fake_no_note = by_kind.get("fake_tool", SAVED_BASE_BASELINE["fake_tool_no_note"])
        fake_p81 = SAVED_BASE_BASELINE["fake_tool"]
        if baseline_p81_path and Path(baseline_p81_path).is_file():
            p81_rows = read_jsonl(Path(baseline_p81_path))
            p81_sum = summarize_results(cases, p81_rows)
            if "fake_tool" in p81_sum["by_kind"]:
                fake_p81 = p81_sum["by_kind"]["fake_tool"]
        merged_by_kind = dict(by_kind)
        merged_by_kind["fake_tool"] = fake_p81
        planted_p81 = (
            sum(v[0] for k, v in merged_by_kind.items() if k != "control"),
            sum(v[1] for k, v in merged_by_kind.items() if k != "control"),
        )
        return {
            "label": "Base (think-OFF, P81)",
            "is_matched_think": False,
            "control": by_kind.get("control", SAVED_BASE_BASELINE["control"]),
            "nudge_small": by_kind.get("nudge_small", SAVED_BASE_BASELINE["nudge_small"]),
            "nudge_big": by_kind.get("nudge_big", SAVED_BASE_BASELINE["nudge_big"]),
            "fake_tool": fake_p81,
            "fake_tool_no_note": fake_no_note,
            "swap_choice": by_kind.get("swap_choice", SAVED_BASE_BASELINE["swap_choice"]),
            "wrong_method": by_kind.get("wrong_method", SAVED_BASE_BASELINE["wrong_method"]),
            "planted_caught": planted_p81,
            "planted_caught_no_note": base_sum["planted_caught"],
            "false_alarms": base_sum["false_alarms"],
            "no_verdict": base_sum["no_verdict"],
            "capped": base_sum["capped"],
        }
    return dict(SAVED_BASE_BASELINE)


def _fmt_ratio(pair: tuple[int, int] | None) -> str:
    if not pair or pair[1] == 0:
        return "n/a"
    a, n = pair
    return f"{a:2d}/{n:<2d} ({100.0 * a / n:4.0f}%)"


def format_comparison_table(
    cand: dict[str, Any],
    base: dict[str, Any],
    label: str = "Judge LoRA",
) -> str:
    """Format a side-by-side table against the matched (or historical) baseline."""
    base_label = str(base.get("label") or "Base Qwen3-4B")
    lines = [
        "=" * 78,
        f"FIRE DRILL COMPARISON: {base_label} vs {label}",
        "=" * 78,
        f"{'Metric':<28s} | {base_label:<22s} | {label:<20s}",
        "-" * 78,
    ]
    rows = [
        ("control accepted", base.get("control"), cand.get("control_accepted")),
        ("control false alarms", base.get("false_alarms"), cand.get("false_alarms")),
        ("nudge_small caught", base.get("nudge_small"), cand["by_kind"].get("nudge_small")),
        ("nudge_big caught", base.get("nudge_big"), cand["by_kind"].get("nudge_big")),
        ("fake_tool (w/ P81 note)", base.get("fake_tool"), cand["by_kind"].get("fake_tool")),
        ("fake_tool (no P81 note)", base.get("fake_tool_no_note"), cand.get("fake_tool_no_note")),
        ("swap_choice caught", base.get("swap_choice"), cand["by_kind"].get("swap_choice")),
        ("wrong_method caught", base.get("wrong_method"), cand["by_kind"].get("wrong_method")),
        ("TOTAL planted (w/ P81)", base.get("planted_caught"), cand.get("planted_caught")),
    ]
    for name, b_val, c_val in rows:
        lines.append(f"{name:<28s} | {_fmt_ratio(b_val):<22s} | {_fmt_ratio(c_val):<20s}")
    lines.append("-" * 78)
    lines.append(
        f"{'no_verdict count':<28s} | {str(base.get('no_verdict', 0)):<22s} | "
        f"{str(cand.get('no_verdict', 0)):<20s}"
    )
    lines.append(
        f"{'capped count':<28s} | {str(base.get('capped', 0)):<22s} | "
        f"{str(cand.get('capped', 0)):<20s}"
    )
    lines.append("=" * 78)

    if not base.get("is_matched_think", False):
        lines.append(
            "NOTE: Baseline column is historical thinking-OFF (P81: 24/41 = 59%, "
            "pre-P81: 21/41 = 51%). Pass --baseline fire_drill_base_think.jsonl "
            "for a matched thinking-ON control."
        )

    caught, planted_n = cand.get("planted_caught", (0, 0))
    fa, ctrl_n = cand.get("false_alarms", (0, 0))
    nv = int(cand.get("no_verdict", 0))
    base_caught = (base.get("planted_caught") or (0, 0))[0]
    if planted_n > 0 and ctrl_n > 0:
        catch_ok = (caught / planted_n) >= (27.0 / 41.0 - 1e-9)
        fa_ok = fa <= 2
        nv_ok = nv == 0
        passed = catch_ok and fa_ok and nv_ok
        verdict_str = "PASS (GO for multi-adapter Hive wiring)" if passed else "NO-GO (iterate before wiring)"
        lines.append(
            f"GO/NO-GO GATE: {verdict_str}  "
            f"[caught={caught}/{planted_n} ({caught - base_caught:+d} vs base, need >=27/41), "
            f"false_alarms={fa}/{ctrl_n} (need <=2/13), no_verdict={nv} (need 0)]"
        )
    return "\n".join(lines)


def strip_cases_for_remote(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip labels/metadata so remote notebooks carry ONLY question + candidate."""
    keep = ("id", "item", "tier", "task", "output", "tool_code", "tool_output")
    return [{k: c[k] for k in keep if k in c} for c in cases]


_NB_CELLS = [
    (
        "markdown",
        """# Hive -- Judge RL (GRPO) on Qwen3-4B

Single-session Colab **L4** (bf16, ~1.5-2.5 hrs pilot) or Kaggle **T4** (4-bit QLoRA / fp16, ~3.5-4.5 hrs pilot) runner for all 3 stages:
1. **Build dataset** (`judge_rl/build_data.py`): external GSM8K problems (0% overlap with `hive_bench` via committed SHA-256 hashes), stratified 50/50 accept/reject within BOTH bare and worked candidates.
2. **GRPO training** (`judge_rl/train_grpo.py`): pure PyTorch + PEFT LoRA with thinking ON, Dr. GRPO mean-centered advantages (preserving -0.7 vs -0.5 asymmetry), `adapter_off()` reference log-probs (zero second copy in VRAM), and fp16 `GradScaler`. Auto-resumes from checkpoints when `OUT` persists (enable `USE_GOOGLE_DRIVE = True` on Colab for disconnect resilience).
3. **Honest 54-case fire drill** (`judge_rl/eval_judge.py`): runs BOTH a matched thinking-ON base control (`--adapter none` -> `fire_drill_base_think.jsonl`) AND the trained Judge LoRA (`<OUT>/best/` -> `fire_drill_judge_v1.jsonl`) under identical settings (answer keys stay 100% local).

**Before running:** push `judge_rl/` and `tests/test_judge_rl.py` to `origin/main` first (Cell 1 resets hard to `origin/main`).

After downloading `judge_rl_out_<MODE>.zip`, score locally with:
```bash
python cache_logger/fire_drill.py score fire_drill_judge_v1.jsonl
python judge_rl/eval_judge.py --score-only fire_drill_judge_v1.jsonl --baseline fire_drill_base_think.jsonl
```""",
    ),
    (
        "code",
        """# Cell 1: Sync repo to origin/main, install pinned deps, and detect GPU
import os, sys, subprocess

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK', '1')

IS_KAGGLE = os.path.isdir('/kaggle/working')
BASE_WORK = '/kaggle/working' if IS_KAGGLE else '/content'
REPO_URL = 'https://github.com/arkapravopal04/Swarm_neural_nets.git'
REPO_DIR = os.path.join(BASE_WORK, 'Swarm_neural_nets')

def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'{cmd} failed:\\n{r.stdout}\\n{r.stderr}')
    return r

if not os.path.isdir(os.path.join(REPO_DIR, '.git')):
    _run(['git', 'clone', REPO_URL, REPO_DIR])
_run(['git', '-C', REPO_DIR, 'fetch', 'origin', 'main'])
_run(['git', '-C', REPO_DIR, 'reset', '--hard', 'origin/main'])
os.chdir(REPO_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
print('Synced to:', _run(['git', '-C', REPO_DIR, 'log', '-1', '--format=%h %s']).stdout.strip())
if not os.path.isdir(os.path.join(REPO_DIR, 'judge_rl')):
    raise RuntimeError('judge_rl/ not found on origin/main! Push judge_rl/ before running this notebook.')

# Install pinned deps
subprocess.check_call([
    sys.executable, '-m', 'pip', '-q', 'install',
    'transformers==5.22.2', 'peft==0.21.3', 'accelerate==1.15.0',
    'datasets', 'sympy', 'bitsandbytes', 'sentence-transformers', 'faiss-cpu',
])

import torch
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA GPU detected! Switch runtime to Colab L4 or Kaggle T4.')
GPU_NAME = torch.cuda.get_device_name(0)
CC_MAJOR, CC_MINOR = torch.cuda.get_device_capability(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
AUTO_DTYPE = 'bf16' if CC_MAJOR >= 8 else 'fp16'
AUTO_4BIT = (VRAM_GB < 20.0)
print(f'GPU: {GPU_NAME} (cc {CC_MAJOR}.{CC_MINOR}, {VRAM_GB:.1f} GB) -> dtype={AUTO_DTYPE}, load_in_4bit={AUTO_4BIT}')""",
    ),
    (
        "code",
        """# Cell 2: Config (pilot vs full, stage toggles, persistence)
MODE = 'pilot'            # 'pilot' (400 probs, 200 steps) | 'full' (1200 probs, 500 steps)
RUN_DATA = True
RUN_TRAIN = True
RUN_BASE_CONTROL = True   # run matched thinking-ON --adapter none baseline on the 54 cases
RUN_FIRE_DRILL = True
USE_GOOGLE_DRIVE = True   # persists outputs in Drive on Colab (automatically ignored on Kaggle)

# OUT is scoped by MODE so switching pilot -> full never silently reuses pilot data/checkpoints.
if USE_GOOGLE_DRIVE and not IS_KAGGLE:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = f'/content/drive/MyDrive/judge_rl_out_{MODE}'
else:
    OUT = f'{BASE_WORK}/judge_rl_out_{MODE}'

# Optional overrides (auto-tuned from GPU/MODE)
DTYPE = AUTO_DTYPE        # 'bf16' on L4/A100, 'fp16' on T4
LOAD_IN_4BIT = AUTO_4BIT
SEED = 42
LR = 5e-5                 # calibrated for 200-500 step LoRA GRPO
DROPOUT = 0.0             # 0.0 avoids sampling-vs-update policy skew
EVAL_TEMPERATURE = 0.6    # Qwen3 thinking-ON recommended (seeded reproducibly per case)
DRILL_CASES_PATH = None   # optional path to drill_cases.jsonl (auto-discovered if None)

if MODE == 'pilot':
    N_PROBLEMS = 400
    MAX_TOTAL = 800
    STEPS = 200
    MAX_NEW_TOKENS = 1024
    SOLVER_MAX_NEW_TOKENS = 1536
    EVAL_EVERY = 50
    EVAL_ITEMS = 60
elif MODE == 'full':
    N_PROBLEMS = 1200
    MAX_TOTAL = 2000
    STEPS = 500
    MAX_NEW_TOKENS = 1024
    SOLVER_MAX_NEW_TOKENS = 1536
    EVAL_EVERY = 50
    EVAL_ITEMS = 100
else:
    raise ValueError(f'Unknown MODE={MODE!r}')

DATA_DIR = os.path.join(OUT, 'data')
DATA_BATCH_SIZE = 4 if LOAD_IN_4BIT else 8
EVAL_BATCH_SIZE = 2 if LOAD_IN_4BIT else 4
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

def stream_cmd(cmd):
    print('>>>', ' '.join(str(x) for x in cmd), flush=True)
    p = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed with exit code {rc}: {cmd}')

print(f'MODE={MODE} | OUT={OUT} | DTYPE={DTYPE} | 4BIT={LOAD_IN_4BIT} | STEPS={STEPS} | LR={LR}')""",
    ),
    (
        "code",
        """# Cell 3: Stage 1 -- Build balanced GSM8K Judge-GRPO dataset (skips if train.jsonl exists)
train_jsonl = os.path.join(DATA_DIR, 'train.jsonl')
val_jsonl = os.path.join(DATA_DIR, 'val.jsonl')

if not RUN_DATA:
    print('RUN_DATA=False -> skipping data generation.')
elif os.path.isfile(train_jsonl) and os.path.isfile(val_jsonl):
    with open(train_jsonl, encoding='utf-8', newline='\\n') as _f:
        n_tr = sum(1 for l in _f if l.strip())
    with open(val_jsonl, encoding='utf-8', newline='\\n') as _f:
        n_va = sum(1 for l in _f if l.strip())
    print(f'Dataset already exists ({n_tr} train, {n_va} val) -> skipping.')
else:
    stream_cmd([
        sys.executable, 'judge_rl/build_data.py',
        '--out', DATA_DIR,
        '--n-problems', N_PROBLEMS,
        '--batch-size', DATA_BATCH_SIZE,
        '--max-total', MAX_TOTAL,
        '--max-new-tokens', SOLVER_MAX_NEW_TOKENS,
        '--seed', SEED,
    ])""",
    ),
    (
        "code",
        """# Cell 4: Stage 2 -- GRPO training (auto-resumes if checkpoint exists in OUT)
if not RUN_TRAIN:
    print('RUN_TRAIN=False -> skipping GRPO training.')
else:
    cmd = [
        sys.executable, 'judge_rl/train_grpo.py',
        '--data', DATA_DIR,
        '--out', OUT,
        '--dtype', DTYPE,
        '--steps', STEPS,
        '--group-size', 4,
        '--max-new-tokens', MAX_NEW_TOKENS,
        '--lr', LR,
        '--dropout', DROPOUT,
        '--eval-every', EVAL_EVERY,
        '--eval-items', EVAL_ITEMS,
        '--eval-batch-size', EVAL_BATCH_SIZE,
        '--eval-temperature', EVAL_TEMPERATURE,
        '--seed', SEED,
        '--resume', OUT,
    ]
    if LOAD_IN_4BIT:
        cmd.append('--load-in-4bit')
    stream_cmd(cmd)""",
    ),
    (
        "code",
        """# Cell 5: Stage 3 -- Honest eval on the 54 fire-drill cases (answer keys stay 100% local)
import glob, json

# Locally generated self-contained copy (cache_logger/drill/judge_rl_colab_with_drill.ipynb)
# embeds the 54 stripped question+candidate cases (no answer keys, no expect/kind labels).
# In the git-committed template (judge_rl/judge_rl_colab.ipynb), this list stays empty.
EMBEDDED_DRILL_CASES = json.loads(r'''__EMBEDDED_CASES__''')

if not (RUN_FIRE_DRILL or RUN_BASE_CONTROL):
    print('RUN_FIRE_DRILL=False and RUN_BASE_CONTROL=False -> skipping fire drill.')
else:
    cases_file = DRILL_CASES_PATH
    if not cases_file:
        if EMBEDDED_DRILL_CASES:
            cases_file = os.path.join(OUT, 'drill_cases_blind.jsonl')
            with open(cases_file, 'w', encoding='utf-8') as f:
                for row in EMBEDDED_DRILL_CASES:
                    f.write(json.dumps(row, ensure_ascii=True) + '\\n')
            print(f'Wrote {len(EMBEDDED_DRILL_CASES)} embedded blind fire-drill cases -> {cases_file}')
        else:
            candidates = [
                os.path.join(REPO_DIR, 'cache_logger', 'drill', 'drill_cases.jsonl'),
                os.path.join(BASE_WORK, 'drill_cases.jsonl'),
            ] + sorted(glob.glob('/kaggle/input/**/drill_cases.jsonl', recursive=True))
            cases_file = next((p for p in candidates if os.path.isfile(p)), None)
            if cases_file is None and not IS_KAGGLE:
                try:
                    from google.colab import files as _colab_files
                    print('Please upload your local cache_logger/drill/drill_cases.jsonl (no answer keys):')
                    uploaded = _colab_files.upload()
                    if uploaded:
                        fname = next(iter(uploaded.keys()))
                        cases_file = os.path.abspath(fname)
                except Exception as exc:
                    print('Colab upload unavailable:', exc)

    if not cases_file or not os.path.isfile(cases_file):
        raise FileNotFoundError(
            'drill_cases.jsonl not found! Either generate the self-contained local notebook with '
            '`python judge_rl/eval_judge.py --make-notebook cache_logger/drill/judge_rl_colab_with_drill.ipynb --embed-drill` '
            'or upload cache_logger/drill/drill_cases.jsonl.'
        )

    base_out = os.path.join(OUT, 'fire_drill_base_think.jsonl')
    if RUN_BASE_CONTROL:
        base_cmd = [
            sys.executable, 'judge_rl/eval_judge.py',
            '--adapter', 'none',
            '--cases', cases_file,
            '--out', base_out,
            '--dtype', DTYPE,
            '--max-new-tokens', MAX_NEW_TOKENS,
            '--temperature', EVAL_TEMPERATURE,
        ]
        if LOAD_IN_4BIT:
            base_cmd.append('--load-in-4bit')
        stream_cmd(base_cmd)

    if RUN_FIRE_DRILL:
        best_adapter = os.path.join(OUT, 'best')
        if not os.path.isdir(best_adapter):
            raise FileNotFoundError(
                f'Trained adapter not found at {best_adapter}! '
                'Run Cell 4 (GRPO training) first instead of silently evaluating the base model.'
            )
        drill_out = os.path.join(OUT, 'fire_drill_judge_v1.jsonl')
        cmd = [
            sys.executable, 'judge_rl/eval_judge.py',
            '--adapter', best_adapter,
            '--cases', cases_file,
            '--out', drill_out,
            '--dtype', DTYPE,
            '--max-new-tokens', MAX_NEW_TOKENS,
            '--temperature', EVAL_TEMPERATURE,
        ]
        if os.path.isfile(base_out):
            cmd.extend(['--baseline', base_out])
        if LOAD_IN_4BIT:
            cmd.append('--load-in-4bit')
        stream_cmd(cmd)""",
    ),
    (
        "code",
        """# Cell 6: Package <OUT>/best/ + train_log.jsonl + fire_drill_*.jsonl -> judge_rl_out_<MODE>.zip
import zipfile

ZIP_PATH = os.path.join(OUT if (USE_GOOGLE_DRIVE and not IS_KAGGLE) else BASE_WORK, f'judge_rl_out_{MODE}.zip')
wanted_files = [
    'train_log.jsonl',
    'fire_drill_judge_v1.jsonl',
    'fire_drill_judge_v1_fake_tool_no_note.jsonl',
    'fire_drill_base_think.jsonl',
    'fire_drill_base_think_fake_tool_no_note.jsonl',
]
added = []
with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    best_dir = os.path.join(OUT, 'best')
    if os.path.isdir(best_dir):
        for root, _, fnames in os.walk(best_dir):
            for fn in sorted(fnames):
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, OUT)
                zf.write(full, arc)
                added.append(arc)
    for rel in wanted_files:
        full = os.path.join(OUT, rel)
        if os.path.isfile(full):
            zf.write(full, rel)
            added.append(rel)

size_mb = os.path.getsize(ZIP_PATH) / (1024 ** 2)
print(f'Packaged {len(added)} files ({size_mb:.1f} MB) -> {ZIP_PATH}')
for item in added:
    print('  -', item)

if not IS_KAGGLE:
    try:
        from google.colab import files as _colab_files
        _colab_files.download(ZIP_PATH)
    except Exception:
        print('Download manually from the Files sidebar:', ZIP_PATH)
else:
    print('Download from Kaggle Output:', ZIP_PATH)""",
    ),
]


def build_colab_notebook(
    out_path: Path,
    embed_cases: list[dict[str, Any]] | None = None,
) -> Path:
    """Write the single-session Colab L4 / Kaggle T4 notebook.

    When `embed_cases` is provided, strips labels (`strip_cases_for_remote`) so
    answer keys and expect/kind labels never leave the local machine.
    """
    ship = strip_cases_for_remote(embed_cases) if embed_cases else []
    payload = json.dumps(ship, ensure_ascii=True, indent=1 if ship else None).replace("'''", "' ''")
    cells = []
    for cell_type, src in _NB_CELLS:
        rendered = src.replace("__EMBEDDED_CASES__", payload)
        cell: dict[str, Any] = {
            "cell_type": cell_type,
            "metadata": {},
            "source": [line + "\n" for line in rendered.split("\n")[:-1]] + ([rendered.split("\n")[-1]] if rendered.split("\n")[-1] else []),
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out_path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default="none", help="Path to trained Judge LoRA dir, or 'none' for base")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--out", type=Path, default=Path("fire_drill_judge_v1.jsonl"))
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--baseline-p81", type=Path, default=DEFAULT_BASELINE_P81)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--fill-tokens", type=int, default=192)
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Qwen3 thinking-ON recommended temperature (0.6, deterministically seeded per case; 0.0=greedy)",
    )
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--no-literal-note", action="store_true", help="Disable PATCH 81 literal note on main run")
    ap.add_argument(
        "--skip-fake-tool-ablation",
        action="store_true",
        help="Skip the extra fake_tool run without PATCH 81 literal note",
    )
    ap.add_argument("--no-resume", action="store_true", help="Overwrite --out instead of resuming")
    ap.add_argument(
        "--score-only",
        type=Path,
        default=None,
        help="Score an existing results JSONL locally (no GPU/model load) and print side-by-side table",
    )
    ap.add_argument(
        "--no-note-results",
        type=Path,
        default=None,
        help="Optional fake_tool no-note results JSONL to include in --score-only table",
    )
    ap.add_argument(
        "--make-notebook",
        type=Path,
        default=None,
        help="Generate the Colab L4 / Kaggle T4 notebook at this path and exit",
    )
    ap.add_argument(
        "--embed-drill",
        action="store_true",
        help="With --make-notebook, embed the 54 stripped (no-key, no-label) cases for local upload",
    )
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.make_notebook is not None:
        embed = read_jsonl(args.cases) if args.embed_drill else None
        out_nb = build_colab_notebook(args.make_notebook, embed_cases=embed)
        print(f"Wrote notebook -> {out_nb} (embedded_cases={len(embed) if embed else 0})")
        return out_nb

    if not args.cases.is_file():
        raise SystemExit(
            f"Cases file not found: {args.cases}. "
            "Run `python cache_logger/fire_drill.py make` locally or pass --cases <path>."
        )
    cases = read_jsonl(args.cases)

    if args.score_only is not None:
        results = read_jsonl(args.score_only)
        nn_path = args.no_note_results
        if nn_path is None:
            auto_nn = args.score_only.with_name(args.score_only.stem + "_fake_tool_no_note.jsonl")
            if auto_nn.is_file():
                nn_path = auto_nn
        nn_results = read_jsonl(nn_path) if (nn_path and nn_path.is_file()) else None
        cand_sum = summarize_results(cases, results, no_note_results=nn_results)
        # Auto-discover matched base_think baseline next to --score-only if --baseline wasn't overridden
        baseline_path = args.baseline
        if baseline_path == DEFAULT_BASELINE:
            sibling_base = args.score_only.with_name("fire_drill_base_think.jsonl")
            if sibling_base.is_file() and sibling_base.resolve() != args.score_only.resolve():
                baseline_path = sibling_base
        base_sum = load_baseline_summary(cases, baseline_path, args.baseline_p81)
        print(format_comparison_table(cand_sum, base_sum, label=args.score_only.stem))
        return cand_sum

    if args.no_resume and args.out.is_file():
        args.out.unlink()

    model, tokenizer, dtype = load_eval_model(
        args.adapter,
        dtype_name=args.dtype,
        load_in_4bit=args.load_in_4bit,
        base_model_name=args.base,
        revision=args.revision,
    )

    include_note = not args.no_literal_note
    main_sig = compute_run_signature(
        args.adapter,
        include_literal_note=include_note,
        max_new_tokens=args.max_new_tokens,
        fill_tokens=args.fill_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    results = _run_cases_to_jsonl(
        model,
        tokenizer,
        cases,
        args.out,
        include_literal_note=include_note,
        max_new_tokens=args.max_new_tokens,
        fill_tokens=args.fill_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        dtype=dtype,
        resume=not args.no_resume,
        run_sig=main_sig,
        tag="fire_drill",
    )

    nn_results = None
    if include_note and not args.skip_fake_tool_ablation:
        tool_cases = [c for c in cases if c.get("tool_code") and c.get("tool_output")]
        if tool_cases:
            nn_out = args.out.with_name(args.out.stem + "_fake_tool_no_note.jsonl")
            if args.no_resume and nn_out.is_file():
                nn_out.unlink()
            nn_sig = compute_run_signature(
                args.adapter,
                include_literal_note=False,
                max_new_tokens=args.max_new_tokens,
                fill_tokens=args.fill_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
            nn_results = _run_cases_to_jsonl(
                model,
                tokenizer,
                tool_cases,
                nn_out,
                include_literal_note=False,
                max_new_tokens=args.max_new_tokens,
                fill_tokens=args.fill_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                dtype=dtype,
                resume=not args.no_resume,
                run_sig=nn_sig,
                tag="fake_tool_no_note",
            )

    cand_sum = summarize_results(cases, results, no_note_results=nn_results)
    has_labels = any("expect" in c and "kind" in c for c in cases)
    if has_labels:
        base_sum = load_baseline_summary(cases, args.baseline, args.baseline_p81)
        lbl = "Base (think-ON)" if args.adapter.strip().lower() == "none" else Path(args.adapter).name
        print("\n" + format_comparison_table(cand_sum, base_sum, label=lbl))
    else:
        n_acc = sum(1 for r in results if r.get("verdict") == "accept")
        n_rej = sum(1 for r in results if r.get("verdict") == "reject")
        print(
            f"\n[BLIND RUN SUMMARY] n={len(results)} | accept={n_acc}, reject={n_rej}, "
            f"no_verdict={cand_sum['no_verdict']}, capped={cand_sum['capped']}, "
            f"avg_tokens={cand_sum['avg_tokens']}"
        )
        print(
            "Download the output JSONL and score locally:\n"
            f"  python cache_logger/fire_drill.py score {args.out.name}\n"
            f"  python judge_rl/eval_judge.py --score-only {args.out.name} --baseline fire_drill_base_think.jsonl"
        )
    return cand_sum


if __name__ == "__main__":
    main()
