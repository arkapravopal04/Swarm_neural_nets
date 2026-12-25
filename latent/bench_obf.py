"""bench_obf.py -- Track B benchmark runner: Exact Paper OBF vs matched drop selectors.

Runs:
  1. Strict `checks.run_checks()` gate (zero regression, never loosens thresholds).
  2. `value_test` exact-paper OBF (span_energy=1.0) vs matched drop selectors at budgets
     B < head_dim (32, 64, 96 on Qwen3-4B) PLUS selector-granularity comparison at 128.
  3. `chain_test` exact-paper OBF joins vs matched drop joins at 64, 96/side PLUS 128/side
     selector comparison (never compresses mid-chain).
  4. Saves `track_b_obf_summary.json` and `track_b_obf_report.txt` separating:
       - Paired OBF backfill gain over its OWN matched drop selector (H-OBF vs H, L-OBF vs L, G-OBF vs G)
       - Selector granularity gain (L/H vs global reader_128 / join_reader)

Usage:
  python latent/bench_obf.py --smoke
  python latent/bench_obf.py --model Qwen/Qwen3-4B --out /content/drive/MyDrive/latent_track_b
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain_test  # noqa: E402
import checks  # noqa: E402
import kv  # noqa: E402
import value_test  # noqa: E402


def _resolve_dtype(dtype_arg: str) -> torch.dtype:
    arg = dtype_arg.strip().lower()
    if arg == "auto":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    if arg == "bf16":
        return torch.bfloat16
    if arg == "fp16":
        return torch.float16
    if arg == "fp32":
        return torch.float32
    raise ValueError(f"Unknown --dtype {dtype_arg!r}")


def _paired_deltas(summary: dict, pairs: list[tuple[str, str]], metric_fn) -> dict[str, dict]:
    out = {}
    for obf_arm, drop_arm in pairs:
        if obf_arm in summary and drop_arm in summary:
            v_obf = metric_fn(summary[obf_arm])
            v_drop = metric_fn(summary[drop_arm])
            out[f"{obf_arm}_vs_{drop_arm}"] = {
                "obf": round(float(v_obf), 4),
                "drop": round(float(v_drop), 4),
                "delta": round(float(v_obf - v_drop), 4),
            }
    return out


def evaluate_track_b_gate(
    value_summary: dict,
    chain_summary: dict,
    checks_res: dict,
    *,
    obf_margin: float = 0.05,
) -> dict:
    """Evaluate exact OBF strictly against its own matched drop selector (and selector gain separately)."""
    checks_ok = bool(checks_res.get("passed", False))

    val_obf_pairs = []
    for b in (32, 64, 96):
        val_obf_pairs.extend([
            (f"g_obf_{b}", f"reader_{b}"),
            (f"l_obf_{b}", f"l_drop_{b}"),
            (f"h_obf_{b}", f"h_drop_{b}"),
        ])
    val_paired = _paired_deltas(value_summary, val_obf_pairs, lambda r: float(r["acc"]))

    ch_obf_pairs = []
    for b in (64, 96):
        ch_obf_pairs.extend([
            (f"join_g_obf_{b}", f"join_reader_{b}"),
            (f"join_l_obf_{b}", f"join_l_drop_{b}"),
            (f"join_h_obf_{b}", f"join_h_drop_{b}"),
        ])
    ch_paired = _paired_deltas(
        chain_summary, ch_obf_pairs, lambda r: 0.5 * (float(r["v"]) + float(r["w"]))
    )

    val_sel_128 = _paired_deltas(
        value_summary,
        [("l_drop_128", "reader_128"), ("h_drop_128", "reader_128")],
        lambda r: float(r["acc"]),
    )
    ch_sel_128 = _paired_deltas(
        chain_summary,
        [("join_l_drop_128", "join_reader"), ("join_h_drop_128", "join_reader")],
        lambda r: 0.5 * (float(r["v"]) + float(r["w"])),
    )

    best_val_obf_delta = max((d["delta"] for d in val_paired.values()), default=None)
    best_ch_obf_delta = max((d["delta"] for d in ch_paired.values()), default=None)
    best_val_sel_delta = max((d["delta"] for d in val_sel_128.values()), default=None)
    best_ch_sel_delta = max((d["delta"] for d in ch_sel_128.values()), default=None)

    obf_helps_value = (best_val_obf_delta is not None) and (best_val_obf_delta >= float(obf_margin))
    obf_helps_chain = (best_ch_obf_delta is not None) and (best_ch_obf_delta >= float(obf_margin))
    selector_helps = (
        ((best_val_sel_delta is not None) and (best_val_sel_delta >= float(obf_margin)))
        or ((best_ch_sel_delta is not None) and (best_ch_sel_delta >= float(obf_margin)))
    )

    passed = checks_ok and obf_helps_value and obf_helps_chain
    if passed:
        decision = "PROMOTE_OBF"
    elif checks_ok and selector_helps:
        decision = "PROMOTE_SELECTOR_ONLY"
    else:
        decision = "KEEP_DROP_OR_TUNE"

    return {
        "decision": decision,
        "passed": passed,
        "checks_passed": checks_ok,
        "obf_margin": obf_margin,
        "obf_helps_value": obf_helps_value,
        "obf_helps_chain": obf_helps_chain,
        "selector_helps_128": selector_helps,
        "best_value_obf_vs_drop_delta": best_val_obf_delta,
        "best_chain_obf_vs_drop_delta": best_ch_obf_delta,
        "best_value_selector_128_delta": best_val_sel_delta,
        "best_chain_selector_128_delta": best_ch_sel_delta,
        "value_obf_vs_drop": val_paired,
        "chain_obf_vs_drop": ch_paired,
        "value_selector_128": val_sel_128,
        "chain_selector_128": ch_sel_128,
    }


def format_report(summary: dict) -> str:
    lines = [
        "=" * 88,
        f"TRACK B REPORT (EXACT OBF vs MATCHED DROP) -- {summary['model']} (dtype={summary['dtype']})",
        "=" * 88,
        f"checks.py GATE: {'PASS' if summary['checks']['passed'] else 'FAIL'}",
        "",
        "--- value_test (ref baseline: reader_128 = 0.67; exact OBF runs at B < head_dim) ---",
        f"{'arm':<16}{'all':>7}{'early':>7}{'middle':>8}{'late':>7}{'kept':>8}{'comp_ms':>9}{'n':>5}",
    ]
    for arm, r in summary["value_summary"].items():
        kept_s = f"{r['kept']:.0f}" if r.get("kept") is not None else "-"
        cms_s = f"{r['compress_ms']:.1f}" if r.get("compress_ms") is not None else "-"
        lines.append(
            f"{arm:<16}{r['acc']:>7.2f}{r['early']:>7.2f}{r['middle']:>8.2f}{r['late']:>7.2f}"
            f"{kept_s:>8}{cms_s:>9}{r['n']:>5}"
        )

    lines.extend([
        "",
        "--- chain_test join (ref baseline: join_reader = 0.64 / 0.67; exact OBF at B < head_dim) ---",
        f"{'arm':<17}{'V (from A)':>11}{'W (from B)':>11}{'V early':>9}{'V mid':>7}{'V late':>8}{'kept':>7}{'comp_ms':>9}{'n':>5}",
    ])
    for arm, r in summary["chain_summary"].items():
        kept_s = f"{r['kept']:.0f}" if r.get("kept") is not None else "-"
        cms_s = f"{r['compress_ms']:.1f}" if r.get("compress_ms") is not None else "-"
        lines.append(
            f"{arm:<17}{r['v']:>11.2f}{r['w']:>11.2f}{r['early']:>9.2f}{r['middle']:>7.2f}"
            f"{r['late']:>8.2f}{kept_s:>7}{cms_s:>9}{r['n']:>5}"
        )

    gate = summary["gate"]
    lines.extend([
        "",
        "--- Paired Comparisons (OBF vs its OWN matched drop selector) ---",
    ])
    for label, d in gate["value_obf_vs_drop"].items():
        lines.append(f"  value {label:<24}: obf={d['obf']:.3f} drop={d['drop']:.3f} delta={d['delta']:+.3f}")
    for label, d in gate["chain_obf_vs_drop"].items():
        lines.append(f"  chain {label:<32}: obf={d['obf']:.3f} drop={d['drop']:.3f} delta={d['delta']:+.3f}")
    for label, d in gate["value_selector_128"].items():
        lines.append(f"  sel128 {label:<23}: gran={d['obf']:.3f} glob={d['drop']:.3f} delta={d['delta']:+.3f}")
    for label, d in gate["chain_selector_128"].items():
        lines.append(f"  sel128 {label:<31}: gran={d['obf']:.3f} glob={d['drop']:.3f} delta={d['delta']:+.3f}")

    lines.extend([
        "-" * 88,
        f"TRACK B GATE: {gate['decision']} "
        f"(checks={gate['checks_passed']}, obf_value={gate['obf_helps_value']}, "
        f"obf_chain={gate['obf_helps_chain']}, selector_128={gate['selector_helps_128']}, "
        f"margin>={gate['obf_margin']:.2f})",
        "=" * 88,
    ])
    return "\n".join(lines)


class _TinyTok:
    def convert_tokens_to_ids(self, tok_str):
        return {"<|im_end|>": 1, "<|endoftext|>": 2}.get(tok_str, 3)

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [10 + (ord(ch) % 240) for ch in text[:220]] or [10]
        class _Out:
            def __init__(self, t):
                self.input_ids = t
        return _Out(torch.tensor([ids], dtype=torch.long))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(32 + (int(i) % 95)) for i in ids)


def run_bench(
    *,
    model_name: str = "Qwen/Qwen3-4B",
    out_dir: str,
    dtype: str = "auto",
    max_pairs: int | None = None,
    max_chain_items: int | None = None,
    run_value: bool = True,
    run_chain: bool = True,
    obf_margin: float = 0.05,
    seed: int = 0,
    smoke: bool = False,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    if smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=4096,
            initializer_range=0.1,
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa").to("cpu", torch.float32).eval()
        tok = _TinyTok()
        a_ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        b_ids = torch.randint(10, 200, (1, 10), dtype=torch.long)
        pairs = value_test.make_pairs(seed)[:2]
        items = chain_test.make_items(seed)[:2]
        # Use n=4 < head_dim=8 so exact OBF (span_energy=1.0) genuinely fires on the smoke model!
        val_arms = [
            dict(name="mem_full", kind="mem", sel=None),
            dict(name="reader_64", kind="mem", sel="reader", n=4, restamp=True, pool=0),
            dict(name="g_obf_64", kind="mem", sel="obf", n=4, restamp=True, pool=0, granularity="global", pca_rank=2, span_energy=1.0),
            dict(name="l_drop_64", kind="mem", sel="obf", n=4, restamp=True, pool=0, granularity="layer", pca_rank=0, span_energy=1.0),
            dict(name="l_obf_64", kind="mem", sel="obf", n=4, restamp=True, pool=0, granularity="layer", pca_rank=2, span_energy=1.0),
            dict(name="h_drop_64", kind="mem", sel="obf", n=4, restamp=True, pool=0, granularity="head", pca_rank=0, span_energy=1.0),
            dict(name="h_obf_64", kind="mem", sel="obf", n=4, restamp=True, pool=0, granularity="head", pca_rank=2, span_energy=1.0),
        ]
        ch_specs = {
            "join_reader_64": (4, "global", None),
            "join_l_drop_64": (4, "layer", 0),
            "join_l_obf_64": (4, "layer", 2),
            "join_h_drop_64": (4, "head", 0),
            "join_h_obf_64": (4, "head", 2),
        }
        ch_arms = ["join_indep", "join_reader_64", "join_l_drop_64", "join_l_obf_64", "join_h_drop_64", "join_h_obf_64"]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        w_dtype = _resolve_dtype(dtype)
        tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"dtype": w_dtype, "attn_implementation": "sdpa"}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto" if torch.cuda.device_count() > 1 else {"": 0}
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = w_dtype
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
        dev = kv._device(model)
        a_txt = (
            "<|im_start|>user\nA tank holds 840 litres and drains at 35 litres per minute. "
            "A second pump adds 12 litres per minute. How long until the tank is empty?<|im_end|>\n"
            "<|im_start|>assistant\nNet outflow is 35 - 12 = 23 litres per minute, so 840 / 23 "
            "is about 36.52 minutes.<|im_end|>\n"
        )
        b_txt = "<|im_start|>user\nHow many minutes until empty?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        a_ids = torch.tensor([tok.encode(a_txt, add_special_tokens=False)], dtype=torch.long, device=dev)
        b_ids = torch.tensor([tok.encode(b_txt, add_special_tokens=False)], dtype=torch.long, device=dev)
        pairs = value_test.make_pairs(seed)
        if max_pairs is not None:
            pairs = pairs[:max_pairs]
        items = chain_test.make_items(seed)
        if max_chain_items is not None:
            items = items[:max_chain_items]
        val_arms = value_test.obf_arms()
        ch_arms = chain_test.OBF_ARMS
        ch_specs = None

    with torch.no_grad():
        check_res = checks.run_checks(model, a_ids, b_ids, verbose=True)
    if not check_res["passed"]:
        raise RuntimeError(f"checks.py GATE FAILED -- aborting Track B benchmark: {check_res}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    value_summary = {}
    if run_value:
        value_summary = value_test.run_value_test(
            model, tok, os.path.join(out_dir, "value_test"), arms=val_arms, pairs=pairs
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    chain_summary = {}
    if run_chain:
        chain_summary = chain_test.run_chain_test(
            model, tok, os.path.join(out_dir, "chain_test"), items=items, arms=ch_arms, join_specs=ch_specs
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gate = evaluate_track_b_gate(value_summary, chain_summary, check_res, obf_margin=obf_margin)
    actual_dtype = str(next(model.parameters()).dtype)
    summary = {
        "model": "smoke_tiny_qwen3" if smoke else model_name,
        "dtype": actual_dtype,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": check_res,
        "value_summary": value_summary,
        "chain_summary": chain_summary,
        "gate": gate,
    }
    report = format_report(summary)
    print("\n" + report, flush=True)

    with open(os.path.join(out_dir, "track_b_obf_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "track_b_obf_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Track B exact OBF KV compression benchmark runner")
    p.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke of Track B runner")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--out", default="track_b_obf_out")
    p.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    p.add_argument("--max-pairs", type=int, default=0, help="0 = all 36 value_test pairs")
    p.add_argument("--max-chain-items", type=int, default=0, help="0 = all 36 chain_test items")
    p.add_argument("--skip-value", action="store_true")
    p.add_argument("--skip-chain", action="store_true")
    p.add_argument("--obf-margin", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.smoke:
        with tempfile.TemporaryDirectory() as tmpdir:
            s = run_bench(out_dir=tmpdir, smoke=True)
            assert s["checks"]["passed"] is True
            assert os.path.isfile(os.path.join(tmpdir, "track_b_obf_summary.json"))
            assert os.path.isfile(os.path.join(tmpdir, "track_b_obf_report.txt"))
            # Verify exact OBF actually fired on non-drop OBF rows
            with open(os.path.join(tmpdir, "value_test", "value_rows.jsonl"), encoding="utf-8") as _vf:
                v_rows = [json.loads(l) for l in _vf]
            assert any(r["arm"] == "l_obf_64" and r["applied_heads"] > 0 for r in v_rows)
            assert all(r["applied_heads"] == 0 for r in v_rows if r["arm"] == "l_drop_64")
        print("PASS bench_obf smoke", flush=True)
        return

    run_bench(
        model_name=args.model,
        out_dir=args.out,
        dtype=args.dtype,
        max_pairs=None if args.max_pairs <= 0 else args.max_pairs,
        max_chain_items=None if args.max_chain_items <= 0 else args.max_chain_items,
        run_value=not args.skip_value,
        run_chain=not args.skip_chain,
        obf_margin=args.obf_margin,
        seed=args.seed,
        smoke=False,
    )


if __name__ == "__main__":
    main()
