"""run_track_c.py -- Track C controlled 7-arm Coconut experiment matrix (Qwen3-0.6B).

Runs the 7 apples-to-apples arms from LATENT_NEXT_PLAN Section 5 on strictly disjoint
(train, dev, test) GSM8K splits:
  - `dev`  (carved from GSM8K train): used strictly for checkpoint selection (`best/`)
    and selecting the winning feedback mode among (raw, rms_match, res_proj).
  - `test` (carved from GSM8K test): NEVER touched during training or selection; used
    ONLY for the unbiased final report, ablations (zero, shuffle, cross_item), and Go/No-Go gate.

Mixed-precision safety:
  - Full FT ALWAYS loads fp32 master weights + autocast (bf16 on L4/A100, fp16+GradScaler on T4),
    avoiding bf16 AdamW rounding stagnation at lr=3e-5 and fp16 weight underflow.
  - LoRA loads bf16/fp16 base + fp32 adapters + fp32 norm weights (with mixed-dtype output cast
    hook and fp16 GradScaler on T4), avoiding fp16 norm NaN collapse.

Config-stamped resume:
  - Every arm writes its exact `config_fingerprint` into `arm_result.json`; mismatched configs
    fail loudly rather than silently mixing stale results across runs.

Usage:
  python latent/run_track_c.py --smoke
  python latent/run_track_c.py --pilot --out /content/drive/MyDrive/latent_next_out_pilot/track_c
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import latent_data  # noqa: E402
import train_latent  # noqa: E402

ALL_ARMS = (
    "text_cot",
    "no_cot_direct",
    "latent_soft_proj",
    "latent_raw",
    "latent_rms",
    "latent_res_proj",
    "latent_lora_r64",
)

CORE_LATENT_ARMS = ("latent_raw", "latent_rms", "latent_res_proj")

ARM_FEEDBACK_MODE = {
    "latent_soft_proj": "soft_proj",
    "latent_raw": "raw",
    "latent_rms": "rms_match",
    "latent_res_proj": "res_proj",
}


def _resolve_dtype_and_amp(dtype_arg: str, train_mode: str) -> tuple[torch.dtype, torch.dtype | None]:
    """Choose numerically safe master-weight dtype and AMP autocast dtype.

    CRITICAL:
      - Full FT MUST keep fp32 master weights on BOTH bf16 (L4/A100) and fp16 (T4) GPUs:
        direct bf16 AdamW at lr=3e-5 stalls on norm weights (ULP=7.8e-3 at 1.0) and ~70%
        of typical linear weights; fp16 weights underflow in AdamW.
      - LoRA keeps frozen base in bf16/fp16 while adapters & trainable norms stay fp32,
        running under bf16 or fp16 (+ GradScaler) autocast.
    """
    arg = dtype_arg.strip().lower()
    if arg == "auto":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            arg = "bf16" if major >= 8 else "fp16"
        else:
            arg = "fp32"

    if arg == "bf16":
        if not torch.cuda.is_available():
            return torch.float32, None
        if train_mode == "full":
            return torch.float32, torch.bfloat16
        return torch.bfloat16, torch.bfloat16
    if arg == "fp16":
        if not torch.cuda.is_available():
            return torch.float32, None
        if train_mode == "full":
            return torch.float32, torch.float16
        return torch.float16, torch.float16
    if arg == "fp32":
        return torch.float32, None
    raise ValueError(f"Unknown --dtype {dtype_arg!r}; expected auto, bf16, fp16, or fp32")


def _load_fresh_model(model_name: str, weight_dtype: torch.dtype, *, smoke: bool, seed: int):
    if smoke:
        return train_latent._make_smoke_model(seed=seed)
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": weight_dtype, "attn_implementation": "sdpa"}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = weight_dtype
        return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def _pick_dev_best_core_arm(results_by_arm: dict[str, dict]) -> tuple[str | None, str]:
    """Select the single winning core latent arm strictly by DEV accuracy (never test!)."""
    best_arm = None
    best_mode = "rms_match"
    best_dev_acc = -1.0
    for arm_name in CORE_LATENT_ARMS:
        res = results_by_arm.get(arm_name)
        if not res:
            continue
        dev_ev = res.get("eval_dev") or {}
        acc = dev_ev.get("accuracy")
        if acc is None:
            # Backward compat if dev eval omitted
            acc = (res.get("train_summary") or {}).get("best_val_exact_match")
        if acc is not None and float(acc) > best_dev_acc:
            best_dev_acc = float(acc)
            best_arm = arm_name
            best_mode = ARM_FEEDBACK_MODE[arm_name]
    return best_arm, best_mode


def evaluate_go_nogo(
    results_by_arm: dict[str, dict],
    *,
    gate_margin: float = 0.08,
    ablation_drop_min: float = 0.05,
) -> dict:
    """Apply unbiased Track C Go/No-Go gate (selected on DEV, evaluated on held-out TEST).

    Requires:
      1. The single DEV-selected winning core latent arm (raw / rms / res_proj) beats
         `no_cot_direct` on held-out TEST by `>= gate_margin` (eliminating test best-of-3 bias).
      2. Its in-distribution `cross_item` donor-latent ablation on TEST drops accuracy by
         `>= ablation_drop_min` (proving problem-specific latent computation, not OOD shock).
    """
    nocot = results_by_arm.get("no_cot_direct")
    nocot_test = (nocot.get("eval_test") or nocot.get("eval_normal")) if nocot else None
    nocot_acc = float(nocot_test["accuracy"]) if nocot_test else None

    selected_arm, selected_mode = _pick_dev_best_core_arm(results_by_arm)
    if selected_arm is None or nocot_acc is None:
        return {
            "decision": "INCOMPLETE",
            "passed": False,
            "reason": "Missing no_cot_direct or core latent arms (raw/rms/res_proj).",
            "no_cot_direct_test_acc": nocot_acc,
            "dev_selected_arm": selected_arm,
        }

    sel_res = results_by_arm[selected_arm]
    sel_test = sel_res.get("eval_test") or sel_res.get("eval_normal")
    sel_dev = sel_res.get("eval_dev")
    sel_test_acc = float(sel_test["accuracy"])
    sel_dev_acc = float(sel_dev["accuracy"]) if sel_dev else None

    drop_cross = sel_res.get("ablation_drop_cross_item")
    drop_zero = sel_res.get("ablation_drop_zero")
    drop_shuf = sel_res.get("ablation_drop_shuffle")

    gain_vs_nocot = sel_test_acc - nocot_acc
    beats_nocot = gain_vs_nocot >= float(gate_margin)
    uses_latents = (drop_cross is not None) and (float(drop_cross) >= float(ablation_drop_min))
    passed = beats_nocot and uses_latents

    lora_res = results_by_arm.get("latent_lora_r64")
    lora_test = (lora_res.get("eval_test") or lora_res.get("eval_normal")) if lora_res else None
    lora_acc = float(lora_test["accuracy"]) if lora_test else None
    lora_gap = (sel_test_acc - lora_acc) if lora_acc is not None else None

    reasons = []
    if not beats_nocot:
        reasons.append(
            f"dev-selected {selected_arm} test EM ({sel_test_acc:.1%}) gain over no_cot_direct "
            f"({nocot_acc:.1%}) is {gain_vs_nocot:+.1%} < required +{gate_margin:.1%}"
        )
    if not uses_latents:
        reasons.append(
            f"cross_item donor-latent ablation drop is {drop_cross} < required {ablation_drop_min:.1%} "
            f"(zero={drop_zero}, shuffle={drop_shuf}) -- model may not rely on problem-specific latents"
        )

    return {
        "decision": "GO_TO_4B" if passed else "NO_GO_DIAGNOSE",
        "passed": passed,
        "gate_margin": gate_margin,
        "ablation_drop_min": ablation_drop_min,
        "no_cot_direct_test_acc": round(nocot_acc, 6),
        "dev_selected_arm": selected_arm,
        "dev_selected_mode": selected_mode,
        "dev_selected_dev_acc": round(sel_dev_acc, 6) if sel_dev_acc is not None else None,
        "dev_selected_test_acc": round(sel_test_acc, 6),
        "gain_vs_no_cot_test": round(gain_vs_nocot, 6),
        "drop_cross_item": round(float(drop_cross), 6) if drop_cross is not None else None,
        "drop_zero": round(float(drop_zero), 6) if drop_zero is not None else None,
        "drop_shuffle": round(float(drop_shuf), 6) if drop_shuf is not None else None,
        "lora_r64_test_acc": round(lora_acc, 6) if lora_acc is not None else None,
        "full_minus_lora_test_gap": round(lora_gap, 6) if lora_gap is not None else None,
        "reason": "Passed all Track C held-out test & cross-item ablation gates." if passed else "; ".join(reasons),
    }


def format_report(summary: dict) -> str:
    lines = [
        "=" * 102,
        f"TRACK C REPORT -- {summary['model']} (dtype={summary['dtype']}, loss={summary['loss_mode']}, "
        f"train={summary['n_train']}, dev={summary['n_dev']}, test={summary['n_test']})",
        "=" * 102,
        f"{'arm':<18}{'mode':<11}{'devEM':>7}{'testEM':>8}{'cross':>7}{'zero':>7}{'shuf':>7}{'d_x':>7}{'slots':>7}{'sec':>6}{'nf':>4}",
        "-" * 102,
    ]
    for arm in ALL_ARMS:
        r = summary["arms"].get(arm)
        if not r:
            continue
        ed = r.get("eval_dev")
        et = r.get("eval_test") or r.get("eval_normal")
        ex = r.get("eval_cross_item")
        ez = r.get("eval_zero")
        es = r.get("eval_shuffle")
        dx = r.get("ablation_drop_cross_item")
        d_str = f"{ed['accuracy']:.1%}" if ed else "   -"
        x_str = f"{ex['accuracy']:.1%}" if ex else "   -"
        z_str = f"{ez['accuracy']:.1%}" if ez else "   -"
        s_str = f"{es['accuracy']:.1%}" if es else "   -"
        dx_str = f"{dx:+.1%}" if dx is not None else "   -"
        lines.append(
            f"{arm:<18}{r['feedback_mode']:<11}{d_str:>7}{et['accuracy']:>8.1%}"
            f"{x_str:>7}{z_str:>7}{s_str:>7}{dx_str:>7}"
            f"{et['mean_slots']:>7.1f}{et['mean_seconds']:>6.2f}{et['nonfinite_items']:>4d}"
        )
    lines.append("-" * 102)
    gate = summary["gate"]
    lines.append(f"GATE VERDICT: {gate['decision']} ({gate['reason']})")
    if gate.get("lora_r64_test_acc") is not None:
        lines.append(
            f"LoRA r=64 check (test): {gate['lora_r64_test_acc']:.1%} vs dev-selected Full FT "
            f"{gate['dev_selected_arm']} ({gate['dev_selected_test_acc']:.1%}, gap {gate['full_minus_lora_test_gap']:+.1%})"
        )
    lines.append("=" * 102)
    return "\n".join(lines)


def _arm_fingerprint(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def run_matrix(
    *,
    model_name: str = "Qwen/Qwen3-0.6B",
    out_dir: str,
    arms: tuple[str, ...] = ALL_ARMS,
    n_train: int | None = 4000,
    n_dev: int = 200,
    n_test: int = 200,
    min_steps: int = 2,
    max_steps: int = 6,
    stages: tuple[int, ...] = (0, 1, 2, 3, 4),
    epochs_per_stage: tuple[float, ...] | None = None,
    cot_epochs: float = 2.0,
    nocot_epochs: float = 2.0,
    c_latent: int = 4,
    lr_full: float = 3e-5,
    lr_lora: float = 1e-4,
    grad_accum: int = 8,
    max_tokens: int = 512,
    replay_prob: float = 0.20,
    loss_mode: str = "mask_format",
    answer_weight: float = 4.0,
    tau: float = 1.0,
    dtype: str = "auto",
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_feedback_mode: str = "auto",
    eval_cot_max_new: int = 512,
    eval_latent_max_new: int = 256,
    gate_margin: float = 0.08,
    ablation_drop_min: float = 0.05,
    keep_stage_checkpoints: bool = False,
    prune_full_weights_after_eval: bool = False,
    overwrite_stale: bool = False,
    use_8bit_adam: str | bool = "auto",
    seed: int = 42,
    smoke: bool = False,
) -> dict:
    """Execute the controlled Track C experiment matrix with strict 3-way splits and stamped resume."""
    os.makedirs(out_dir, exist_ok=True)

    if epochs_per_stage is None:
        epochs_per_stage = tuple(1.0 for _ in stages[:-1]) + (2.0,)

    if smoke:
        tok = train_latent._SmokeTokenizer()
        all_synth = latent_data.make_synthetic_examples(8)
        train_examples = all_synth[:4]
        dev_examples = all_synth[4:6]
        test_examples = all_synth[6:8]
        stages = (0, 1)
        epochs_per_stage = (1.0, 1.0)
        cot_epochs = 1.0
        nocot_epochs = 1.0
        c_latent = 2
        grad_accum = 2
        eval_cot_max_new = 8
        eval_latent_max_new = 8
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name)
        train_examples, dev_examples, test_examples = latent_data.load_gsm8k_3way_splits(
            n_train=n_train,
            n_dev=n_dev,
            n_test=n_test,
            min_steps=min_steps,
            max_steps=max_steps,
            seed=seed,
        )

    # Disjointness invariant check (never allow dev/test leakage!)
    tr_ids = {ex["id"] for ex in train_examples}
    dv_ids = {ex["id"] for ex in dev_examples}
    te_ids = {ex["id"] for ex in test_examples}
    assert tr_ids.isdisjoint(dv_ids) and tr_ids.isdisjoint(te_ids) and dv_ids.isdisjoint(te_ids)

    print(
        f"[track_c] model={model_name} train={len(train_examples)} dev={len(dev_examples)} "
        f"test={len(test_examples)} stages={stages} c_latent={c_latent} loss_mode={loss_mode} out={out_dir}",
        flush=True,
    )

    split_meta = {
        "model": "smoke_tiny_qwen3" if smoke else model_name,
        "seed": seed,
        "n_train": len(train_examples),
        "n_dev": len(dev_examples),
        "n_test": len(test_examples),
        "dev_ids": [ex["id"] for ex in dev_examples],
        "test_ids": [ex["id"] for ex in test_examples],
    }
    with open(os.path.join(out_dir, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    results_by_arm: dict[str, dict] = {}
    t_matrix_start = time.perf_counter()

    for arm in arms:
        if arm not in ALL_ARMS:
            raise ValueError(f"Unknown arm={arm!r}; expected subset of {ALL_ARMS}")

        is_lora = arm == "latent_lora_r64"
        train_mode = "lora" if is_lora else "full"
        weight_dtype, amp_dtype = _resolve_dtype_and_amp(dtype, train_mode)

        if arm == "text_cot":
            feedback_mode = "text_cot"
            arm_stages = (0,)
            arm_epochs = (cot_epochs,)
            direct_no_cot = False
            eval_mode_type = "text_cot"
            eval_n_latent = 0
            eval_max_new = eval_cot_max_new
            latent_mode_arg = "rms_match"
            arm_loss_mode = "standard"
            arm_prefill_ans = False
            arm_lr = lr_full
        elif arm == "no_cot_direct":
            feedback_mode = "no_cot"
            arm_stages = (0,)
            arm_epochs = (nocot_epochs,)
            direct_no_cot = True
            eval_mode_type = "no_cot_direct"
            eval_n_latent = 0
            eval_max_new = eval_latent_max_new
            latent_mode_arg = "rms_match"
            arm_loss_mode = loss_mode
            arm_prefill_ans = loss_mode in ("mask_format", "upweight_ans")
            arm_lr = lr_full
        elif is_lora:
            if lora_feedback_mode == "auto":
                _, feedback_mode = _pick_dev_best_core_arm(results_by_arm)
            else:
                feedback_mode = lora_feedback_mode
            arm_stages = stages
            arm_epochs = epochs_per_stage
            direct_no_cot = False
            eval_mode_type = "latent"
            eval_n_latent = max(arm_stages) * c_latent
            eval_max_new = eval_latent_max_new
            latent_mode_arg = feedback_mode
            arm_loss_mode = loss_mode
            arm_prefill_ans = loss_mode in ("mask_format", "upweight_ans")
            arm_lr = lr_lora
        else:
            feedback_mode = ARM_FEEDBACK_MODE[arm]
            arm_stages = stages
            arm_epochs = epochs_per_stage
            direct_no_cot = False
            eval_mode_type = "latent"
            eval_n_latent = max(arm_stages) * c_latent
            eval_max_new = eval_latent_max_new
            latent_mode_arg = feedback_mode
            arm_loss_mode = loss_mode
            arm_prefill_ans = loss_mode in ("mask_format", "upweight_ans")
            arm_lr = lr_full

        arm_fp = _arm_fingerprint({
            "model": "smoke_tiny_qwen3" if smoke else model_name,
            "arm": arm,
            "train_mode": train_mode,
            "feedback_mode": feedback_mode,
            "weight_dtype": str(weight_dtype),
            "amp_dtype": str(amp_dtype),
            "stages": list(arm_stages),
            "epochs": list(arm_epochs),
            "c_latent": 0 if direct_no_cot else c_latent,
            "lr": arm_lr,
            "grad_accum": grad_accum,
            "max_tokens": max_tokens,
            "replay_prob": replay_prob,
            "loss_mode": arm_loss_mode,
            "answer_weight": answer_weight,
            "tau": tau,
            "lora_r": lora_r if is_lora else 0,
            "lora_alpha": lora_alpha if is_lora else 0,
            "n_train": len(train_examples),
            "n_dev": len(dev_examples),
            "n_test": len(test_examples),
            "final_stage_fixed_latent": True,
            "seed": seed,
        })

        arm_dir = os.path.join(out_dir, arm)
        result_path = os.path.join(arm_dir, "arm_result.json")
        if os.path.isfile(result_path):
            with open(result_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("config_fingerprint") == arm_fp:
                results_by_arm[arm] = cached
                et = cached.get("eval_test") or cached.get("eval_normal")
                print(
                    f"[track_c] RESUME skip {arm}: testEM={et['accuracy']:.1%} (fingerprint={arm_fp})",
                    flush=True,
                )
                continue
            if not overwrite_stale:
                raise RuntimeError(
                    f"Stale arm_result.json in {arm_dir} (old={cached.get('config_fingerprint')}, "
                    f"new={arm_fp}). Use a fresh --out dir or pass --overwrite-stale."
                )
            print(f"[track_c] OVERWRITING stale {arm} (old={cached.get('config_fingerprint')} != {arm_fp})", flush=True)

        os.makedirs(arm_dir, exist_ok=True)
        print(
            f"\n{'=' * 76}\n[track_c] START arm={arm} (train_mode={train_mode}, "
            f"feedback={feedback_mode}, master_dtype={weight_dtype}, amp={amp_dtype}, lr={arm_lr:g})\n{'=' * 76}",
            flush=True,
        )
        arm_t0 = time.perf_counter()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        base_model = _load_fresh_model(model_name, weight_dtype, smoke=smoke, seed=seed)
        if is_lora:
            model = train_latent.attach_latent_lora(
                base_model,
                r=lora_r if not smoke else 4,
                alpha=lora_alpha if not smoke else 8,
                dropout=0.05,
                train_norms=True,
            )
        else:
            model = base_model

        # Checkpoint selection uses DEV split strictly (never test!)
        train_summary = train_latent.train_curriculum(
            model,
            tok,
            train_examples,
            dev_examples,
            arm_dir,
            stages=arm_stages,
            c_latent=c_latent,
            lr=arm_lr,
            grad_accum=grad_accum,
            tau=tau,
            max_tokens=max_tokens,
            epochs_per_stage=arm_epochs,
            log_every=25 if not smoke else 1,
            replay_prob=replay_prob,
            latent_mode=latent_mode_arg,
            loss_mode=arm_loss_mode,
            answer_weight=answer_weight,
            reset_optimizer_each_stage=True,
            direct_no_cot=direct_no_cot,
            final_stage_fixed_latent=True,
            eval_each_stage=True,
            eval_max_new=eval_max_new,
            eval_val_limit=None,
            check_step0_grad=True,
            amp_dtype=amp_dtype,
            use_8bit_adam=use_8bit_adam,
            save_intermediate_stages=keep_stage_checkpoints,
            resume_stages=True,
            seed=seed,
        )

        del model
        if is_lora:
            del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        best_dir = os.path.join(arm_dir, "best")
        eval_dtype = amp_dtype if (amp_dtype is not None and torch.cuda.is_available()) else weight_dtype
        if is_lora:
            eval_base = _load_fresh_model(model_name, eval_dtype, smoke=smoke, seed=seed)
            eval_model, eval_rp, eval_meta = train_latent.load_latent_checkpoint(
                best_dir, base_model=eval_base, is_trainable=False
            )
        else:
            eval_model, eval_rp, eval_meta = train_latent.load_latent_checkpoint(
                best_dir,
                dtype=eval_dtype,
                device_map=({"": 0} if (torch.cuda.is_available() and not smoke) else None),
                is_trainable=False,
            )

        # 1. Full DEV eval on best/ (used for dev-based arm selection)
        eval_dev = train_latent.eval_gsm8k_latent(
            eval_model,
            tok,
            dev_examples,
            n_latent=eval_n_latent,
            tau=tau,
            max_new=eval_max_new,
            latent_mode=latent_mode_arg,
            res_proj=eval_rp,
            mode_type=eval_mode_type,
            ablate="none",
            ablate_seed=seed,
            prefill_answer_prefix=arm_prefill_ans,
            amp_dtype=amp_dtype,
        )

        # 2. Untouched held-out TEST eval on best/ (capturing real latents for cross_item control)
        is_latent_arm = (eval_mode_type == "latent" and eval_n_latent > 0)
        eval_test = train_latent.eval_gsm8k_latent(
            eval_model,
            tok,
            test_examples,
            n_latent=eval_n_latent,
            tau=tau,
            max_new=eval_max_new,
            latent_mode=latent_mode_arg,
            res_proj=eval_rp,
            mode_type=eval_mode_type,
            ablate="none",
            ablate_seed=seed,
            capture_latents=is_latent_arm,
            prefill_answer_prefix=arm_prefill_ans,
            amp_dtype=amp_dtype,
        )

        eval_cross = eval_zero = eval_shuffle = None
        drop_cross = drop_zero = drop_shuffle = None
        if is_latent_arm:
            donors = eval_test.pop("captured_latents", None)
            eval_cross = train_latent.eval_gsm8k_latent(
                eval_model,
                tok,
                test_examples,
                n_latent=eval_n_latent,
                tau=tau,
                max_new=eval_max_new,
                latent_mode=latent_mode_arg,
                res_proj=eval_rp,
                mode_type="latent",
                ablate="cross_item",
                ablate_seed=seed,
                donor_latents=donors,
                prefill_answer_prefix=arm_prefill_ans,
                amp_dtype=amp_dtype,
            )
            eval_zero = train_latent.eval_gsm8k_latent(
                eval_model,
                tok,
                test_examples,
                n_latent=eval_n_latent,
                tau=tau,
                max_new=eval_max_new,
                latent_mode=latent_mode_arg,
                res_proj=eval_rp,
                mode_type="latent",
                ablate="zero",
                ablate_seed=seed,
                prefill_answer_prefix=arm_prefill_ans,
                amp_dtype=amp_dtype,
            )
            eval_shuffle = train_latent.eval_gsm8k_latent(
                eval_model,
                tok,
                test_examples,
                n_latent=eval_n_latent,
                tau=tau,
                max_new=eval_max_new,
                latent_mode=latent_mode_arg,
                res_proj=eval_rp,
                mode_type="latent",
                ablate="shuffle",
                ablate_seed=seed,
                prefill_answer_prefix=arm_prefill_ans,
                amp_dtype=amp_dtype,
            )
            del donors
            drop_cross = float(eval_test["accuracy"] - eval_cross["accuracy"])
            drop_zero = float(eval_test["accuracy"] - eval_zero["accuracy"])
            drop_shuffle = float(eval_test["accuracy"] - eval_shuffle["accuracy"])

        with open(os.path.join(arm_dir, "eval_items.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dev": eval_dev,
                    "test": eval_test,
                    "test_cross_item": eval_cross,
                    "test_zero": eval_zero,
                    "test_shuffle": eval_shuffle,
                },
                f,
                indent=2,
            )

        def _compact(ev: dict | None) -> dict | None:
            if ev is None:
                return None
            return {k: v for k, v in ev.items() if k not in ("results", "captured_latents")}

        arm_result = {
            "arm": arm,
            "config_fingerprint": arm_fp,
            "train_mode": train_mode,
            "feedback_mode": feedback_mode,
            "weight_dtype": str(weight_dtype),
            "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
            "eval_dtype": str(eval_dtype),
            "train_summary": train_summary,
            "checkpoint_meta": eval_meta,
            "eval_dev": _compact(eval_dev),
            "eval_test": _compact(eval_test),
            "eval_normal": _compact(eval_test),  # backward-compatible alias
            "eval_cross_item": _compact(eval_cross),
            "eval_zero": _compact(eval_zero),
            "eval_shuffle": _compact(eval_shuffle),
            "ablation_drop_cross_item": round(drop_cross, 6) if drop_cross is not None else None,
            "ablation_drop_zero": round(drop_zero, 6) if drop_zero is not None else None,
            "ablation_drop_shuffle": round(drop_shuffle, 6) if drop_shuffle is not None else None,
            "arm_elapsed_s": round(time.perf_counter() - arm_t0, 2),
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(arm_result, f, indent=2)
        results_by_arm[arm] = arm_result

        del eval_model, eval_rp
        if is_lora:
            del eval_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if prune_full_weights_after_eval and not is_lora and os.path.isdir(best_dir):
            for fname in os.listdir(best_dir):
                if fname.endswith((".safetensors", ".bin")) and fname != "res_proj.pt":
                    try:
                        os.remove(os.path.join(best_dir, fname))
                    except OSError:
                        pass

    gate = evaluate_go_nogo(
        results_by_arm,
        gate_margin=gate_margin,
        ablation_drop_min=ablation_drop_min,
    )
    summary = {
        "model": "smoke_tiny_qwen3" if smoke else model_name,
        "dtype": dtype,
        "loss_mode": loss_mode,
        "answer_weight": answer_weight,
        "stages": list(stages),
        "epochs_per_stage": list(epochs_per_stage),
        "c_latent": c_latent,
        "n_train": len(train_examples),
        "n_dev": len(dev_examples),
        "n_test": len(test_examples),
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t_matrix_start, 2),
        "arms": results_by_arm,
        "gate": gate,
    }
    report = format_report(summary)
    print("\n" + report, flush=True)

    with open(os.path.join(out_dir, "track_c_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "track_c_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    return summary


def _parse_int_tuple(s: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def _parse_float_tuple(s: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in s.split(",") if x.strip())


def main() -> None:
    p = argparse.ArgumentParser(description="Track C controlled 7-arm Coconut experiment matrix")
    p.add_argument("--smoke", action="store_true", help="Run tiny offline CPU smoke of the 7-arm runner")
    p.add_argument("--pilot", action="store_true", help="Fast pilot preset (n_train=1000, n_dev=100, n_test=100)")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", default="track_c_out")
    p.add_argument("--arms", default="all", help="Comma-separated arms or 'all'")
    p.add_argument("--n-train", type=int, default=4000, help="0 = all remaining filtered GSM8K train items")
    p.add_argument("--n-dev", type=int, default=200, help="Dev items carved from GSM8K train for selection")
    p.add_argument("--n-test", type=int, default=200, help="Held-out GSM8K test items for final report only")
    p.add_argument("--min-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--stages", default="0,1,2,3,4")
    p.add_argument("--epochs-per-stage", default="1,1,1,1,2")
    p.add_argument("--cot-epochs", type=float, default=2.0)
    p.add_argument("--nocot-epochs", type=float, default=2.0)
    p.add_argument("--c-latent", type=int, default=4)
    p.add_argument("--lr-full", type=float, default=3e-5)
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--replay-prob", type=float, default=0.20)
    p.add_argument("--loss-mode", default="mask_format", choices=train_latent.VALID_LOSS_MODES)
    p.add_argument("--answer-weight", type=float, default=4.0)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-feedback-mode", default="auto", choices=("auto", "raw", "rms_match", "res_proj"))
    p.add_argument("--eval-cot-max-new", type=int, default=512)
    p.add_argument("--eval-latent-max-new", type=int, default=256)
    p.add_argument("--gate-margin", type=float, default=0.08)
    p.add_argument("--ablation-drop-min", type=float, default=0.05)
    p.add_argument("--keep-stage-checkpoints", action="store_true")
    p.add_argument("--prune-full-weights-after-eval", action="store_true")
    p.add_argument("--overwrite-stale", action="store_true")
    p.add_argument("--use-8bit-adam", default="auto", choices=("auto", "on", "off"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.smoke:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_matrix(out_dir=tmpdir, arms=ALL_ARMS, smoke=True, seed=0)
            assert set(summary["arms"].keys()) == set(ALL_ARMS)
            assert os.path.isfile(os.path.join(tmpdir, "track_c_summary.json"))
            assert os.path.isfile(os.path.join(tmpdir, "track_c_report.txt"))
            # Verify stamped resume skips completed arms cleanly
            summary2 = run_matrix(out_dir=tmpdir, arms=ALL_ARMS, smoke=True, seed=0)
            assert set(summary2["arms"].keys()) == set(ALL_ARMS)
        print("PASS run_track_c smoke", flush=True)
        return

    n_train = 1000 if args.pilot else (None if args.n_train <= 0 else args.n_train)
    n_dev = 100 if args.pilot else args.n_dev
    n_test = 100 if args.pilot else args.n_test
    adam_8bit = {"auto": "auto", "on": True, "off": False}[args.use_8bit_adam]

    arms = ALL_ARMS if args.arms.strip().lower() == "all" else tuple(
        a.strip() for a in args.arms.split(",") if a.strip()
    )
    run_matrix(
        model_name=args.model,
        out_dir=args.out,
        arms=arms,
        n_train=n_train,
        n_dev=n_dev,
        n_test=n_test,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        stages=_parse_int_tuple(args.stages),
        epochs_per_stage=_parse_float_tuple(args.epochs_per_stage),
        cot_epochs=args.cot_epochs,
        nocot_epochs=args.nocot_epochs,
        c_latent=args.c_latent,
        lr_full=args.lr_full,
        lr_lora=args.lr_lora,
        grad_accum=args.grad_accum,
        max_tokens=args.max_tokens,
        replay_prob=args.replay_prob,
        loss_mode=args.loss_mode,
        answer_weight=args.answer_weight,
        tau=args.tau,
        dtype=args.dtype,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_feedback_mode=args.lora_feedback_mode,
        eval_cot_max_new=args.eval_cot_max_new,
        eval_latent_max_new=args.eval_latent_max_new,
        gate_margin=args.gate_margin,
        ablation_drop_min=args.ablation_drop_min,
        keep_stage_checkpoints=args.keep_stage_checkpoints,
        prune_full_weights_after_eval=args.prune_full_weights_after_eval,
        overwrite_stale=args.overwrite_stale,
        use_8bit_adam=adam_8bit,
        seed=args.seed,
        smoke=False,
    )


if __name__ == "__main__":
    main()
