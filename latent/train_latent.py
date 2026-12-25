"""train_latent.py -- Coconut-style continuous latent trainer on Qwen3 (Full FT & LoRA).

Implements Track A fixes + numerical/OOM/eval hardening:
  - Configurable feedback modes: raw, rms_match, res_proj, soft_proj (matching kv.py)
  - 5-segment target spans: reasoning | format (-100) | pure answer value | <|im_end|> (w=1) | trailing \n (-100)
  - Full curriculum (default stages 0..4), final stage aligned to fixed n_latent with all text removed,
    per-stage AdamW reset, fresh per-stage warmup + cosine, and per-stage crash-safe resume
  - Mixed-precision safety: fp32 master weights required for AdamW (never fp16 trainable norms or raw
    bf16 Full FT stagnation); mixed-dtype output-cast hook on fp32 unfrozen norms; optional 8-bit AdamW
    on <20 GB GPUs; catastrophic NaN/OOM abort guards
  - Exact-match checkpoint selection on dev split, strict ANSWER grader (no lucky first-number fallback),
    and zero / shuffle / cross_item (in-distribution donor) latent ablation controls.

Standalone within latent/: imports only stdlib, torch, peft, transformers, latent_data, kv.
Batch size 1 everywhere.
"""

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

try:
    import peft.tuners.lora.torchao as _lora_torchao
    _lora_torchao.is_torchao_available = lambda: False
except Exception:
    pass

from peft import LoraConfig, PeftModel, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv  # noqa: E402
import latent_data  # noqa: E402

_ANSWER_RE = re.compile(r"^[ \t>*#]*ANSWER[ \t*]*:[ \t*]*(.*?)[ \t*]*$", re.M | re.I)
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

VALID_LATENT_MODES = ("raw", "rms_match", "res_proj", "soft_proj")
VALID_LOSS_MODES = ("standard", "mask_format", "upweight_ans")
VALID_EVAL_MODE_TYPES = ("latent", "no_cot_direct", "text_cot")
VALID_ABLATE_MODES = ("none", "zero", "shuffle", "cross_item")


def _soft_proj_diff(h: torch.Tensor, E: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Differentiable soft projection (kept for backward compatibility / ablation control)."""
    return kv.project_latent(h, E, mode="soft_proj", tau=tau)


def _get_backbone(model):
    """Return inner Qwen3Model backbone (below CausalLM + PEFT wrapper) if present."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(m, "model", None)


def _model_dtype_str(model) -> str:
    try:
        return str(next(model.parameters()).dtype)
    except StopIteration:
        return "unknown"


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _tokenize_target_spans(tok, ex_stage: dict) -> tuple[list[int], int, int, int, int]:
    """Encode target string and return `(t_ids, r_end, f_end, a_end, stop_end)`.

    `t_ids` ALWAYS equals `tok.encode(ex_stage["target"], add_special_tokens=False)` so
    stage=0 shifted-CE parity holds exactly even under BPE merges across boundaries:
      - `[0, r_end)`        : remaining reasoning tokens (supervised, w=1.0)
      - `[r_end, f_end)`    : format boilerplate (`\\n</think>\\n\\nANSWER: `, masked -100)
      - `[f_end, a_end)`    : pure answer value tokens ONLY (measured in `loss_answer`, w=answer_weight)
      - `[a_end, stop_end)` : stop token `<|im_end|>` (supervised w=1.0 so model learns to stop)
      - `[stop_end, len)`   : trailing template `\\n` after `<|im_end|>` (masked -100; never generated)
    """
    target = ex_stage["target"]
    t_ids = tok.encode(target, add_special_tokens=False)
    lt = len(t_ids)

    if (
        "target_reasoning" in ex_stage
        and "target_format" in ex_stage
        and "target_answer" in ex_stage
        and (
            ex_stage["target_reasoning"]
            + ex_stage["target_format"]
            + ex_stage["target_answer"]
            == target
        )
    ):
        t_r = ex_stage["target_reasoning"]
        t_f = ex_stage["target_format"]
        t_a = ex_stage["target_answer"]
        t_val = ex_stage.get("target_answer_value")
        t_stop = ex_stage.get("target_stop")
        t_trail = ex_stage.get("target_trailing")
        if not (
            t_val is not None
            and t_stop is not None
            and t_trail is not None
            and (t_val + t_stop + t_trail == t_a)
        ):
            t_val = t_stop = t_trail = None
    else:
        marker = "\n</think>\n\nANSWER: "
        pos = target.find(marker)
        if pos >= 0:
            t_r = target[:pos]
            t_f = marker
            t_a = target[pos + len(marker) :]
            t_val = t_stop = t_trail = None
        else:
            return t_ids, 0, 0, lt, lt

    if t_val is None:
        stop_tok = "<|im_end|>"
        sp = t_a.rfind(stop_tok)
        if sp >= 0:
            t_val = t_a[:sp]
            t_stop = stop_tok
            t_trail = t_a[sp + len(stop_tok) :]
        else:
            t_val = t_a.rstrip("\r\n")
            t_stop = ""
            t_trail = t_a[len(t_val) :]

    ids_r = tok.encode(t_r, add_special_tokens=False) if t_r else []
    ids_rf = tok.encode(t_r + t_f, add_special_tokens=False) if (t_r or t_f) else []
    ids_rfv = tok.encode(t_r + t_f + t_val, add_special_tokens=False) if (t_r or t_f or t_val) else []
    ids_rfvs = (
        tok.encode(t_r + t_f + t_val + t_stop, add_special_tokens=False)
        if (t_r or t_f or t_val or t_stop)
        else []
    )

    r_end = _common_prefix_len(t_ids, ids_r) if t_r else 0
    f_end = _common_prefix_len(t_ids, ids_rf) if (t_r or t_f) else 0
    a_end = _common_prefix_len(t_ids, ids_rfv) if (t_r or t_f or t_val) else f_end
    stop_end = _common_prefix_len(t_ids, ids_rfvs) if (t_r or t_f or t_val or t_stop) else a_end

    # If tokenizer exposes <|im_end|> ID directly, snap stop boundary cleanly to the last <|im_end|>
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>") if hasattr(tok, "convert_tokens_to_ids") else None
    if t_stop == "<|im_end|>" and im_end_id is not None and im_end_id in t_ids[f_end:]:
        last_im = lt - 1 - t_ids[::-1].index(im_end_id)
        if last_im >= f_end:
            a_end = last_im
            stop_end = last_im + 1

    r_end = max(0, min(r_end, lt))
    f_end = max(r_end, min(f_end, lt))
    a_end = max(f_end, min(a_end, lt))
    stop_end = max(a_end, min(stop_end, lt))
    if t_val and a_end <= f_end and f_end < lt:
        a_end = min(lt, f_end + 1)
        stop_end = max(stop_end, a_end)
    return t_ids, r_end, f_end, a_end, stop_end


def _prepare_stage_tokens(
    tok,
    ex_stage: dict,
    *,
    max_tokens: int,
    skip_overlong: bool,
):
    """Tokenize one formatted curriculum example, applying max_tokens policy."""
    p_ids = tok.encode(ex_stage["prefix"], add_special_tokens=False)
    t_ids, r_end, f_end, a_end, stop_end = _tokenize_target_spans(tok, ex_stage)
    n_latent = int(ex_stage["n_latent"])

    if len(p_ids) + n_latent + len(t_ids) > max_tokens:
        if skip_overlong:
            return None
        avail_t = max_tokens - len(p_ids) - n_latent
        if avail_t < 1:
            keep_p = max(1, max_tokens - n_latent - 1)
            p_ids = p_ids[-keep_p:]
            avail_t = 1
        t_ids = t_ids[:avail_t]
        r_end = min(r_end, len(t_ids))
        f_end = min(f_end, len(t_ids))
        a_end = min(a_end, len(t_ids))
        stop_end = min(stop_end, len(t_ids))

    return p_ids, t_ids, r_end, f_end, a_end, stop_end, n_latent


def _pad_token_id(tok) -> int:
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    return 0 if pad_id is None else int(pad_id)


def _item_loss_and_metrics(
    per_tok: torch.Tensor,
    logits_fp32: torch.Tensor,
    r_end: int,
    f_end: int,
    a_end: int,
    stop_end: int,
    *,
    loss_mode: str,
    answer_weight: float,
    n_latent: int,
    h_min: float,
    h_max: float,
    e_min: float,
    e_max: float,
    step0_e=None,
) -> tuple[torch.Tensor, dict]:
    """Compute per-item masked/upweighted loss and diagnostics from per-token CE."""
    lt = int(per_tok.shape[0])
    nonfinite_logits = int((~torch.isfinite(logits_fp32)).sum().item())

    n_reason = r_end
    n_fmt = max(0, f_end - r_end)
    n_ans = max(0, a_end - f_end)
    n_stop = max(0, stop_end - a_end)
    n_trail = max(0, lt - stop_end)

    loss_reasoning = float(per_tok[:r_end].detach().mean().item()) if n_reason > 0 else None
    loss_format = float(per_tok[r_end:f_end].detach().mean().item()) if n_fmt > 0 else None
    loss_answer = float(per_tok[f_end:a_end].detach().mean().item()) if n_ans > 0 else None
    loss_stop = float(per_tok[a_end:stop_end].detach().mean().item()) if n_stop > 0 else None

    if loss_mode == "standard":
        loss = per_tok.mean()
    elif loss_mode == "mask_format":
        weights = torch.ones(lt, dtype=torch.float32, device=per_tok.device)
        if f_end > r_end:
            weights[r_end:f_end] = 0.0
        if lt > stop_end:
            weights[stop_end:] = 0.0  # trailing template \n after <|im_end|> (never generated)
        w_sum = weights.sum()
        if float(w_sum.detach().item()) > 0.0:
            loss = (per_tok * weights).sum() / w_sum
        else:
            loss = per_tok.mean()
    else:  # "upweight_ans"
        weights = torch.ones(lt, dtype=torch.float32, device=per_tok.device)
        if f_end > r_end:
            weights[r_end:f_end] = 0.0
        if n_ans > 0:
            weights[f_end:a_end] = float(answer_weight)
        # Keep <|im_end|> supervised at weight 1.0 (not 4x!), mask trailing \n at 0.0
        if lt > stop_end:
            weights[stop_end:] = 0.0
        w_sum = weights.sum()
        if float(w_sum.detach().item()) > 0.0:
            loss = (per_tok * weights).sum() / w_sum
        else:
            loss = per_tok.mean()

    if nonfinite_logits > 0 and torch.isfinite(loss):
        loss = loss + torch.tensor(float("nan"), device=loss.device, dtype=loss.dtype)

    loss_val = float(loss.detach().item()) if torch.isfinite(loss) else float("nan")
    metrics = {
        "loss_total": loss_val,
        "loss_reasoning": loss_reasoning,
        "loss_format": loss_format,
        "loss_answer": loss_answer,
        "loss_stop": loss_stop,
        "n_reasoning_tokens": n_reason,
        "n_format_tokens": n_fmt,
        "n_answer_tokens": n_ans,
        "n_stop_tokens": n_stop,
        "n_trailing_tokens": n_trail,
        "n_latent": n_latent,
        "h_norm_min": h_min,
        "h_norm_max": h_max,
        "e_norm_min": e_min,
        "e_norm_max": e_max,
        "nonfinite_logits": nonfinite_logits,
        "step0_e": step0_e,
    }
    return loss, metrics


def coconut_loss(
    model,
    tok,
    ex_stage: dict,
    *,
    latent_mode: str = "rms_match",
    res_proj=None,
    rms_e: float | None = None,
    loss_mode: str = "standard",
    answer_weight: float = 4.0,
    tau: float = 1.0,
    max_tokens: int = 512,
    skip_overlong: bool = False,
    return_metrics: bool = False,
    capture_step0_e: bool = False,
):
    """Compute Coconut curriculum cross-entropy loss on target tokens after n_latent steps.

    Supports all 4 feedback modes (`raw`, `rms_match`, `res_proj`, `soft_proj`) via
    `kv.project_latent()` (exact parity with eval) and all 3 loss modes (`standard`,
    `mask_format`, `upweight_ans`). Never drops NaN/Inf logits silently.
    """
    if latent_mode not in VALID_LATENT_MODES:
        raise ValueError(f"unknown latent_mode={latent_mode!r}; expected one of {VALID_LATENT_MODES}")
    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(f"unknown loss_mode={loss_mode!r}; expected one of {VALID_LOSS_MODES}")

    prep = _prepare_stage_tokens(tok, ex_stage, max_tokens=max_tokens, skip_overlong=skip_overlong)
    if prep is None:
        return (None, None) if return_metrics else None
    p_ids, t_ids, r_end, f_end, a_end, stop_end, n_latent = prep

    dev = kv._device(model)
    E = kv._embed_weight(model)
    backbone = _get_backbone(model)

    prefix_ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
    target_ids = torch.tensor([t_ids], dtype=torch.long, device=dev)
    lp = prefix_ids.shape[1]
    lt = target_ids.shape[1]

    eff_rms_e = rms_e
    if eff_rms_e is None and latent_mode in ("rms_match", "res_proj") and n_latent > 0:
        eff_rms_e = kv._embed_rms(E)

    h_norm_tensors: list[torch.Tensor] = []
    e_norm_tensors: list[torch.Tensor] = []
    step0_e = None

    if backbone is not None:
        # Fast, low-VRAM path: run inner backbone directly so we never store
        # all intermediate hidden_states tuples or run lm_head on latent steps 0..n-2.
        out = backbone(
            input_ids=prefix_ids,
            use_cache=True,
            position_ids=torch.arange(0, lp, device=dev)[None],
        )
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        cur_pos = lp

        for step_i in range(n_latent):
            h_norm_tensors.append(h.detach().float().norm())
            e = kv.project_latent(
                h,
                E,
                mode=latent_mode,
                rms_e=eff_rms_e,
                tau=tau,
                res_proj=res_proj,
            )
            if capture_step0_e and step_i == 0 and e.requires_grad:
                e.retain_grad()
                step0_e = e
            e_norm_tensors.append(e.detach().float().norm())
            out = backbone(
                inputs_embeds=e,
                past_key_values=past,
                use_cache=True,
                position_ids=torch.tensor([[cur_pos]], device=dev),
            )
            past = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            cur_pos += 1
        if n_latent > 0:
            h_norm_tensors.append(h.detach().float().norm())

        out_emb = model.get_output_embeddings()
        W_lm = kv._lm_head_weight(model)
        b_lm = getattr(out_emb, "bias", None) if out_emb is not None else None
        first_logit = F.linear(h.to(device=W_lm.device, dtype=W_lm.dtype), W_lm, b_lm)

        # Note: never enable HF gradient_checkpointing here because Qwen3DecoderLayer
        # silently sets past_key_values=None when gradient_checkpointing is active.
        if lt > 1:
            target_out = backbone(
                input_ids=target_ids[:, :-1],
                past_key_values=past,
                use_cache=False,
                position_ids=torch.arange(cur_pos, cur_pos + lt - 1, device=dev)[None],
            )
            rest_logits = F.linear(
                target_out.last_hidden_state.to(device=W_lm.device, dtype=W_lm.dtype),
                W_lm,
                b_lm,
            )
            all_logits = torch.cat([first_logit, rest_logits], dim=1)
        else:
            target_out = None
            all_logits = first_logit
    else:
        out = model(
            input_ids=prefix_ids,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
            position_ids=torch.arange(0, lp, device=dev)[None],
        )
        past = out.past_key_values
        h = out.hidden_states[-1][:, -1:, :]
        first_logit = out.logits[:, -1:, :]
        cur_pos = lp

        for step_i in range(n_latent):
            h_norm_tensors.append(h.detach().float().norm())
            e = kv.project_latent(
                h,
                E,
                mode=latent_mode,
                rms_e=eff_rms_e,
                tau=tau,
                res_proj=res_proj,
            )
            if capture_step0_e and step_i == 0 and e.requires_grad:
                e.retain_grad()
                step0_e = e
            e_norm_tensors.append(e.detach().float().norm())
            out = model(
                inputs_embeds=e,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
                position_ids=torch.tensor([[cur_pos]], device=dev),
            )
            past = out.past_key_values
            h = out.hidden_states[-1][:, -1:, :]
            if step_i == n_latent - 1:
                first_logit = out.logits[:, -1:, :]
            cur_pos += 1
        if n_latent > 0:
            h_norm_tensors.append(h.detach().float().norm())

        target_out = model(
            input_ids=target_ids,
            past_key_values=past,
            use_cache=False,
            position_ids=torch.arange(cur_pos, cur_pos + lt, device=dev)[None],
        )
        all_logits = torch.cat([first_logit, target_out.logits[:, :-1, :]], dim=1)

    logits_fp32 = all_logits[0].float()
    per_tok = F.cross_entropy(logits_fp32, target_ids[0], reduction="none")

    if h_norm_tensors:
        hs = torch.stack(h_norm_tensors)
        h_min, h_max = float(hs.amin().item()), float(hs.amax().item())
    else:
        h_min, h_max = 0.0, 0.0
    if e_norm_tensors:
        es = torch.stack(e_norm_tensors)
        e_min, e_max = float(es.amin().item()), float(es.amax().item())
    else:
        e_min, e_max = 0.0, 0.0

    loss, metrics = _item_loss_and_metrics(
        per_tok,
        logits_fp32,
        r_end,
        f_end,
        a_end,
        stop_end,
        loss_mode=loss_mode,
        answer_weight=answer_weight,
        n_latent=n_latent,
        h_min=h_min,
        h_max=h_max,
        e_min=e_min,
        e_max=e_max,
        step0_e=step0_e,
    )

    del past, out, target_out, all_logits, logits_fp32, per_tok

    if not return_metrics:
        return loss
    return loss, metrics


def coconut_loss_batch(
    model,
    tok,
    ex_stages: list[dict],
    *,
    latent_mode: str = "rms_match",
    res_proj=None,
    rms_e: float | None = None,
    loss_mode: str = "standard",
    answer_weight: float = 4.0,
    tau: float = 1.0,
    max_tokens: int = 512,
    skip_overlong: bool = False,
) -> tuple[torch.Tensor | None, list[dict], int]:
    """Batched Coconut curriculum loss with exact per-item gradient parity to `coconut_loss`.

    All items in `ex_stages` must share the same `n_latent`. Prefixes are left-padded so
    every item's last real prefix token sits at index `-1`, with exact RoPE `position_ids`
    (`0..lp_b-1`, then `lp_b..lp_b+n_latent-1`, then `lp_b+n_latent..`) and padding masked
    out via `attention_mask`. Returns `(valid_loss_sum, per_item_metrics, n_overlong)`,
    where `valid_loss_sum` is the sum of per-item mean losses over finite items only.
    """
    if latent_mode not in VALID_LATENT_MODES:
        raise ValueError(f"unknown latent_mode={latent_mode!r}; expected one of {VALID_LATENT_MODES}")
    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(f"unknown loss_mode={loss_mode!r}; expected one of {VALID_LOSS_MODES}")

    prepared = []
    prepared_stages = []
    n_overlong = 0
    for ex_stage in ex_stages:
        prep = _prepare_stage_tokens(tok, ex_stage, max_tokens=max_tokens, skip_overlong=skip_overlong)
        if prep is None:
            n_overlong += 1
        else:
            prepared.append(prep)
            prepared_stages.append(ex_stage)

    if not prepared:
        return None, [], n_overlong

    n_latents = {p[6] for p in prepared}
    if len(n_latents) != 1:
        raise ValueError(f"coconut_loss_batch requires uniform n_latent per batch, got {sorted(n_latents)}")
    n_latent = prepared[0][6]
    B = len(prepared)

    if B == 1:
        # Zero-padding single-item fast path (keeps exact parity & avoids mask overhead)
        loss, m = coconut_loss(
            model,
            tok,
            ex_stages[0] if n_overlong == 0 else next(
                ex for ex in ex_stages
                if _prepare_stage_tokens(tok, ex, max_tokens=max_tokens, skip_overlong=skip_overlong) is not None
            ),
            latent_mode=latent_mode,
            res_proj=res_proj,
            rms_e=rms_e,
            loss_mode=loss_mode,
            answer_weight=answer_weight,
            tau=tau,
            max_tokens=max_tokens,
            skip_overlong=skip_overlong,
            return_metrics=True,
        )
        if loss is None:
            return None, [], n_overlong
        valid = bool(torch.isfinite(loss) and m["nonfinite_logits"] == 0)
        m["valid"] = valid
        return (loss if valid else None), [m], n_overlong

    dev = kv._device(model)
    E = kv._embed_weight(model)
    backbone = _get_backbone(model)
    pad_id = _pad_token_id(tok)

    lp_list = [len(p[0]) for p in prepared]
    lt_list = [len(p[1]) for p in prepared]
    max_lp = max(lp_list)
    max_lt = max(lt_list)
    has_left_pad = any(lp != max_lp for lp in lp_list)
    has_right_pad = any(lt != max_lt for lt in lt_list)

    prefix_ids = torch.full((B, max_lp), pad_id, dtype=torch.long)
    prefix_mask = torch.zeros((B, max_lp), dtype=torch.long)
    prefix_pos = torch.zeros((B, max_lp), dtype=torch.long)
    target_ids = torch.full((B, max_lt), pad_id, dtype=torch.long)
    target_mask = torch.zeros((B, max_lt), dtype=torch.long)

    for b, (p_ids, t_ids, *_rest) in enumerate(prepared):
        lp = len(p_ids)
        lt = len(t_ids)
        pad_l = max_lp - lp
        prefix_ids[b, pad_l:] = torch.tensor(p_ids, dtype=torch.long)
        prefix_mask[b, pad_l:] = 1
        prefix_pos[b, pad_l:] = torch.arange(lp, dtype=torch.long)
        target_ids[b, :lt] = torch.tensor(t_ids, dtype=torch.long)
        target_mask[b, :lt] = 1

    prefix_ids = prefix_ids.to(dev, non_blocking=True)
    prefix_mask = prefix_mask.to(dev, non_blocking=True)
    prefix_pos = prefix_pos.to(dev, non_blocking=True)
    target_ids = target_ids.to(dev, non_blocking=True)
    target_mask = target_mask.to(dev, non_blocking=True)
    lp_tensor = torch.tensor(lp_list, dtype=torch.long, device=dev)

    eff_rms_e = rms_e
    if eff_rms_e is None and latent_mode in ("rms_match", "res_proj") and n_latent > 0:
        eff_rms_e = kv._embed_rms(E)

    # Pre-build prefix+latent mask once (sliced in-place per step with zero allocations)
    full_lat_mask = (
        torch.cat([prefix_mask, torch.ones((B, n_latent), dtype=torch.long, device=dev)], dim=1)
        if (has_left_pad or has_right_pad)
        else None
    )
    step_pos_base = lp_tensor[:, None]

    h_norm_tensors: list[torch.Tensor] = []
    e_norm_tensors: list[torch.Tensor] = []

    if backbone is not None:
        out = backbone(
            input_ids=prefix_ids,
            attention_mask=(prefix_mask if has_left_pad else None),
            position_ids=prefix_pos,
            use_cache=True,
        )
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]

        for step_i in range(n_latent):
            h_norm_tensors.append(h.detach().float().norm(dim=-1).squeeze(-1))
            e = kv.project_latent(
                h,
                E,
                mode=latent_mode,
                rms_e=eff_rms_e,
                tau=tau,
                res_proj=res_proj,
            )
            e_norm_tensors.append(e.detach().float().norm(dim=-1).squeeze(-1))
            out = backbone(
                inputs_embeds=e,
                past_key_values=past,
                attention_mask=(full_lat_mask[:, : max_lp + step_i + 1] if has_left_pad else None),
                position_ids=step_pos_base + step_i,
                use_cache=True,
            )
            past = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
        if n_latent > 0:
            h_norm_tensors.append(h.detach().float().norm(dim=-1).squeeze(-1))

        out_emb = model.get_output_embeddings()
        W_lm = kv._lm_head_weight(model)
        b_lm = getattr(out_emb, "bias", None) if out_emb is not None else None
        first_logit = F.linear(h.to(device=W_lm.device, dtype=W_lm.dtype), W_lm, b_lm)

        if max_lt > 1:
            tgt_in = target_ids[:, :-1]
            tgt_pos = (lp_tensor + n_latent)[:, None] + torch.arange(max_lt - 1, device=dev)[None, :]
            tgt_attn_mask = (
                torch.cat([full_lat_mask, target_mask[:, :-1]], dim=1)
                if (has_left_pad or has_right_pad)
                else None
            )
            target_out = backbone(
                input_ids=tgt_in,
                past_key_values=past,
                attention_mask=tgt_attn_mask,
                position_ids=tgt_pos,
                use_cache=False,
            )
            rest_logits = F.linear(
                target_out.last_hidden_state.to(device=W_lm.device, dtype=W_lm.dtype),
                W_lm,
                b_lm,
            )
            all_logits = torch.cat([first_logit, rest_logits], dim=1)
        else:
            target_out = None
            all_logits = first_logit
    else:
        out = model(
            input_ids=prefix_ids,
            attention_mask=(prefix_mask if has_left_pad else None),
            position_ids=prefix_pos,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        h = out.hidden_states[-1][:, -1:, :]
        first_logit = out.logits[:, -1:, :]

        for step_i in range(n_latent):
            h_norm_tensors.append(h.detach().float().norm(dim=-1).squeeze(-1))
            e = kv.project_latent(
                h,
                E,
                mode=latent_mode,
                rms_e=eff_rms_e,
                tau=tau,
                res_proj=res_proj,
            )
            e_norm_tensors.append(e.detach().float().norm(dim=-1).squeeze(-1))
            out = model(
                inputs_embeds=e,
                past_key_values=past,
                attention_mask=(full_lat_mask[:, : max_lp + step_i + 1] if has_left_pad else None),
                position_ids=step_pos_base + step_i,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            h = out.hidden_states[-1][:, -1:, :]
            if step_i == n_latent - 1:
                first_logit = out.logits[:, -1:, :]
        if n_latent > 0:
            h_norm_tensors.append(h.detach().float().norm(dim=-1).squeeze(-1))

        tgt_pos = (lp_tensor + n_latent)[:, None] + torch.arange(max_lt, device=dev)[None, :]
        tgt_attn_mask = (
            torch.cat([full_lat_mask, target_mask], dim=1)
            if (has_left_pad or has_right_pad)
            else None
        )
        target_out = model(
            input_ids=target_ids,
            past_key_values=past,
            attention_mask=tgt_attn_mask,
            position_ids=tgt_pos,
            use_cache=False,
        )
        all_logits = torch.cat([first_logit, target_out.logits[:, :-1, :]], dim=1)

    logits_fp32 = all_logits.float()
    per_tok_all = F.cross_entropy(
        logits_fp32.reshape(-1, logits_fp32.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape(B, max_lt)

    if h_norm_tensors:
        hs = torch.stack(h_norm_tensors, dim=0)  # [n_latent+1, B]
        h_mins = hs.amin(dim=0).tolist()
        h_maxs = hs.amax(dim=0).tolist()
    else:
        h_mins = [0.0] * B
        h_maxs = [0.0] * B
    if e_norm_tensors:
        es = torch.stack(e_norm_tensors, dim=0)  # [n_latent, B]
        e_mins = es.amin(dim=0).tolist()
        e_maxs = es.amax(dim=0).tolist()
    else:
        e_mins = [0.0] * B
        e_maxs = [0.0] * B

    valid_losses: list[torch.Tensor] = []
    metrics_list: list[dict] = []
    for b, (_p_ids, t_ids, r_end, f_end, a_end, stop_end, _nl) in enumerate(prepared):
        lt = len(t_ids)
        loss_b, m_b = _item_loss_and_metrics(
            per_tok_all[b, :lt],
            logits_fp32[b, :lt],
            r_end,
            f_end,
            a_end,
            stop_end,
            loss_mode=loss_mode,
            answer_weight=answer_weight,
            n_latent=n_latent,
            h_min=float(h_mins[b]),
            h_max=float(h_maxs[b]),
            e_min=float(e_mins[b]),
            e_max=float(e_maxs[b]),
        )
        valid_b = bool(torch.isfinite(loss_b) and m_b["nonfinite_logits"] == 0)
        m_b["valid"] = valid_b
        metrics_list.append(m_b)
        if valid_b:
            valid_losses.append(loss_b)

    if torch.is_grad_enabled() and 0 < len(valid_losses) < B:
        # In a batched forward pass, any non-finite item contaminates W.grad
        # through 0.0 * NaN = NaN during backward(). Drop the mixed batch graph
        # completely and recompute only the valid items cleanly.
        valid_stages = [prepared_stages[b] for b, m in enumerate(metrics_list) if m["valid"]]
        del past, out, target_out, all_logits, logits_fp32, per_tok_all, valid_losses
        clean_losses: list[torch.Tensor] = []
        for ex_s in valid_stages:
            l_i, m_i = coconut_loss(
                model,
                tok,
                ex_s,
                latent_mode=latent_mode,
                res_proj=res_proj,
                rms_e=rms_e,
                loss_mode=loss_mode,
                answer_weight=answer_weight,
                tau=tau,
                max_tokens=max_tokens,
                skip_overlong=skip_overlong,
                return_metrics=True,
            )
            if l_i is not None and torch.isfinite(l_i) and m_i["nonfinite_logits"] == 0:
                clean_losses.append(l_i)
        total_valid_loss = torch.stack(clean_losses).sum() if clean_losses else None
        return total_valid_loss, metrics_list, n_overlong

    del past, out, target_out, all_logits, logits_fp32, per_tok_all
    total_valid_loss = torch.stack(valid_losses).sum() if valid_losses else None
    return total_valid_loss, metrics_list, n_overlong


def check_first_latent_step_grad(
    model,
    tok,
    ex_stage: dict,
    *,
    latent_mode: str = "rms_match",
    res_proj=None,
    loss_mode: str = "mask_format",
    answer_weight: float = 4.0,
    tau: float = 1.0,
    max_tokens: int = 512,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    """Verify gradients are finite and > 0 at latent step 0 (not just the final step)."""
    if int(ex_stage.get("n_latent", 0)) < 1:
        raise ValueError("check_first_latent_step_grad requires ex_stage['n_latent'] >= 1")
    was_training = model.training
    res_was_training = res_proj.training if res_proj is not None else False
    model.train()
    if res_proj is not None:
        res_proj.train()

    dev = kv._device(model)
    params = [p for p in model.parameters() if p.requires_grad]
    if res_proj is not None:
        params.extend(p for p in res_proj.parameters() if p.requires_grad)
    for p in params:
        p.grad = None

    use_amp = amp_dtype in (torch.float16, torch.bfloat16) and torch.cuda.is_available() and dev.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()

    probe_scale = 1024.0 if (use_amp and amp_dtype == torch.float16) else 1.0
    try:
        with amp_ctx:
            loss, metrics = coconut_loss(
                model,
                tok,
                ex_stage,
                latent_mode=latent_mode,
                res_proj=res_proj,
                loss_mode=loss_mode,
                answer_weight=answer_weight,
                tau=tau,
                max_tokens=max_tokens,
                return_metrics=True,
                capture_step0_e=True,
            )
        (loss * probe_scale).backward()
        step0_e = metrics["step0_e"]
        step0_grad = step0_e.grad if step0_e is not None else None
        step0_norm = (
            float(step0_grad.detach().float().norm().item()) / probe_scale
            if step0_grad is not None
            else 0.0
        )
        param_grads = [p.grad for p in params if p.grad is not None]
        model_grad_norm = (
            math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in param_grads)) / probe_scale
            if param_grads
            else 0.0
        )
        res_grad_norm = 0.0
        if res_proj is not None:
            rg = [p.grad for p in res_proj.parameters() if p.grad is not None]
            if rg:
                res_grad_norm = (
                    math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in rg))
                    / probe_scale
                )
        finite = (
            bool(torch.isfinite(loss))
            and math.isfinite(step0_norm)
            and math.isfinite(model_grad_norm)
            and metrics["nonfinite_logits"] == 0
        )
        return {
            "loss": float(loss.detach().item()),
            "step0_e_grad_norm": step0_norm,
            "model_grad_norm": model_grad_norm,
            "res_proj_grad_norm": res_grad_norm,
            "nonfinite_logits": metrics["nonfinite_logits"],
            "finite": finite,
        }
    finally:
        for p in params:
            p.grad = None
        if not was_training:
            model.eval()
        if res_proj is not None and not res_was_training:
            res_proj.eval()


def _cast_norm_out_to_input_dtype(_mod, inp, out):
    """Keep mixed-precision norm modules compatible with fp16/bf16 downstream linear layers."""
    if inp and isinstance(inp[0], torch.Tensor) and isinstance(out, torch.Tensor):
        if out.dtype != inp[0].dtype:
            return out.to(inp[0].dtype)
    return out


def _unfreeze_norms(model) -> list[str]:
    """Unfreeze RMSNorm/LayerNorm weights in fp32 (preventing fp16 AdamW underflow/NaN).

    Attaches a lightweight output-dtype cast hook on every upcast norm module so
    Qwen3RMSNorm (which returns `fp32` when `weight` is fp32 and `x` is fp16/bf16)
    continues to emit `x.dtype` for downstream fp16/bf16 projections both inside and
    outside `autocast`.
    """
    unfrozen = []
    for mod_name, mod in model.named_modules():
        if "norm" not in mod_name.lower() or "lora_" in mod_name.lower():
            continue
        direct_params = list(mod.named_parameters(recurse=False))
        if not direct_params:
            continue
        changed = False
        for pname, p in direct_params:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            p.requires_grad = True
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            unfrozen.append(full_name)
            changed = True
        if changed and not getattr(mod, "_hive_fp32_norm_hook", False):
            mod.register_forward_hook(_cast_norm_out_to_input_dtype)
            setattr(mod, "_hive_fp32_norm_hook", True)
    return unfrozen


def attach_latent_lora(
    model,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    *,
    train_norms: bool = False,
):
    """Attach LoRA adapters to attention + MLP projections (optionally unfreezing fp32 norms)."""
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
        bias="none",
    )
    peft_model = get_peft_model(model, cfg)
    # Ensure all LoRA adapter weights are fp32 so AdamW never underflows on fp16/bf16 bases.
    for name, p in peft_model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if train_norms:
        _unfreeze_norms(peft_model)
    return peft_model


def load_latent_lora(model, adapter_dir: str, *, is_trainable: bool = True):
    """Load an existing latent LoRA checkpoint (plus any saved extra trainable norms)."""
    peft_model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=is_trainable)
    extra_path = os.path.join(adapter_dir, "extra_trainable.pt")
    if os.path.isfile(extra_path):
        extra_sd = torch.load(extra_path, map_location="cpu", weights_only=True)
        if is_trainable:
            _unfreeze_norms(peft_model)
        named = dict(peft_model.named_parameters())
        with torch.no_grad():
            for name, tensor in extra_sd.items():
                if name in named:
                    p = named[name]
                    if is_trainable and p.dtype != torch.float32:
                        p.data = p.data.float()
                    p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                    if is_trainable:
                        p.requires_grad = True
    if is_trainable:
        for _n, p in peft_model.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    return peft_model


def save_latent_checkpoint(
    model,
    ckpt_dir: str,
    *,
    res_proj=None,
    meta: dict | None = None,
) -> None:
    """Save Full FT or PEFT LoRA checkpoint + optional res_proj + optional trainable norms."""
    os.makedirs(ckpt_dir, exist_ok=True)
    is_peft = isinstance(model, PeftModel)
    model.save_pretrained(ckpt_dir)

    has_extra = False
    if is_peft:
        extra = {
            name: p.detach().cpu()
            for name, p in model.named_parameters()
            if p.requires_grad and "lora_" not in name
        }
        if extra:
            torch.save(extra, os.path.join(ckpt_dir, "extra_trainable.pt"))
            has_extra = True

    has_res = False
    if res_proj is not None:
        kv.save_res_proj(res_proj, ckpt_dir)
        has_res = True

    meta_out = dict(meta or {})
    meta_out.update(
        {
            "train_mode": "lora" if is_peft else "full",
            "has_res_proj": has_res,
            "has_extra_trainable": has_extra,
            "dtype": _model_dtype_str(model),
        }
    )
    with open(os.path.join(ckpt_dir, "latent_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)


def load_latent_checkpoint(
    ckpt_dir: str,
    *,
    base_model=None,
    dtype=None,
    attn_implementation: str = "sdpa",
    device_map=None,
    is_trainable: bool = False,
):
    """Reload either a Full FT or PEFT LoRA checkpoint along with optional `res_proj`."""
    from transformers import AutoModelForCausalLM

    meta_path = os.path.join(ckpt_dir, "latent_meta.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    is_lora = os.path.isfile(os.path.join(ckpt_dir, "adapter_config.json"))
    if is_lora:
        if base_model is None:
            raise ValueError("base_model is required to load a LoRA checkpoint")
        model = load_latent_lora(base_model, ckpt_dir, is_trainable=is_trainable)
    else:
        kwargs = {"attn_implementation": attn_implementation}
        if dtype is not None:
            kwargs["dtype"] = dtype
        if device_map is not None:
            kwargs["device_map"] = device_map
        try:
            model = AutoModelForCausalLM.from_pretrained(ckpt_dir, **kwargs)
        except TypeError:
            if "dtype" not in kwargs:
                raise
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(ckpt_dir, **kwargs)
        if base_model is not None and device_map is None:
            model = model.to(kv._device(base_model))

    dev = kv._device(model)
    res_proj = kv.load_res_proj(ckpt_dir, device=dev, dtype=torch.float32)
    return model, res_proj, meta


def _vram_gib() -> float:
    return float(torch.cuda.memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0


def _append_jsonl(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _stage_micro_list(examples: list[dict], n_micro: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    while len(out) < n_micro:
        pool = list(examples)
        rng.shuffle(pool)
        out.extend(pool)
    return out[:n_micro]


def _make_stage_optimizer_and_scheduler(
    trainable_params: list[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    total_opt_steps: int,
    warmup_ratio: float = 0.05,
    use_8bit_adam: str | bool = "auto",
    is_full_ft: bool = False,
):
    want_8bit = False
    if use_8bit_adam is True:
        want_8bit = True
    elif use_8bit_adam == "auto" and is_full_ft and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
        if vram_gb < 20.0:
            want_8bit = True

    optimizer = None
    if want_8bit:
        try:
            import bitsandbytes as bnb  # type: ignore

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=weight_decay)
            print("[optimizer] using bitsandbytes AdamW8bit (low-VRAM guard)", flush=True)
        except Exception:
            optimizer = None

    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_opt_steps = max(1, int(total_opt_steps))
    warmup_steps = int(round(float(warmup_ratio) * total_opt_steps))
    if warmup_ratio > 0.0 and total_opt_steps >= 4 and warmup_steps == 0:
        warmup_steps = 1

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_opt_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def _resolve_micro_batch_size(micro_batch_size: int | str, grad_accum: int, dev: torch.device) -> int:
    """Choose micro-batch size cleanly by GPU VRAM (never exceeds grad_accum; CPU stays 1)."""
    cap = max(1, int(grad_accum))
    if isinstance(micro_batch_size, bool):
        return cap if micro_batch_size else 1
    if isinstance(micro_batch_size, int):
        return max(1, min(int(micro_batch_size), cap))
    s = str(micro_batch_size).strip().lower()
    if s != "auto":
        return max(1, min(int(s), cap))
    if torch.cuda.is_available() and dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
        if vram_gb >= 20.0:
            return min(cap, 8)
        if vram_gb >= 12.0:
            return min(cap, 4)
    return 1


def _group_by_n_latent(ex_stages: list[dict]) -> list[list[dict]]:
    groups: dict[int, list[dict]] = {}
    for ex_s in ex_stages:
        nl = int(ex_s["n_latent"])
        groups.setdefault(nl, []).append(ex_s)
    return list(groups.values())


def _eval_val_losses(
    model,
    tok,
    val_examples: list[dict],
    stage: int,
    c_latent: int,
    *,
    latent_mode: str,
    res_proj,
    loss_mode: str,
    answer_weight: float,
    tau: float,
    max_tokens: int,
    direct_no_cot: bool = False,
    variable_c: bool = False,
    final_all_latent: bool = False,
    fixed_n_latent: int | None = None,
    amp_dtype: torch.dtype | None = None,
    eval_batch_size: int | str = "auto",
) -> dict:
    """Compute validation total, reasoning, and pure-answer CE losses separately (batched on CUDA)."""
    if not val_examples:
        return {
            "val_loss": None,
            "val_loss_reasoning": None,
            "val_loss_answer": None,
            "val_nonfinite": 0,
        }
    was_training = model.training
    res_was_training = res_proj.training if res_proj is not None else False
    model.eval()
    if res_proj is not None:
        res_proj.eval()

    dev = kv._device(model)
    use_amp = amp_dtype in (torch.float16, torch.bfloat16) and torch.cuda.is_available() and dev.type == "cuda"
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if use_amp else contextlib.nullcontext
    bs = _resolve_micro_batch_size(eval_batch_size, 8, dev)

    tot_sum = 0.0
    tot_n = 0
    rea_sum = 0.0
    rea_n = 0
    ans_sum = 0.0
    ans_n = 0
    nonfinite = 0
    E = kv._embed_weight(model)
    rms_e = kv._embed_rms(E) if latent_mode in ("rms_match", "res_proj") else None

    formatted = [
        latent_data.format_stage_example(
            ex,
            stage=stage,
            c_latent=c_latent,
            direct_no_cot=direct_no_cot,
            variable_c=variable_c,
            final_all_latent=final_all_latent,
            fixed_n_latent=fixed_n_latent,
        )
        for ex in val_examples
    ]

    try:
        with torch.no_grad():
            for grp in _group_by_n_latent(formatted):
                pos = 0
                while pos < len(grp):
                    cur_bs = min(bs, len(grp) - pos)
                    sub = grp[pos : pos + cur_bs]
                    try:
                        with amp_ctx():
                            loss_sum, m_list, _ = coconut_loss_batch(
                                model,
                                tok,
                                sub,
                                latent_mode=latent_mode,
                                res_proj=res_proj,
                                rms_e=rms_e,
                                loss_mode=loss_mode,
                                answer_weight=answer_weight,
                                tau=tau,
                                max_tokens=max_tokens,
                                skip_overlong=False,
                            )
                        del loss_sum
                        for m in m_list:
                            if not m["valid"]:
                                nonfinite += 1
                            else:
                                tot_sum += m["loss_total"]
                                tot_n += 1
                                if m["loss_reasoning"] is not None and math.isfinite(m["loss_reasoning"]):
                                    rea_sum += m["loss_reasoning"]
                                    rea_n += 1
                                if m["loss_answer"] is not None and math.isfinite(m["loss_answer"]):
                                    ans_sum += m["loss_answer"]
                                    ans_n += 1
                        pos += cur_bs
                    except torch.cuda.OutOfMemoryError:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if cur_bs > 1:
                            bs = max(1, cur_bs // 2)
                        else:
                            nonfinite += 1
                            pos += 1
    finally:
        if was_training:
            model.train()
        if res_proj is not None and res_was_training:
            res_proj.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "val_loss": (tot_sum / tot_n) if tot_n else float("nan"),
        "val_loss_reasoning": (rea_sum / rea_n) if rea_n else None,
        "val_loss_answer": (ans_sum / ans_n) if ans_n else None,
        "val_nonfinite": nonfinite,
    }


def _parse_answer(reply: str) -> tuple[str, bool]:
    found = _ANSWER_RE.findall(reply)
    return (found[-1].strip(), True) if found else (reply.strip(), False)


def _norm_answer(ans: str) -> str:
    s = ans.strip()
    if s.startswith("$"):
        s = s[1:].strip()
    s = s.replace(",", "").rstrip(".")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*(?:%|[a-zA-Z]+(?:\s+[a-zA-Z]+)?)$", s)
    if m:
        s = m.group(1)
    return s


def _answers_match(pred: str, gold: str, *, parsed: bool = True) -> bool:
    """Compare predicted answer against gold with unit stripping and no lucky paragraph matches.

    When `parsed=False` (no `ANSWER:` line was found in the model's reply), only a short,
    single-number standalone reply (<= 32 chars, 1 number) is accepted — a capped multi-step
    CoT paragraph containing the gold number somewhere inside it is strictly rejected.
    """
    raw = pred.strip()
    if not raw:
        return False
    p = _norm_answer(raw)
    g = _norm_answer(gold)
    if p == g:
        return True
    try:
        g_val = float(g)
    except ValueError:
        return False
    if not math.isfinite(g_val):
        return False

    # Try exact numeric match on normalized single-value string first
    try:
        p_val = float(p)
        if math.isfinite(p_val):
            return abs(p_val - g_val) <= 1e-6
    except ValueError:
        pass

    # If unparsed (no ANSWER: line), reject multi-number / long rambling replies!
    nums = _NUM_RE.findall(raw)
    if not nums:
        return False
    if not parsed:
        if len(raw) > 32 or len(nums) != 1:
            return False
    elif len(nums) > 1:
        # Even after ANSWER:, require a single unambiguous value (not an equation/paragraph)
        return False
    try:
        p_val = float(nums[0].replace(",", ""))
    except ValueError:
        return False
    return math.isfinite(p_val) and abs(p_val - g_val) <= 1e-6


@torch.no_grad()
def _decode_checked(model, mem, ids, max_new: int, stop_ids: list[int]) -> tuple[list[int], kv.Memory, int]:
    """Greedy decode matching kv.decode(temperature=0.0) while counting non-finite logits."""
    stop = set(int(s) for s in stop_ids)
    mem, lg, _ = kv.run(model, ids, mem)
    out: list[int] = []
    nonfinite = 0
    for _ in range(max_new):
        if not torch.isfinite(lg[0]).all():
            nonfinite += 1
            break
        tok_id = int(lg[0].argmax())
        if tok_id in stop:
            break
        out.append(tok_id)
        mem, lg, _ = kv.run(model, torch.tensor([[tok_id]]), mem, inplace=True)
    return out, mem, nonfinite


def eval_gsm8k_latent(
    model,
    tok,
    val_examples: list[dict],
    n_latent: int = 12,
    tau: float = 1.0,
    max_new: int = 512,
    disable_adapter: bool = False,
    *,
    latent_mode: str = "rms_match",
    res_proj=None,
    mode_type: str = "latent",
    ablate: str = "none",
    ablate_seed: int = 0,
    donor_latents: list[list[torch.Tensor]] | None = None,
    capture_latents: bool = False,
    prefill_answer_prefix: bool = False,
    close_think_before_decode: bool = True,
    amp_dtype: torch.dtype | None = None,
    verbose: bool = True,
) -> dict:
    """Evaluate exact-match on ANSWER: across latent, no_cot_direct, or text_cot modes.

    Supports eval-time latent ablations:
      - `ablate="none"`       : normal continuous latent rollout
      - `ablate="zero"`       : zeroed latent vectors (same slots)
      - `ablate="shuffle"`    : channel-permuted latent vectors (same norm)
      - `ablate="cross_item"` : in-distribution latent vectors taken from a DIFFERENT
        question (`(i + 1) % N`) — proves problem-specific latent computation!
    """
    if mode_type not in VALID_EVAL_MODE_TYPES:
        raise ValueError(f"unknown mode_type={mode_type!r}; expected one of {VALID_EVAL_MODE_TYPES}")
    if ablate not in VALID_ABLATE_MODES:
        raise ValueError(f"unknown ablate={ablate!r}; expected one of {VALID_ABLATE_MODES}")
    if mode_type == "latent" and n_latent > 0 and latent_mode not in VALID_LATENT_MODES and latent_mode != "wa":
        raise ValueError(f"unknown latent_mode={latent_mode!r}")

    dev = kv._device(model)
    use_amp = amp_dtype in (torch.float16, torch.bfloat16) and torch.cuda.is_available() and dev.type == "cuda"
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if use_amp else contextlib.nullcontext

    # For cross_item ablation without pre-supplied donor_latents, capture real latents first.
    eff_donors = donor_latents
    if ablate == "cross_item" and mode_type == "latent" and n_latent > 0 and eff_donors is None:
        cap_res = eval_gsm8k_latent(
            model,
            tok,
            val_examples,
            n_latent=n_latent,
            tau=tau,
            max_new=1,
            disable_adapter=disable_adapter,
            latent_mode=latent_mode,
            res_proj=res_proj,
            mode_type="latent",
            ablate="none",
            capture_latents=True,
            amp_dtype=amp_dtype,
            verbose=False,
        )
        eff_donors = cap_res.get("captured_latents")

    stop_ids = [
        t
        for t in (
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
        )
        if t is not None
    ]
    close_str = "\n</think>\n\nANSWER: " if prefill_answer_prefix else "\n</think>\n\n"
    close_ids = torch.tensor(
        [tok.encode(close_str, add_special_tokens=False)], dtype=torch.long, device=dev
    )

    was_training = model.training
    res_was_training = res_proj.training if res_proj is not None else False
    model.eval()
    if res_proj is not None:
        res_proj.eval()

    correct = 0
    nonfinite_items = 0
    rows = []
    captured_all: list[list[torch.Tensor]] = []
    t0 = time.perf_counter()
    adapter_ctx = (
        model.disable_adapter()
        if (disable_adapter and hasattr(model, "disable_adapter"))
        else contextlib.nullcontext()
    )

    try:
        with adapter_ctx, torch.no_grad():
            n_items = len(val_examples)
            for idx0, ex in enumerate(val_examples):
                i = idx0 + 1
                item_t0 = time.perf_counter()
                stats = None
                with amp_ctx():
                    if mode_type == "latent" and n_latent > 0:
                        prefix = (
                            f"<|im_start|>user\n{ex['question']}{latent_data.FINISH}<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n"
                        )
                        prefix_ids = torch.tensor(
                            [tok.encode(prefix, add_special_tokens=False)],
                            dtype=torch.long,
                            device=dev,
                        )
                        mem, _, _, last_h = kv.run_with_hidden(model, prefix_ids, logits=None)

                        override = None
                        inner_ablate = ablate
                        if ablate == "cross_item":
                            inner_ablate = "none"
                            if eff_donors is not None and len(eff_donors) >= 2:
                                donor_idx = (idx0 + 1) % len(eff_donors)
                                override = eff_donors[donor_idx]
                            else:
                                inner_ablate = "shuffle"

                        mem, stats = kv.think_latent(
                            model,
                            mem,
                            last_h,
                            steps=n_latent,
                            mode=latent_mode,
                            res_proj=res_proj,
                            inplace=True,
                            tau=tau,
                            ablate=inner_ablate,
                            ablate_seed=ablate_seed + i * 1009,
                            override_latents=override,
                            capture_latents=capture_latents,
                        )
                        if capture_latents:
                            captured_all.append(stats.pop("captured_latents", []))

                        if close_think_before_decode:
                            out_ids, mem, dec_nf = _decode_checked(
                                model, mem, close_ids, max_new=max_new, stop_ids=stop_ids
                            )
                            fwd_passes = 1 + int(stats["steps_executed"]) + 1 + len(out_ids)
                        else:
                            # Intermediate stage: remaining reasoning sits inside <think> before </think>
                            nl_ids = torch.tensor(
                                [tok.encode("\n", add_special_tokens=False)], dtype=torch.long, device=dev
                            )
                            out_ids, mem, dec_nf = _decode_checked(
                                model, mem, nl_ids, max_new=max_new, stop_ids=stop_ids
                            )
                            fwd_passes = 1 + int(stats["steps_executed"]) + 1 + len(out_ids)

                        nf_count = int(stats.get("nonfinite_logits", 0)) + dec_nf
                        if not stats.get("finite", True):
                            nf_count = max(nf_count, 1)
                    elif mode_type == "text_cot":
                        prompt = (
                            f"<|im_start|>user\n{ex['question']}{latent_data.FINISH}<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n"
                        )
                        prompt_ids = torch.tensor(
                            [tok.encode(prompt, add_special_tokens=False)],
                            dtype=torch.long,
                            device=dev,
                        )
                        out_ids, mem, dec_nf = _decode_checked(
                            model, None, prompt_ids, max_new=max_new, stop_ids=stop_ids
                        )
                        fwd_passes = 1 + len(out_ids)
                        nf_count = dec_nf
                    else:
                        prompt = (
                            f"<|im_start|>user\n{ex['question']}{latent_data.FINISH}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n{close_str}"
                        )
                        prompt_ids = torch.tensor(
                            [tok.encode(prompt, add_special_tokens=False)],
                            dtype=torch.long,
                            device=dev,
                        )
                        out_ids, mem, dec_nf = _decode_checked(
                            model, None, prompt_ids, max_new=max_new, stop_ids=stop_ids
                        )
                        fwd_passes = 1 + len(out_ids)
                        nf_count = dec_nf

                item_secs = time.perf_counter() - item_t0
                raw_dec = tok.decode(out_ids, skip_special_tokens=True)
                prefilled = (
                    prefill_answer_prefix
                    and mode_type != "text_cot"
                    and (mode_type == "no_cot_direct" or close_think_before_decode)
                )
                reply = f"ANSWER: {raw_dec}" if prefilled else raw_dec
                pred, parsed = _parse_answer(reply)
                match = _answers_match(pred, ex["answer"], parsed=parsed)
                if match:
                    correct += 1
                if nf_count > 0:
                    nonfinite_items += 1

                rows.append(
                    {
                        "id": ex["id"],
                        "gold": ex["answer"],
                        "pred": pred,
                        "raw_reply": reply,
                        "parsed": parsed,
                        "correct": match,
                        "slots": int(mem.slots),
                        "forward_passes": int(fwd_passes),
                        "seconds": round(item_secs, 4),
                        "h_norm_min": stats["h_norm_min"] if stats else 0.0,
                        "h_norm_max": stats["h_norm_max"] if stats else 0.0,
                        "e_norm_min": stats["e_norm_min"] if stats else 0.0,
                        "e_norm_mean": stats["e_norm_mean"] if stats else 0.0,
                        "e_norm_max": stats["e_norm_max"] if stats else 0.0,
                        "nonfinite_logits": nf_count,
                        "stats": stats,
                    }
                )
                del mem
                if i % 25 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if verbose and (i % 10 == 0 or i == n_items):
                    acc = correct / i
                    elapsed = time.perf_counter() - t0
                    tag = mode_type if mode_type != "latent" else f"{latent_mode}:n={n_latent}"
                    if ablate != "none":
                        tag += f":ablate={ablate}"
                    print(
                        f"[eval {tag} | {i}/{n_items}] "
                        f"acc={correct}/{i} ({acc:.1%}) elapsed={elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        if was_training:
            model.train()
        if res_proj is not None and res_was_training:
            res_proj.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n = len(val_examples)
    mean_slots = (sum(r["slots"] for r in rows) / n) if n else 0.0
    mean_fwd = (sum(r["forward_passes"] for r in rows) / n) if n else 0.0
    mean_secs = (sum(r["seconds"] for r in rows) / n) if n else 0.0
    h_mins = [r["h_norm_min"] for r in rows if r["h_norm_min"] > 0]
    h_maxs = [r["h_norm_max"] for r in rows if r["h_norm_max"] > 0]
    e_means = [r["e_norm_mean"] for r in rows if r["e_norm_mean"] > 0]

    out_dict = {
        "n": n,
        "correct": correct,
        "accuracy": (correct / n) if n else 0.0,
        "n_latent": int(n_latent),
        "latent_mode": latent_mode,
        "mode_type": mode_type,
        "ablate": ablate,
        "dtype": _model_dtype_str(model),
        "mean_slots": round(mean_slots, 2),
        "mean_forward_passes": round(mean_fwd, 2),
        "mean_seconds": round(mean_secs, 4),
        "h_norm_min": min(h_mins) if h_mins else 0.0,
        "h_norm_max": max(h_maxs) if h_maxs else 0.0,
        "e_norm_mean": (sum(e_means) / len(e_means)) if e_means else 0.0,
        "nonfinite_items": nonfinite_items,
        "results": rows,
    }
    if capture_latents:
        out_dict["captured_latents"] = captured_all
    return out_dict


def _validate_trainable_dtypes(trainable_params: list[torch.nn.Parameter], lr: float, *, allow_low_precision: bool = False):
    """Fail fast before wasting GPU time on fp16 AdamW NaN or bf16 rounding stagnation."""
    fp16_params = [p for p in trainable_params if p.dtype == torch.float16]
    if fp16_params:
        raise ValueError(
            f"Found {len(fp16_params)} trainable fp16 parameter(s)! AdamW second moments underflow "
            "to 0 in fp16 and produce NaNs on step 1. Keep trainable parameters in fp32 and use "
            "amp_dtype=torch.float16 with GradScaler."
        )
    if not allow_low_precision:
        bf16_params = [p for p in trainable_params if p.dtype == torch.bfloat16]
        if bf16_params and lr < 1e-3:
            raise ValueError(
                f"Found {len(bf16_params)} trainable bf16 parameter(s) at lr={lr:g}! "
                "bf16 has 7 mantissa bits (ULP=7.8e-3 at 1.0), so small AdamW steps round to 0 "
                "on norm weights and ~70% of linear weights. Load master weights in fp32 and pass "
                "amp_dtype=torch.bfloat16 instead."
            )


def _train_config_fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def train_curriculum(
    model,
    tok,
    train_examples: list[dict],
    val_examples: list[dict],
    out_dir: str,
    *,
    stages=(0, 1, 2, 3, 4),
    c_latent: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    grad_accum: int = 8,
    micro_batch_size: int | str = "auto",
    tau: float = 1.0,
    max_tokens: int = 512,
    epochs_per_stage=None,
    log_every: int = 25,
    replay_prob: float = 0.20,
    latent_mode: str = "rms_match",
    res_proj=None,
    res_proj_bottleneck: int | None = None,
    loss_mode: str = "mask_format",
    answer_weight: float = 4.0,
    reset_optimizer_each_stage: bool = True,
    warmup_ratio: float = 0.05,
    direct_no_cot: bool = False,
    variable_c: bool = False,
    final_stage_fixed_latent: bool = True,
    eval_each_stage: bool = True,
    eval_intermediate_em: bool = False,
    eval_max_new: int = 256,
    eval_val_limit: int | None = None,
    check_step0_grad: bool = True,
    amp_dtype: torch.dtype | None = None,
    use_8bit_adam: str | bool = "auto",
    save_intermediate_stages: bool = True,
    resume_stages: bool = True,
    max_consecutive_nonfinite: int = 10,
    max_oom_skips_per_stage: int = 25,
    allow_low_precision_weights: bool = False,
    seed: int = 42,
) -> dict:
    """Train Full FT or LoRA with Coconut curriculum across stages."""
    if not train_examples:
        raise ValueError("train_examples must be non-empty")
    if latent_mode not in VALID_LATENT_MODES:
        raise ValueError(f"unknown latent_mode={latent_mode!r}")
    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(f"unknown loss_mode={loss_mode!r}")

    stages = tuple(int(s) for s in stages)
    if not stages:
        raise ValueError("stages must be non-empty")
    if epochs_per_stage is None:
        epochs_per_stage = tuple(1.0 for _ in stages)
    else:
        epochs_per_stage = tuple(float(ep) for ep in epochs_per_stage)
    if len(epochs_per_stage) != len(stages):
        raise ValueError(
            f"epochs_per_stage length ({len(epochs_per_stage)}) must match stages ({len(stages)})"
        )

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.jsonl")

    dev = kv._device(model)
    if latent_mode == "res_proj" and res_proj is None and not direct_no_cot:
        hidden_size = int(model.config.hidden_size)
        res_proj = kv.LatentResProj(hidden_size=hidden_size, bottleneck=res_proj_bottleneck).to(
            device=dev, dtype=torch.float32
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if res_proj is not None:
        trainable_params.extend(p for p in res_proj.parameters() if p.requires_grad)
    if not trainable_params:
        raise ValueError("no trainable parameters found on model")

    _validate_trainable_dtypes(trainable_params, lr, allow_low_precision=allow_low_precision_weights)

    is_peft = isinstance(model, PeftModel)
    use_cuda_amp = (
        amp_dtype in (torch.float16, torch.bfloat16)
        and torch.cuda.is_available()
        and dev.type == "cuda"
    )
    use_grad_scaler = (
        use_cuda_amp
        and amp_dtype == torch.float16
        and all(p.dtype == torch.float32 for p in trainable_params)
    )
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    stage_micro_counts = [
        max(1, int(round(len(train_examples) * float(ep)))) for ep in epochs_per_stage
    ]
    stage_opt_counts = [math.ceil(n / max(1, grad_accum)) for n in stage_micro_counts]

    cfg_fp = _train_config_fingerprint({
        "stages": list(stages),
        "epochs_per_stage": list(epochs_per_stage),
        "c_latent": c_latent,
        "lr": lr,
        "grad_accum": grad_accum,
        "latent_mode": latent_mode,
        "loss_mode": loss_mode,
        "answer_weight": answer_weight,
        "direct_no_cot": direct_no_cot,
        "final_stage_fixed_latent": final_stage_fixed_latent,
        "train_mode": "lora" if is_peft else "full",
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "seed": seed,
    })

    # Per-stage crash-safe resume (if a Colab/Kaggle session disconnected mid-arm)
    resume_dir = os.path.join(out_dir, "resume_latest")
    resume_state_path = os.path.join(out_dir, "resume_state.json")
    start_stage_idx = 0
    best_em = -1.0
    best_ans_loss = float("inf")
    best_val_loss = None
    best_stage = None
    best_epoch = None
    stage_summaries = []
    global_opt_step = 0
    skipped_overlong = 0
    skipped_oom = 0
    skipped_nonfinite = 0
    total_nonfinite_logits = 0
    optimizer_resets = 0

    if resume_stages and os.path.isfile(resume_state_path) and os.path.isdir(resume_dir):
        with open(resume_state_path, encoding="utf-8") as f:
            rstate = json.load(f)
        if rstate.get("config_fingerprint") != cfg_fp:
            raise RuntimeError(
                f"{out_dir} has a partial resume checkpoint from a DIFFERENT config; "
                "use a fresh out_dir or delete resume_state.json."
            )
        completed_idx = int(rstate["completed_stage_idx"])
        if completed_idx + 1 < len(stages):
            print(f"[resume] loading weights from {resume_dir} (continuing at stage index {completed_idx + 1})", flush=True)
            if is_peft:
                # Reload LoRA weights + norms in-place via PEFT API (maps adapter keys to .default.)
                from peft import set_peft_model_state_dict as _set_peft_sd
                from safetensors.torch import load_file as _load_sf
                sf_path = os.path.join(resume_dir, "adapter_model.safetensors")
                bin_path = os.path.join(resume_dir, "adapter_model.bin")
                if os.path.isfile(sf_path):
                    sd = _load_sf(sf_path, device="cpu")
                    _set_peft_sd(model, sd)
                elif os.path.isfile(bin_path):
                    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
                    _set_peft_sd(model, sd)
                extra_path = os.path.join(resume_dir, "extra_trainable.pt")
                if os.path.isfile(extra_path):
                    extra_sd = torch.load(extra_path, map_location="cpu", weights_only=True)
                    named = dict(model.named_parameters())
                    with torch.no_grad():
                        for k_name, t_val in extra_sd.items():
                            if k_name in named:
                                named[k_name].copy_(t_val.to(device=named[k_name].device, dtype=named[k_name].dtype))
            else:
                reloaded, _, _ = load_latent_checkpoint(resume_dir, dtype=next(model.parameters()).dtype)
                model.load_state_dict(reloaded.state_dict())
                del reloaded
                gc.collect()
            loaded_rp = kv.load_res_proj(resume_dir, device=dev, dtype=torch.float32)
            if res_proj is not None and loaded_rp is not None:
                res_proj.load_state_dict(loaded_rp.state_dict())
            start_stage_idx = completed_idx + 1
            _raw_best_em = rstate.get("best_em")
            best_em = -1.0 if _raw_best_em is None else float(_raw_best_em)
            _raw_best_ans = rstate.get("best_ans_loss")
            best_ans_loss = float("inf") if _raw_best_ans is None else float(_raw_best_ans)
            best_val_loss = rstate.get("best_val_loss")
            best_stage = rstate.get("best_stage")
            best_epoch = rstate.get("best_epoch")
            stage_summaries = list(rstate.get("stage_summaries", []))
            global_opt_step = int(rstate.get("global_opt_step", 0))
            skipped_overlong = int(rstate.get("skipped_overlong", 0))
            skipped_oom = int(rstate.get("skipped_oom", 0))
            skipped_nonfinite = int(rstate.get("skipped_nonfinite", 0))
            total_nonfinite_logits = int(rstate.get("total_nonfinite_logits", 0))
            optimizer_resets = int(rstate.get("optimizer_resets", 0))
    else:
        if os.path.exists(log_path):
            os.remove(log_path)

    optimizer = scheduler = None
    if not reset_optimizer_each_stage:
        optimizer, scheduler = _make_stage_optimizer_and_scheduler(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
            total_opt_steps=max(1, sum(stage_opt_counts)),
            warmup_ratio=warmup_ratio,
            use_8bit_adam=use_8bit_adam,
            is_full_ft=not is_peft,
        )

    val_for_eval = (
        val_examples[:eval_val_limit]
        if (eval_val_limit is not None and len(val_examples) > eval_val_limit)
        else val_examples
    )

    t_start = time.perf_counter()
    dtype_str = _model_dtype_str(model)
    active_micro_batch = _resolve_micro_batch_size(micro_batch_size, grad_accum, dev)
    if active_micro_batch > 1:
        print(
            f"[train_curriculum] micro_batch_size={active_micro_batch} (effective batch={grad_accum})",
            flush=True,
        )

    def _amp_ctx():
        if use_cuda_amp:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return contextlib.nullcontext()

    def _run_stage_eval(cur_stage: int, cur_epoch: int, *, is_final_stage: bool) -> dict:
        use_fixed_final = is_final_stage and final_stage_fixed_latent and (cur_stage > 0) and (not direct_no_cot)
        fixed_n = (cur_stage * c_latent) if use_fixed_final else None
        val_losses = _eval_val_losses(
            model,
            tok,
            val_examples,
            cur_stage,
            c_latent,
            latent_mode=latent_mode,
            res_proj=res_proj,
            loss_mode=loss_mode,
            answer_weight=answer_weight,
            tau=tau,
            max_tokens=max_tokens,
            direct_no_cot=direct_no_cot,
            variable_c=variable_c,
            final_all_latent=use_fixed_final,
            fixed_n_latent=fixed_n,
            amp_dtype=amp_dtype,
        )
        em = None
        em_correct = None
        em_n = 0
        eval_mode_type = "no_cot_direct" if direct_no_cot else ("text_cot" if cur_stage == 0 else "latent")
        eval_n_lat = 0 if (direct_no_cot or cur_stage == 0) else (cur_stage * c_latent)
        if eval_each_stage and val_for_eval and (is_final_stage or eval_intermediate_em):
            # Intermediate latent stages (1..3) still write remaining text inside <think>,
            # so only close </think> before decoding on the final stage (or direct_no_cot).
            close_before = direct_no_cot or is_final_stage
            ev = eval_gsm8k_latent(
                model,
                tok,
                val_for_eval,
                n_latent=eval_n_lat,
                tau=tau,
                max_new=eval_max_new,
                latent_mode=latent_mode,
                res_proj=res_proj,
                mode_type=eval_mode_type,
                prefill_answer_prefix=(
                    loss_mode in ("mask_format", "upweight_ans")
                    and (direct_no_cot or (is_final_stage and eval_mode_type == "latent"))
                ),
                close_think_before_decode=close_before,
                amp_dtype=amp_dtype,
                verbose=False,
            )
            em = float(ev["accuracy"])
            em_correct = int(ev["correct"])
            em_n = int(ev["n"])
        return {
            **val_losses,
            "val_exact_match": em,
            "val_correct": em_correct,
            "val_n": em_n,
            "eval_mode_type": eval_mode_type,
            "eval_n_latent": eval_n_lat,
            "stage": cur_stage,
            "epoch": cur_epoch,
            "is_final_stage": is_final_stage,
        }

    for idx, (s, ep_total, n_micro, n_opt) in enumerate(
        zip(stages, epochs_per_stage, stage_micro_counts, stage_opt_counts)
    ):
        if idx < start_stage_idx:
            continue
        is_final_stage = idx == len(stages) - 1
        use_fixed_final = is_final_stage and final_stage_fixed_latent and (s > 0) and (not direct_no_cot)
        fixed_n = (s * c_latent) if use_fixed_final else None

        if reset_optimizer_each_stage:
            if optimizer is not None:
                del optimizer, scheduler
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            optimizer, scheduler = _make_stage_optimizer_and_scheduler(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                total_opt_steps=n_opt,
                warmup_ratio=warmup_ratio,
                use_8bit_adam=use_8bit_adam,
                is_full_ft=not is_peft,
            )
            optimizer_resets += 1

        step0_grad_info = None
        if check_step0_grad and s > 0 and not direct_no_cot:
            probe_ex = latent_data.format_stage_example(
                train_examples[0],
                stage=s,
                c_latent=c_latent,
                variable_c=variable_c,
                final_all_latent=use_fixed_final,
                fixed_n_latent=fixed_n,
            )
            if probe_ex["n_latent"] >= 1:
                step0_grad_info = check_first_latent_step_grad(
                    model,
                    tok,
                    probe_ex,
                    latent_mode=latent_mode,
                    res_proj=res_proj,
                    loss_mode=loss_mode,
                    answer_weight=answer_weight,
                    tau=tau,
                    max_tokens=max_tokens,
                    amp_dtype=amp_dtype,
                )

        model.train()
        if res_proj is not None:
            res_proj.train()
        optimizer.zero_grad(set_to_none=True)

        n_full_epochs = max(1, int(math.ceil(ep_total))) if is_final_stage and ep_total > 1.0 else 1
        epoch_micro_slices = []
        if n_full_epochs == 1:
            epoch_micro_slices.append((1, _stage_micro_list(train_examples, n_micro, seed=seed + int(s))))
        else:
            rem = n_micro
            per_ep = max(1, len(train_examples))
            for ep_i in range(1, n_full_epochs + 1):
                take = min(per_ep, rem) if ep_i < n_full_epochs else max(1, rem)
                if take <= 0:
                    break
                epoch_micro_slices.append(
                    (ep_i, _stage_micro_list(train_examples, take, seed=seed + int(s) * 100 + ep_i))
                )
                rem -= take

        stage_opt_done = 0
        stage_oom_skips = 0
        consecutive_nonfinite = 0
        train_loss_sum = 0.0
        train_loss_count = 0
        train_rea_sum = 0.0
        train_rea_count = 0
        train_ans_sum = 0.0
        train_ans_count = 0
        stage_h_mins, stage_h_maxs, stage_e_mins, stage_e_maxs = [], [], [], []
        last_eval_res = None

        for ep_i, ep_items in epoch_micro_slices:
            ep_n_opt = math.ceil(len(ep_items) / max(1, grad_accum))
            stage_rng = random.Random(1000 + seed + int(s) * 31 + ep_i)

            for ep_opt_idx in range(ep_n_opt):
                chunk = ep_items[ep_opt_idx * grad_accum : (ep_opt_idx + 1) * grad_accum]
                k_len = len(chunk)

                E = kv._embed_weight(model)
                step_rms_e = (
                    kv._embed_rms(E)
                    if (latent_mode in ("rms_match", "res_proj") and not direct_no_cot)
                    else None
                )

                # Format all items in the chunk deterministically before grouping by n_latent
                chunk_formatted: list[dict] = []
                for ex in chunk:
                    is_replay = (
                        not direct_no_cot
                        and s > 0
                        and replay_prob > 0.0
                        and stage_rng.random() < replay_prob
                    )
                    if is_replay:
                        ex_s = stage_rng.randint(0, s - 1)
                        ex_final_all = False
                        ex_fixed_n = None
                    else:
                        ex_s = s
                        ex_final_all = use_fixed_final
                        ex_fixed_n = fixed_n

                    chunk_formatted.append(
                        latent_data.format_stage_example(
                            ex,
                            stage=ex_s,
                            c_latent=c_latent,
                            direct_no_cot=direct_no_cot,
                            variable_c=variable_c,
                            final_all_latent=ex_final_all,
                            fixed_n_latent=ex_fixed_n,
                        )
                    )

                grouped_chunks = (
                    _group_by_n_latent(chunk_formatted)
                    if active_micro_batch > 1
                    else [[ex_f] for ex_f in chunk_formatted]
                )

                while True:
                    chunk_loss_sum = 0.0
                    chunk_rea_sum = 0.0
                    chunk_rea_n = 0
                    chunk_ans_sum = 0.0
                    chunk_ans_n = 0
                    chunk_h_mins, chunk_h_maxs, chunk_e_mins, chunk_e_maxs = [], [], [], []
                    chunk_overlong = 0
                    chunk_nonfinite = 0
                    chunk_nf_logits = 0
                    valid_micro = 0
                    retry_smaller = False

                    for grp in grouped_chunks:
                        g_pos = 0
                        while g_pos < len(grp):
                            cur_bs = min(active_micro_batch, len(grp) - g_pos)
                            sub = grp[g_pos : g_pos + cur_bs]
                            try:
                                with _amp_ctx():
                                    loss_sum, m_list, n_ov = coconut_loss_batch(
                                        model,
                                        tok,
                                        sub,
                                        latent_mode=latent_mode,
                                        res_proj=res_proj,
                                        rms_e=step_rms_e,
                                        loss_mode=loss_mode,
                                        answer_weight=answer_weight,
                                        tau=tau,
                                        max_tokens=max_tokens,
                                        skip_overlong=True,
                                    )
                                chunk_overlong += n_ov
                                for m in m_list:
                                    chunk_nf_logits += int(m["nonfinite_logits"])
                                    if not m["valid"]:
                                        chunk_nonfinite += 1
                                        print(
                                            f"[stage {s} | step {stage_opt_done + 1}] WARNING: non-finite loss/logits "
                                            f"(nonfinite_logits={m['nonfinite_logits']}, total skipped_nonfinite={skipped_nonfinite + chunk_nonfinite})",
                                            flush=True,
                                        )
                                        continue
                                    chunk_loss_sum += m["loss_total"]
                                    if m["loss_reasoning"] is not None and math.isfinite(m["loss_reasoning"]):
                                        chunk_rea_sum += m["loss_reasoning"]
                                        chunk_rea_n += 1
                                    if m["loss_answer"] is not None and math.isfinite(m["loss_answer"]):
                                        chunk_ans_sum += m["loss_answer"]
                                        chunk_ans_n += 1
                                    if m["n_latent"] > 0:
                                        chunk_h_mins.append(m["h_norm_min"])
                                        chunk_h_maxs.append(m["h_norm_max"])
                                        chunk_e_mins.append(m["e_norm_min"])
                                        chunk_e_maxs.append(m["e_norm_max"])
                                    valid_micro += 1

                                if loss_sum is not None:
                                    scaled_loss = loss_sum / float(k_len)
                                    if scaler is not None:
                                        scaler.scale(scaled_loss).backward()
                                    else:
                                        scaled_loss.backward()
                                    del loss_sum, scaled_loss
                                g_pos += cur_bs
                            except torch.cuda.OutOfMemoryError:
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                if active_micro_batch > 1:
                                    prev_bs = active_micro_batch
                                    active_micro_batch = max(1, active_micro_batch // 2)
                                    optimizer.zero_grad(set_to_none=True)
                                    print(
                                        f"[stage {s} | step {stage_opt_done + 1}] WARNING: CUDA OOM at micro_batch={prev_bs} "
                                        f"-> reducing micro_batch_size to {active_micro_batch} and retrying step cleanly",
                                        flush=True,
                                    )
                                    grouped_chunks = (
                                        _group_by_n_latent(chunk_formatted)
                                        if active_micro_batch > 1
                                        else [[ex_f] for ex_f in chunk_formatted]
                                    )
                                    retry_smaller = True
                                    break
                                skipped_oom += 1
                                stage_oom_skips += 1
                                print(
                                    f"[stage {s} | step {stage_opt_done + 1}] WARNING: CUDA OOM on micro-step "
                                    f"(stage_oom={stage_oom_skips}/{max_oom_skips_per_stage}, total={skipped_oom}), clearing cache",
                                    flush=True,
                                )
                                if stage_oom_skips > max_oom_skips_per_stage:
                                    raise RuntimeError(
                                        f"Aborting stage {s}: exceeded max_oom_skips_per_stage={max_oom_skips_per_stage}. "
                                        "Reduce max_tokens or enable 8-bit AdamW."
                                    )
                                g_pos += cur_bs
                        if retry_smaller:
                            break
                    if not retry_smaller:
                        skipped_overlong += chunk_overlong
                        skipped_nonfinite += chunk_nonfinite
                        total_nonfinite_logits += chunk_nf_logits
                        break

                if scaler is not None and valid_micro > 0:
                    scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
                did_step = False
                if valid_micro > 0 and math.isfinite(grad_norm):
                    if scaler is not None:
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        did_step = scaler.get_scale() >= scale_before
                    else:
                        optimizer.step()
                        did_step = True
                    consecutive_nonfinite = 0
                else:
                    if valid_micro > 0:
                        skipped_nonfinite += 1
                        if scaler is not None:
                            # The step is skipped, but the scaler must still
                            # close it: update() lowers the scale after an
                            # overflow, and without it the next unscale_() raises.
                            scaler.update()
                    consecutive_nonfinite += 1
                    print(
                        f"[stage {s} | step {stage_opt_done + 1}] WARNING: skipping optimizer.step "
                        f"(valid={valid_micro}, grad_norm={grad_norm}, consecutive={consecutive_nonfinite})",
                        flush=True,
                    )
                    if consecutive_nonfinite >= max_consecutive_nonfinite:
                        raise RuntimeError(
                            f"Aborting stage {s}: {consecutive_nonfinite} consecutive non-finite/empty optimizer steps! "
                            "Check parameter dtypes and learning rate."
                        )
                if did_step:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                stage_opt_done += 1
                global_opt_step += 1
                mean_chunk_loss = chunk_loss_sum / max(1, valid_micro)
                mean_chunk_rea = (chunk_rea_sum / chunk_rea_n) if chunk_rea_n else None
                mean_chunk_ans = (chunk_ans_sum / chunk_ans_n) if chunk_ans_n else None
                train_loss_sum += chunk_loss_sum
                train_loss_count += valid_micro
                train_rea_sum += chunk_rea_sum
                train_rea_count += chunk_rea_n
                train_ans_sum += chunk_ans_sum
                train_ans_count += chunk_ans_n

                h_min = min(chunk_h_mins) if chunk_h_mins else 0.0
                h_max = max(chunk_h_maxs) if chunk_h_maxs else 0.0
                e_min = min(chunk_e_mins) if chunk_e_mins else 0.0
                e_max = max(chunk_e_maxs) if chunk_e_maxs else 0.0
                if chunk_h_mins:
                    stage_h_mins.append(h_min)
                    stage_h_maxs.append(h_max)
                    stage_e_mins.append(e_min)
                    stage_e_maxs.append(e_max)

                if (
                    stage_opt_done == 1
                    or stage_opt_done % max(1, log_every) == 0
                    or stage_opt_done == n_opt
                ):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elapsed = time.perf_counter() - t_start
                    vram = _vram_gib()
                    rea_str = f"{mean_chunk_rea:.4f}" if mean_chunk_rea is not None else "n/a"
                    ans_str = f"{mean_chunk_ans:.4f}" if mean_chunk_ans is not None else "n/a"
                    print(
                        f"[stage {s} ep {ep_i} | step {stage_opt_done}/{n_opt}] "
                        f"loss={mean_chunk_loss:.4f} (rea={rea_str}, ans={ans_str}) "
                        f"grad={grad_norm:.4f} h=[{h_min:.2f},{h_max:.2f}] e=[{e_min:.2f},{e_max:.2f}] "
                        f"vram={vram:.2f}GiB elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                    _append_jsonl(
                        log_path,
                        {
                            "type": "step",
                            "stage": s,
                            "epoch": ep_i,
                            "stage_step": stage_opt_done,
                            "stage_total_steps": n_opt,
                            "global_step": global_opt_step,
                            "c_latent": 0 if direct_no_cot else c_latent,
                            "latent_mode": latent_mode,
                            "loss_mode": loss_mode,
                            "dtype": dtype_str,
                            "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
                            "loss": round(mean_chunk_loss, 6),
                            "loss_reasoning": round(mean_chunk_rea, 6) if mean_chunk_rea is not None else None,
                            "loss_answer": round(mean_chunk_ans, 6) if mean_chunk_ans is not None else None,
                            "grad_norm": round(grad_norm, 6) if math.isfinite(grad_norm) else None,
                            "h_norm_min": round(h_min, 4),
                            "h_norm_max": round(h_max, 4),
                            "e_norm_min": round(e_min, 4),
                            "e_norm_max": round(e_max, 4),
                            "skipped_nonfinite": skipped_nonfinite,
                            "skipped_oom": skipped_oom,
                            "skipped_overlong": skipped_overlong,
                            "nonfinite_logits": total_nonfinite_logits,
                            "lr": float(scheduler.get_last_lr()[0]),
                            "vram_gib": round(vram, 4),
                            "elapsed_s": round(elapsed, 2),
                        },
                    )

            if is_final_stage:
                ev_res = _run_stage_eval(s, ep_i, is_final_stage=True)
                last_eval_res = ev_res
                cand_em = ev_res["val_exact_match"]
                cand_ans = ev_res["val_loss_answer"]
                cand_ans_cmp = cand_ans if (cand_ans is not None and math.isfinite(cand_ans)) else float("inf")

                improved = False
                if cand_em is not None:
                    if cand_em > best_em or (cand_em == best_em and cand_ans_cmp <= best_ans_loss):
                        improved = True
                        best_em = cand_em
                        best_ans_loss = cand_ans_cmp
                        best_val_loss = ev_res["val_loss"]
                        best_stage = s
                        best_epoch = ep_i
                elif best_stage is None:
                    improved = True
                    best_val_loss = ev_res["val_loss"]
                    best_stage = s
                    best_epoch = ep_i

                if improved:
                    save_latent_checkpoint(
                        model,
                        os.path.join(out_dir, "best"),
                        res_proj=res_proj,
                        meta={
                            "stage": s,
                            "epoch": ep_i,
                            "latent_mode": latent_mode,
                            "loss_mode": loss_mode,
                            "c_latent": 0 if direct_no_cot else c_latent,
                            "direct_no_cot": direct_no_cot,
                            "final_stage_fixed_latent": final_stage_fixed_latent,
                            "val_exact_match": cand_em,
                            "val_loss_answer": cand_ans,
                        },
                    )
                if len(epoch_micro_slices) > 1:
                    if save_intermediate_stages:
                        ep_ckpt = os.path.join(out_dir, f"stage_{s}_ep{ep_i}")
                        save_latent_checkpoint(
                            model,
                            ep_ckpt,
                            res_proj=res_proj,
                            meta={
                                "stage": s,
                                "epoch": ep_i,
                                "latent_mode": latent_mode,
                                "loss_mode": loss_mode,
                                "c_latent": 0 if direct_no_cot else c_latent,
                                "direct_no_cot": direct_no_cot,
                                "val_exact_match": cand_em,
                            },
                        )
                    _append_jsonl(
                        log_path,
                        {
                            "type": "epoch_eval",
                            "stage": s,
                            "epoch": ep_i,
                            "val_exact_match": cand_em,
                            "val_correct": ev_res["val_correct"],
                            "val_n": ev_res["val_n"],
                            "val_loss": ev_res["val_loss"],
                            "val_loss_reasoning": ev_res["val_loss_reasoning"],
                            "val_loss_answer": ev_res["val_loss_answer"],
                            "is_best": improved,
                            "elapsed_s": round(time.perf_counter() - t_start, 2),
                        },
                    )

        mean_train_loss = train_loss_sum / max(1, train_loss_count)
        mean_train_rea = (train_rea_sum / train_rea_count) if train_rea_count else None
        mean_train_ans = (train_ans_sum / train_ans_count) if train_ans_count else None

        if last_eval_res is None:
            last_eval_res = _run_stage_eval(s, len(epoch_micro_slices), is_final_stage=False)

        stage_dir = os.path.join(out_dir, f"stage_{s}")
        if save_intermediate_stages:
            save_latent_checkpoint(
                model,
                stage_dir,
                res_proj=res_proj,
                meta={
                    "stage": s,
                    "epochs": ep_total,
                    "latent_mode": latent_mode,
                    "loss_mode": loss_mode,
                    "c_latent": 0 if direct_no_cot else c_latent,
                    "direct_no_cot": direct_no_cot,
                    "val_exact_match": last_eval_res["val_exact_match"],
                    "val_loss_answer": last_eval_res["val_loss_answer"],
                },
            )

        elapsed = time.perf_counter() - t_start
        val_str = f"{last_eval_res['val_loss']:.4f}" if last_eval_res["val_loss"] is not None else "n/a"
        ans_v_str = (
            f"{last_eval_res['val_loss_answer']:.4f}"
            if last_eval_res["val_loss_answer"] is not None
            else "n/a"
        )
        em_str = (
            f"{last_eval_res['val_exact_match']:.1%} ({last_eval_res['val_correct']}/{last_eval_res['val_n']})"
            if last_eval_res["val_exact_match"] is not None
            else "n/a"
        )
        s0g = step0_grad_info["step0_e_grad_norm"] if step0_grad_info is not None else None
        is_best_stage = best_stage == s
        saved_str = stage_dir if save_intermediate_stages else "skipped(best_only)"
        print(
            f"[stage {s} done] train_loss={mean_train_loss:.4f} val_loss={val_str} "
            f"val_loss_ans={ans_v_str} val_em={em_str} "
            f"step0_grad={f'{s0g:.4e}' if s0g is not None else 'n/a'} "
            f"best={is_best_stage} saved={saved_str}",
            flush=True,
        )
        stage_row = {
            "type": "stage_end",
            "stage": s,
            "epochs": ep_total,
            "train_loss": round(mean_train_loss, 6),
            "train_loss_reasoning": round(mean_train_rea, 6) if mean_train_rea is not None else None,
            "train_loss_answer": round(mean_train_ans, 6) if mean_train_ans is not None else None,
            "val_loss": round(last_eval_res["val_loss"], 6)
            if (last_eval_res["val_loss"] is not None and math.isfinite(last_eval_res["val_loss"]))
            else None,
            "val_loss_reasoning": round(last_eval_res["val_loss_reasoning"], 6)
            if last_eval_res["val_loss_reasoning"] is not None
            else None,
            "val_loss_answer": round(last_eval_res["val_loss_answer"], 6)
            if last_eval_res["val_loss_answer"] is not None
            else None,
            "val_exact_match": round(last_eval_res["val_exact_match"], 6)
            if last_eval_res["val_exact_match"] is not None
            else None,
            "val_correct": last_eval_res["val_correct"],
            "val_n": last_eval_res["val_n"],
            "eval_mode_type": last_eval_res["eval_mode_type"],
            "eval_n_latent": last_eval_res["eval_n_latent"],
            "step0_e_grad_norm": round(s0g, 8) if (s0g is not None and math.isfinite(s0g)) else None,
            "h_norm_min": round(min(stage_h_mins), 4) if stage_h_mins else 0.0,
            "h_norm_max": round(max(stage_h_maxs), 4) if stage_h_maxs else 0.0,
            "e_norm_min": round(min(stage_e_mins), 4) if stage_e_mins else 0.0,
            "e_norm_max": round(max(stage_e_maxs), 4) if stage_e_maxs else 0.0,
            "is_best": is_best_stage,
            "elapsed_s": round(elapsed, 2),
        }
        _append_jsonl(log_path, stage_row)
        stage_summaries.append(stage_row)

        # Save rolling single-slot stage resume checkpoint (deleted when run completes cleanly)
        if resume_stages and not is_final_stage:
            save_latent_checkpoint(model, resume_dir, res_proj=res_proj, meta={"stage": s})
            with open(resume_state_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "config_fingerprint": cfg_fp,
                        "completed_stage_idx": idx,
                        "best_em": best_em,
                        "best_ans_loss": best_ans_loss if math.isfinite(best_ans_loss) else None,
                        "best_val_loss": best_val_loss,
                        "best_stage": best_stage,
                        "best_epoch": best_epoch,
                        "stage_summaries": stage_summaries,
                        "global_opt_step": global_opt_step,
                        "skipped_overlong": skipped_overlong,
                        "skipped_oom": skipped_oom,
                        "skipped_nonfinite": skipped_nonfinite,
                        "total_nonfinite_logits": total_nonfinite_logits,
                        "optimizer_resets": optimizer_resets,
                    },
                    f,
                    indent=2,
                )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Clean up temporary rolling stage resume checkpoint once all stages finish
    if os.path.isdir(resume_dir):
        shutil.rmtree(resume_dir, ignore_errors=True)
    if os.path.isfile(resume_state_path):
        try:
            os.remove(resume_state_path)
        except OSError:
            pass

    if optimizer is not None:
        del optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    peak_vram = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "stages": list(stages),
        "epochs_per_stage": list(epochs_per_stage),
        "c_latent": 0 if direct_no_cot else c_latent,
        "latent_mode": latent_mode,
        "loss_mode": loss_mode,
        "answer_weight": answer_weight,
        "direct_no_cot": direct_no_cot,
        "variable_c": variable_c,
        "final_stage_fixed_latent": final_stage_fixed_latent,
        "reset_optimizer_each_stage": reset_optimizer_each_stage,
        "optimizer_resets": optimizer_resets,
        "train_mode": "lora" if is_peft else "full",
        "dtype": dtype_str,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
        "lr": lr,
        "grad_accum": grad_accum,
        "tau": tau,
        "max_tokens": max_tokens,
        "replay_prob": replay_prob,
        "skipped_overlong": skipped_overlong,
        "skipped_oom": skipped_oom,
        "skipped_nonfinite": skipped_nonfinite,
        "nonfinite_logits": total_nonfinite_logits,
        "best_selection_metric": "val_exact_match" if best_em >= 0.0 else "final_stage_no_val",
        "best_stage": best_stage,
        "best_epoch": best_epoch,
        "best_val_exact_match": round(best_em, 6) if best_em >= 0.0 else None,
        "best_val_loss": round(best_val_loss, 6)
        if (best_val_loss is not None and math.isfinite(best_val_loss))
        else None,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "peak_vram_gib": round(peak_vram, 4),
        "stage_summaries": stage_summaries,
    }
    with open(os.path.join(out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


class _SmokeTokenizer:
    _SPECIAL = {
        "<|im_end|>": 1,
        "<|endoftext|>": 2,
        "<|im_start|>": 3,
        "<think>": 4,
        "</think>": 5,
    }

    def convert_tokens_to_ids(self, token: str):
        return self._SPECIAL.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        i = 0
        specials = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>")
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._SPECIAL[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(10 + (ord(text[i]) % 246))
                i += 1
        return ids or [10]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv_special = {v: k for k, v in self._SPECIAL.items()}
        chars = []
        for tid in ids:
            tid = int(tid)
            if tid in inv_special:
                if not skip_special_tokens:
                    chars.append(inv_special[tid])
            else:
                chars.append(chr(32 + (tid % 95)))
        return "".join(chars)


def _make_smoke_model(seed: int = 0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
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
    return Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa").to("cpu", torch.float32)


def _run_smoke() -> None:
    tok = _SmokeTokenizer()
    synth = latent_data.make_synthetic_examples(4)
    base_model = _make_smoke_model(seed=0)
    model = attach_latent_lora(base_model, r=4, alpha=8, dropout=0.05, train_norms=True)

    # 0. Strict answer matching checks (unit stripping intact + no lucky paragraph match)
    assert _answers_match("72 dollars", "72", parsed=True) is True
    assert _answers_match("20%", "20", parsed=True) is True
    assert _answers_match("25 books", "20", parsed=True) is False
    assert _answers_match("$60", "60", parsed=True) is True
    assert _answers_match("First take 5 apples then add 10 to get 15", "5", parsed=False) is False

    # 1. stage=0 coconut_loss (loss_mode='standard') matches standard causal LM shifted CE (< 1e-4)
    model.eval()
    ex0 = latent_data.format_stage_example(synth[0], stage=0, c_latent=4)
    with torch.no_grad():
        loss0, m0 = coconut_loss(
            model, tok, ex0, latent_mode="rms_match", loss_mode="standard", max_tokens=512, return_metrics=True
        )
        p_ids = tok.encode(ex0["prefix"], add_special_tokens=False)
        t_ids = tok.encode(ex0["target"], add_special_tokens=False)
        full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long)
        labels = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long)
        std_out = model(
            input_ids=full_ids,
            position_ids=torch.arange(full_ids.shape[1], dtype=torch.long)[None],
        )
        shift_logits = std_out.logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        loss_std = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
        )
    diff0 = abs(float(loss0) - float(loss_std))
    print(f"stage=0 coconut_loss vs shifted CE diff: {diff0:.2e}", flush=True)
    assert diff0 < 1e-4, f"stage=0 loss mismatch: {diff0}"
    assert m0["n_reasoning_tokens"] > 0 and m0["n_format_tokens"] > 0
    assert m0["n_answer_tokens"] == 1 and m0["n_stop_tokens"] == 1 and m0["n_trailing_tokens"] == 1

    # 2. Verify mask_format masks format AND trailing \n, keeps pure answer + stop (<|im_end|>),
    #    and loss_answer reflects ONLY pure answer value tokens (no <|im_end|> or \n dilution!)
    ex_final = latent_data.format_stage_example(
        synth[0], stage=4, c_latent=2, final_all_latent=True, fixed_n_latent=8
    )
    assert ex_final["target_reasoning"] == "" and ex_final["n_latent"] == 8
    t_ids_f, r_end_f, f_end_f, a_end_f, stop_end_f = _tokenize_target_spans(tok, ex_final)
    assert r_end_f == 0 and f_end_f > 0 and a_end_f == f_end_f + 1 and stop_end_f == a_end_f + 1
    with torch.no_grad():
        loss_mf, m_mf = coconut_loss(
            model, tok, ex_final, latent_mode="rms_match", loss_mode="mask_format", return_metrics=True
        )
        loss_ua, m_ua = coconut_loss(
            model, tok, ex_final, latent_mode="rms_match", loss_mode="upweight_ans", answer_weight=4.0, return_metrics=True
        )
    expected_mf = (m_mf["loss_answer"] + m_mf["loss_stop"]) / 2.0
    expected_ua = (4.0 * m_ua["loss_answer"] + 1.0 * m_ua["loss_stop"]) / 5.0
    assert abs(float(loss_mf) - expected_mf) < 1e-5
    assert abs(float(loss_ua) - expected_ua) < 1e-5
    print(
        f"mask_format / upweight_ans verified (fmt={m_mf['n_format_tokens']}, "
        f"ans={m_mf['n_answer_tokens']}, stop={m_mf['n_stop_tokens']}, trail_masked={m_mf['n_trailing_tokens']})",
        flush=True,
    )

    # 3. Verify ALL 4 modes have finite loss AND > 0 gradient on latent step 0
    ex2 = latent_data.format_stage_example(synth[0], stage=2, c_latent=3)
    res_proj = kv.LatentResProj(hidden_size=32, init_scale=1e-3)
    for mode in VALID_LATENT_MODES:
        rp = res_proj if mode == "res_proj" else None
        ginfo = check_first_latent_step_grad(
            model,
            tok,
            ex2,
            latent_mode=mode,
            res_proj=rp,
            loss_mode="mask_format",
            tau=1.0,
            max_tokens=512,
        )
        print(
            f"mode={mode:<10} loss={ginfo['loss']:.4f} "
            f"step0_e_grad={ginfo['step0_e_grad_norm']:.4e} "
            f"model_grad={ginfo['model_grad_norm']:.4e}",
            flush=True,
        )
        assert ginfo["finite"] and ginfo["step0_e_grad_norm"] > 0.0 and ginfo["model_grad_norm"] > 0.0
        if mode == "res_proj":
            assert ginfo["res_proj_grad_norm"] > 0.0

    assert coconut_loss(model, tok, ex2, latent_mode="rms_match", max_tokens=5, skip_overlong=True) is None

    # 4. Full curriculum loop (LoRA + res_proj + fp32 norms + reload + zero/shuffle/cross_item ablations)
    with tempfile.TemporaryDirectory() as tmpdir:
        lora_dir = os.path.join(tmpdir, "lora_res")
        summary = train_curriculum(
            model,
            tok,
            synth[:2],
            synth[2:],
            lora_dir,
            stages=(0, 1, 2),
            c_latent=2,
            grad_accum=2,
            epochs_per_stage=(1.0, 1.0, 2.0),
            log_every=1,
            replay_prob=0.20,
            latent_mode="res_proj",
            loss_mode="upweight_ans",
            eval_max_new=8,
            reset_optimizer_each_stage=True,
        )
        best_dir = os.path.join(lora_dir, "best")
        assert os.path.isfile(os.path.join(best_dir, "adapter_config.json"))
        assert os.path.isfile(os.path.join(best_dir, "res_proj.pt"))
        assert os.path.isfile(os.path.join(best_dir, "extra_trainable.pt"))
        assert summary["optimizer_resets"] == 3 and summary["best_stage"] == 2 and summary["skipped_nonfinite"] == 0

        fresh_base = _make_smoke_model(seed=0)
        reloaded, reloaded_rp, meta = load_latent_checkpoint(best_dir, base_model=fresh_base)
        assert reloaded_rp is not None and meta["has_res_proj"] is True

        ev_normal = eval_gsm8k_latent(
            reloaded, tok, synth[:2], n_latent=4, max_new=8, latent_mode="res_proj",
            res_proj=reloaded_rp, capture_latents=True, verbose=False,
        )
        ev_zero = eval_gsm8k_latent(
            reloaded, tok, synth[:2], n_latent=4, max_new=8, latent_mode="res_proj",
            res_proj=reloaded_rp, ablate="zero", verbose=False,
        )
        ev_shuf = eval_gsm8k_latent(
            reloaded, tok, synth[:2], n_latent=4, max_new=8, latent_mode="res_proj",
            res_proj=reloaded_rp, ablate="shuffle", verbose=False,
        )
        ev_cross = eval_gsm8k_latent(
            reloaded, tok, synth[:2], n_latent=4, max_new=8, latent_mode="res_proj",
            res_proj=reloaded_rp, ablate="cross_item", donor_latents=ev_normal["captured_latents"], verbose=False,
        )
        assert ev_zero["e_norm_mean"] == 0.0
        assert ev_normal["e_norm_mean"] > 0.0 and ev_shuf["e_norm_mean"] > 0.0 and ev_cross["e_norm_mean"] > 0.0

        # 5. Full FT curriculum + reload roundtrip
        ft_model = _make_smoke_model(seed=1)
        ft_dir = os.path.join(tmpdir, "full_ft")
        ft_summary = train_curriculum(
            ft_model,
            tok,
            synth[:2],
            synth[2:],
            ft_dir,
            stages=(0, 1),
            c_latent=2,
            grad_accum=2,
            epochs_per_stage=(1.0, 1.0),
            log_every=1,
            latent_mode="raw",
            loss_mode="mask_format",
            eval_max_new=8,
        )
        assert ft_summary["train_mode"] == "full"
        ft_reloaded, ft_rp, ft_meta = load_latent_checkpoint(os.path.join(ft_dir, "best"))
        assert ft_rp is None and ft_meta["train_mode"] == "full"
        del ft_reloaded

    print("PASS train_latent smoke", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Coconut-style continuous latent trainer")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke test across all 4 modes")
    args = parser.parse_args()
    if args.smoke:
        _run_smoke()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
