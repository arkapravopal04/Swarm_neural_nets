"""train_latent.py -- Coconut-style continuous latent LoRA trainer on Qwen3.

Standalone within latent/: imports only stdlib, torch, peft, transformers,
latent_data, and kv. Batch size 1 everywhere.
"""

import argparse
import json
import math
import os
import random
import re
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


def _soft_proj_diff(h: torch.Tensor, E: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Differentiable soft projection from hidden state h [1, 1, D] to embedding space E [V, D].

    Never casts the full embedding matrix E [V, D] to fp32.
    """
    logits = torch.matmul(h.to(device=E.device, dtype=E.dtype), E.T).float() / float(tau)
    probs = logits.softmax(dim=-1)
    return torch.matmul(probs.to(E.dtype), E)


def _get_backbone(model):
    """Return inner Qwen3Model backbone (below CausalLM + PEFT wrapper) if present."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(m, "model", None)


def coconut_loss(
    model,
    tok,
    ex_stage: dict,
    *,
    tau: float = 1.0,
    max_tokens: int = 512,
    skip_overlong: bool = False,
) -> torch.Tensor | None:
    """Compute Coconut curriculum cross-entropy loss on target tokens after n_latent steps."""
    dev = kv._device(model)
    E = kv._embed_weight(model)
    backbone = _get_backbone(model)

    p_ids = tok.encode(ex_stage["prefix"], add_special_tokens=False)
    t_ids = tok.encode(ex_stage["target"], add_special_tokens=False)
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

    prefix_ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
    target_ids = torch.tensor([t_ids], dtype=torch.long, device=dev)
    lp = prefix_ids.shape[1]
    lt = target_ids.shape[1]

    if backbone is not None:
        # Fast, low-VRAM path: run inner backbone directly so we never store
        # all 36 intermediate hidden_states tuples or run lm_head on latent steps 0..n-2.

        # Step A: prefix prefill (explicit position_ids, never pass cache_position)
        out = backbone(
            input_ids=prefix_ids,
            use_cache=True,
            position_ids=torch.arange(0, lp, device=dev)[None],
        )
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        cur_pos = lp

        # Step B: differentiable continuous latent loop (no torch.no_grad!)
        for _ in range(n_latent):
            e = _soft_proj_diff(h, E, tau=tau)
            out = backbone(
                inputs_embeds=e,
                past_key_values=past,
                use_cache=True,
                position_ids=torch.tensor([[cur_pos]], device=dev),
            )
            past = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            cur_pos += 1

        W_lm = kv._lm_head_weight(model)
        first_logit = F.linear(h.to(device=W_lm.device, dtype=W_lm.dtype), W_lm)

        # Step C: target pass on top of cached prefix + latent KV (use_cache=False saves VRAM).
        # Note: never enable HF gradient_checkpointing here because Qwen3DecoderLayer
        # silently sets past_key_values=None when gradient_checkpointing is active.
        target_out = model(
            input_ids=target_ids,
            past_key_values=past,
            use_cache=False,
            position_ids=torch.arange(cur_pos, cur_pos + lt, device=dev)[None],
        )
    else:
        # Fallback for non-standard wrappers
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
            e = _soft_proj_diff(h, E, tau=tau)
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

        target_out = model(
            input_ids=target_ids,
            past_key_values=past,
            use_cache=False,
            position_ids=torch.arange(cur_pos, cur_pos + lt, device=dev)[None],
        )

    all_logits = torch.cat([first_logit, target_out.logits[:, :-1, :]], dim=1)
    loss = F.cross_entropy(all_logits[0].float(), target_ids[0])
    del past, out, target_out, all_logits
    return loss


def attach_latent_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Attach LoRA adapters to attention + MLP projections; base weights remain frozen."""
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
    return get_peft_model(model, cfg)


def load_latent_lora(model, adapter_dir: str):
    """Load an existing latent LoRA checkpoint in trainable mode to resume curriculum."""
    return PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)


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


def _eval_val_loss(
    model,
    tok,
    val_examples: list[dict],
    stage: int,
    c_latent: int,
    tau: float,
    max_tokens: int,
) -> float | None:
    if not val_examples:
        return None
    was_training = model.training
    model.eval()
    total = 0.0
    try:
        with torch.no_grad():
            for ex in val_examples:
                ex_stage = latent_data.format_stage_example(ex, stage=stage, c_latent=c_latent)
                loss = coconut_loss(model, tok, ex_stage, tau=tau, max_tokens=max_tokens)
                total += float(loss.detach())
                del loss
    finally:
        if was_training:
            model.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return total / len(val_examples)


def train_curriculum(
    model,
    tok,
    train_examples: list[dict],
    val_examples: list[dict],
    out_dir: str,
    *,
    stages=(0, 1, 2, 3),
    c_latent: int = 4,
    lr: float = 1e-4,
    grad_accum: int = 8,
    tau: float = 1.0,
    max_tokens: int = 512,
    epochs_per_stage=(0.5, 1.0, 1.0, 1.0),
    log_every: int = 25,
    replay_prob: float = 0.20,
) -> dict:
    """Train LoRA with Coconut curriculum across stages, logging metrics and checkpoints."""
    if not train_examples:
        raise ValueError("train_examples must be non-empty")
    if len(epochs_per_stage) != len(stages):
        raise ValueError(
            f"epochs_per_stage length ({len(epochs_per_stage)}) must match stages ({len(stages)})"
        )

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("no trainable parameters found on model")

    stage_micro_counts = [
        max(1, int(round(len(train_examples) * float(ep)))) for ep in epochs_per_stage
    ]
    stage_opt_counts = [math.ceil(n / max(1, grad_accum)) for n in stage_micro_counts]
    total_opt_steps = max(1, sum(stage_opt_counts))
    warmup_steps = int(round(0.05 * total_opt_steps))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_opt_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t_start = time.perf_counter()
    best_metric = float("inf")
    best_stage = None
    stage_summaries = []
    global_opt_step = 0
    skipped_overlong = 0
    skipped_oom = 0

    for idx, (s, n_micro, n_opt) in enumerate(zip(stages, stage_micro_counts, stage_opt_counts)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        stage_items = _stage_micro_list(train_examples, n_micro, seed=42 + int(s))
        stage_rng = random.Random(1000 + int(s))
        train_loss_sum = 0.0
        train_loss_count = 0

        for opt_idx in range(n_opt):
            chunk = stage_items[opt_idx * grad_accum : (opt_idx + 1) * grad_accum]
            k_len = len(chunk)
            chunk_loss_sum = 0.0

            valid_micro = 0
            for ex in chunk:
                if s > 0 and replay_prob > 0.0 and stage_rng.random() < replay_prob:
                    ex_s = stage_rng.randint(0, s - 1)
                else:
                    ex_s = s
                ex_stage = latent_data.format_stage_example(ex, stage=ex_s, c_latent=c_latent)
                try:
                    loss = coconut_loss(
                        model, tok, ex_stage, tau=tau, max_tokens=max_tokens, skip_overlong=True
                    )
                    if loss is None:
                        skipped_overlong += 1
                        continue
                    if not torch.isfinite(loss):
                        print(f"[stage {s} | step {opt_idx + 1}] WARNING: non-finite loss, skipping micro-step", flush=True)
                        del loss
                        continue
                    chunk_loss_sum += float(loss.detach())
                    valid_micro += 1
                    (loss / float(k_len)).backward()
                    del loss
                except torch.cuda.OutOfMemoryError:
                    skipped_oom += 1
                    print(f"[stage {s} | step {opt_idx + 1}] WARNING: CUDA OOM on micro-step (total skipped_oom={skipped_oom}), clearing cache and skipping", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
            if valid_micro > 0 and math.isfinite(grad_norm):
                optimizer.step()
            else:
                print(f"[stage {s} | step {opt_idx + 1}] WARNING: skipping optimizer.step (valid={valid_micro}, grad_norm={grad_norm})", flush=True)
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_opt_step += 1
            mean_chunk_loss = chunk_loss_sum / max(1, valid_micro)
            train_loss_sum += chunk_loss_sum
            train_loss_count += valid_micro

            step_num = opt_idx + 1
            if step_num == 1 or step_num % max(1, log_every) == 0 or step_num == n_opt:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elapsed = time.perf_counter() - t_start
                vram = _vram_gib()
                print(
                    f"[stage {s} | step {step_num}/{n_opt}] "
                    f"loss={mean_chunk_loss:.4f} grad_norm={grad_norm:.4f} "
                    f"vram={vram:.2f}GiB elapsed={elapsed:.1f}s",
                    flush=True,
                )
                _append_jsonl(
                    log_path,
                    {
                        "type": "step",
                        "stage": s,
                        "stage_step": step_num,
                        "stage_total_steps": n_opt,
                        "global_step": global_opt_step,
                        "loss": round(mean_chunk_loss, 6),
                        "grad_norm": round(grad_norm, 6),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "vram_gib": round(vram, 4),
                        "elapsed_s": round(elapsed, 2),
                    },
                )

        mean_train_loss = train_loss_sum / max(1, train_loss_count)
        val_loss = _eval_val_loss(model, tok, val_examples, s, c_latent, tau, max_tokens)
        metric = val_loss if val_loss is not None else mean_train_loss

        stage_dir = os.path.join(out_dir, f"stage_{s}")
        model.save_pretrained(stage_dir)

        # Save `best` from the final curriculum stage (earlier stages have fewer
        # latent steps and trivially lower val loss, so comparing across stages
        # would pick stage 0 instead of the fully latent-trained adapter).
        is_final = (idx == len(stages) - 1)
        if is_final:
            best_metric = metric
            best_stage = s
            model.save_pretrained(os.path.join(out_dir, "best"))
        is_best = is_final

        elapsed = time.perf_counter() - t_start
        val_str = f"{val_loss:.4f}" if val_loss is not None else "n/a"
        print(
            f"[stage {s} done] train_loss={mean_train_loss:.4f} val_loss={val_str} "
            f"best={is_best} saved={stage_dir}",
            flush=True,
        )
        stage_row = {
            "type": "stage_end",
            "stage": s,
            "train_loss": round(mean_train_loss, 6),
            "val_loss": round(val_loss, 6) if val_loss is not None else None,
            "is_best": is_best,
            "elapsed_s": round(elapsed, 2),
        }
        _append_jsonl(log_path, stage_row)
        stage_summaries.append(stage_row)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    peak_vram = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "stages": list(stages),
        "c_latent": c_latent,
        "lr": lr,
        "grad_accum": grad_accum,
        "tau": tau,
        "max_tokens": max_tokens,
        "replay_prob": replay_prob,
        "skipped_overlong": skipped_overlong,
        "skipped_oom": skipped_oom,
        "best_stage": best_stage,
        "best_val_loss": round(best_metric, 6),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "peak_vram_gib": round(peak_vram, 4),
        "stage_summaries": stage_summaries,
    }
    with open(os.path.join(out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _parse_answer(reply: str) -> tuple[str, bool]:
    found = _ANSWER_RE.findall(reply)
    return (found[-1].strip(), True) if found else (reply.strip(), False)


def _norm_answer(ans: str) -> str:
    s = ans.strip()
    if s.startswith("$"):
        s = s[1:].strip()
    s = s.replace(",", "").rstrip(".")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s+[a-zA-Z]+$", s)
    if m:
        s = m.group(1)
    return s


def _answers_match(pred: str, gold: str) -> bool:
    p = _norm_answer(pred)
    g = _norm_answer(gold)
    if p == g:
        return True
    try:
        g_val = float(g)
    except ValueError:
        return False
    if not math.isfinite(g_val):
        return False
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", pred)
    if not m:
        return False
    try:
        p_val = float(m.group(0).replace(",", ""))
    except ValueError:
        return False
    return math.isfinite(p_val) and abs(p_val - g_val) <= 1e-6


def eval_gsm8k_latent(
    model,
    tok,
    val_examples: list[dict],
    n_latent: int = 12,
    tau: float = 1.0,
    max_new: int = 512,
    disable_adapter: bool = False,
) -> dict:
    """Evaluate exact-match on ANSWER: using kv.run_with_hidden + kv.think_latent + kv.decode."""
    import contextlib

    dev = kv._device(model)
    stop_ids = [
        t
        for t in (
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
        )
        if t is not None
    ]
    close_ids = torch.tensor(
        [tok.encode("\n</think>\n\n", add_special_tokens=False)], dtype=torch.long, device=dev
    )

    was_training = model.training
    model.eval()
    correct = 0
    rows = []
    t0 = time.perf_counter()
    adapter_ctx = (
        model.disable_adapter()
        if (disable_adapter and hasattr(model, "disable_adapter"))
        else contextlib.nullcontext()
    )
    try:
        with adapter_ctx, torch.no_grad():
            for i, ex in enumerate(val_examples, start=1):
                if n_latent > 0:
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
                    mem, stats = kv.think_latent(
                        model,
                        mem,
                        last_h,
                        steps=n_latent,
                        mode="soft_proj",
                        inplace=True,
                        tau=tau,
                    )
                    out_ids, mem = kv.decode(
                        model, mem, close_ids, max_new=max_new, stop_ids=stop_ids
                    )
                else:
                    prompt = (
                        f"<|im_start|>user\n{ex['question']}{latent_data.FINISH}<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                    prompt_ids = torch.tensor(
                        [tok.encode(prompt, add_special_tokens=False)],
                        dtype=torch.long,
                        device=dev,
                    )
                    out_ids, mem = kv.decode(
                        model, None, prompt_ids, max_new=max_new, stop_ids=stop_ids
                    )
                    stats = None

                reply = tok.decode(out_ids, skip_special_tokens=True)
                pred, parsed = _parse_answer(reply)
                match = _answers_match(pred, ex["answer"])
                if match:
                    correct += 1
                rows.append(
                    {
                        "id": ex["id"],
                        "gold": ex["answer"],
                        "pred": pred,
                        "raw_reply": reply,
                        "parsed": parsed,
                        "correct": match,
                        "slots": mem.slots,
                        "stats": stats,
                    }
                )
                del mem

                if i % 10 == 0 or i == len(val_examples):
                    acc = correct / i
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[eval n_latent={n_latent} | {i}/{len(val_examples)}] "
                        f"acc={correct}/{i} ({acc:.1%}) elapsed={elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        if was_training:
            model.train()

    n = len(val_examples)
    return {
        "n": n,
        "correct": correct,
        "accuracy": (correct / n) if n else 0.0,
        "n_latent": n_latent,
        "results": rows,
    }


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
        ids = [10 + (b % 246) for b in text.encode("utf-8")]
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


def _run_smoke() -> None:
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
    base_model = Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa").to(
        "cpu", torch.float32
    )
    tok = _SmokeTokenizer()
    synth = latent_data.make_synthetic_examples(4)
    model = attach_latent_lora(base_model, r=4, alpha=8, dropout=0.05)

    # 0. Answer matching checks
    assert _answers_match("72 dollars", "72") is True
    assert _answers_match("20%", "20") is True
    assert _answers_match("25 books", "20") is False
    assert _answers_match("$60", "60") is True

    # 1. stage=0 coconut_loss must match standard causal LM shifted CE (max diff < 1e-4)
    model.eval()
    ex0 = latent_data.format_stage_example(synth[0], stage=0, c_latent=4)
    with torch.no_grad():
        loss0 = coconut_loss(model, tok, ex0, tau=1.0, max_tokens=512)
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

    # 2. stage=2 (n_latent=8) loss is finite and backward produces grad_norm > 0 on LoRA
    model.train()
    model.zero_grad(set_to_none=True)
    ex2 = latent_data.format_stage_example(synth[0], stage=2, c_latent=4)
    assert ex2["n_latent"] == 8, f"expected n_latent=8, got {ex2['n_latent']}"
    loss2 = coconut_loss(model, tok, ex2, tau=1.0, max_tokens=512)
    assert torch.isfinite(loss2), f"non-finite stage=2 loss: {loss2}"
    loss2.backward()
    lora_grads = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert lora_grads, "no gradients found on LoRA parameters"
    grad_norm = math.sqrt(sum(float(g.float().pow(2).sum()) for g in lora_grads))
    print(f"stage=2 (n_latent=8) loss={float(loss2.detach()):.4f} grad_norm={grad_norm:.4f}", flush=True)
    assert grad_norm > 0.0, f"expected grad_norm > 0, got {grad_norm}"
    model.zero_grad(set_to_none=True)

    # 2b. skip_overlong=True returns None when sequence exceeds max_tokens
    assert coconut_loss(model, tok, ex2, tau=1.0, max_tokens=5, skip_overlong=True) is None

    # 3. Full curriculum loop in a temp dir
    with tempfile.TemporaryDirectory() as tmpdir:
        summary = train_curriculum(
            model,
            tok,
            synth[:2],
            synth[2:],
            tmpdir,
            stages=(0, 1),
            c_latent=2,
            grad_accum=2,
            epochs_per_stage=(1.0, 1.0),
            log_every=1,
            replay_prob=0.20,
        )
        best_dir = os.path.join(tmpdir, "best")
        best_cfg = os.path.join(best_dir, "adapter_config.json")
        summary_path = os.path.join(tmpdir, "train_summary.json")
        assert os.path.isfile(best_cfg), f"missing {best_cfg}"
        assert os.path.isfile(os.path.join(tmpdir, "train_log.jsonl"))
        assert os.path.isfile(summary_path)
        assert summary["best_stage"] in (0, 1)
        assert summary["replay_prob"] == 0.20
        assert "skipped_overlong" in summary
        with open(summary_path, encoding="utf-8") as f:
            written_summary = json.load(f)
        assert written_summary["replay_prob"] == 0.20
        assert "skipped_overlong" in written_summary

        model.load_adapter(best_dir, adapter_name="best")
        model.set_adapter("best")

        # Quick eval helper check
        eval_res = eval_gsm8k_latent(model, tok, synth[:2], n_latent=2, max_new=8)
        assert eval_res["n"] == 2
        assert all("raw_reply" in row for row in eval_res["results"])

    print("PASS train_latent smoke", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Coconut-style latent LoRA trainer")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke test")
    args = parser.parse_args()
    if args.smoke:
        _run_smoke()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
