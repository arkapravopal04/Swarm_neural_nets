"""Pure PyTorch + PEFT + Transformers GRPO trainer for the Qwen3-4B Judge LoRA.

Reuses serving.py's exact Qwen3 chat template, stop_ids, and adapter_off()
reference-model trick (ZERO second copy of Qwen3-4B in VRAM).

Usage (Colab L4 bf16 / Kaggle T4 fp16 or 4-bit QLoRA):
    python judge_rl/train_grpo.py \\
        --data /content/judge_rl_out/data \\
        --out /content/judge_rl_out/train \\
        --steps 200 --group-size 4 --max-new-tokens 640
"""
import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK", "1")

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import serving  # noqa: E402
from judge_rl.reward import compute_reward, normalize_think_completion, prompt_opens_think  # noqa: E402

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def disable_peft_torchao_probe() -> None:
    """Kaggle ships torchao 0.10.0; peft 0.21+ raises on its availability probe."""
    try:
        import peft.tuners.lora.torchao as _lora_torchao
        _lora_torchao.is_torchao_available = lambda: False
    except (ImportError, AttributeError):
        pass


def pick_dtype(requested: str = "auto") -> torch.dtype:
    """Auto-pick bf16 on Ampere+ (L4/A100), fp16 on T4/P100, fp32 on CPU."""
    req = str(requested or "auto").strip().lower()
    if req in ("bf16", "bfloat16"):
        return torch.bfloat16
    if req in ("fp16", "float16"):
        return torch.float16
    if req in ("fp32", "float32"):
        return torch.float32
    if req != "auto":
        raise ValueError(f"Unsupported dtype {requested!r}; expected auto|bf16|fp16|fp32")
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL strictly splitting only on '\\n' (not Unicode \\u2028/\\u2029/\\x85)."""
    with open(path, encoding="utf-8", newline="\n") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def trim_completion_ids(
    comp_ids: Sequence[int],
    stop_token_ids: Sequence[int],
    pad_token_id: int | None = None,
) -> tuple[list[int], bool]:
    """Trim a generated completion right after its first stop token.

    Returns (trimmed_ids, capped). The stop token is kept so policy gradients
    reinforce clean termination; trailing batch padding after the stop token is
    discarded. If no stop token appears, capped=True.
    """
    ids = [int(t) for t in comp_ids]
    stop_set = {int(t) for t in stop_token_ids if t is not None}
    for idx, tid in enumerate(ids):
        if tid in stop_set:
            return ids[:idx + 1], False
    if pad_token_id is not None and int(pad_token_id) not in stop_set:
        pad = int(pad_token_id)
        while ids and ids[-1] == pad:
            ids.pop()
    return ids, True


def compute_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-6,
) -> tuple[list[float], bool]:
    """Compute Dr. GRPO mean-centered advantages WITHOUT per-group std division.

    Why no `/ std` division:
      1) Dividing by group std erases the asymmetric false-alarm (-0.7) vs
         false-negative (-0.5) reward scale because every group has one label.
      2) Dividing by tiny std blows up small cap penalties ([1, 1, 1, 0.8] -> -1.73).
    Anti-gullibility guard:
      Any rollout with non-positive reward (wrong verdict or no-verdict/timeout)
      has its advantage clamped to <= 0.0 so all-wrong groups like
      [-0.5, -0.5, -0.5, -1.0] NEVER give positive reinforcement to wrong answers.

    Returns (advantages, skipped).
    """
    vals = [float(r) for r in rewards]
    if not vals:
        return [], True
    mean_r = sum(vals) / len(vals)
    var_r = sum((r - mean_r) ** 2 for r in vals) / len(vals)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0] * len(vals), True
    adv = [
        min(0.0, r - mean_r) if r <= 0.0 else (r - mean_r)
        for r in vals
    ]
    if all(abs(a) < eps for a in adv):
        return [0.0] * len(vals), True
    return adv, False


def should_use_grad_scaler(dtype: torch.dtype, cuda_available: bool | None = None) -> bool:
    """Use GradScaler whenever training in fp16 on CUDA (including 4-bit QLoRA,
    since trainable LoRA parameters are kept in fp32)."""
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    return bool(cuda_available and dtype == torch.float16)


def trim_train_log_to_step(log_path: Path, max_step: int) -> int:
    """Remove any trailing rows in train_log.jsonl with step > max_step on resume.

    Returns number of removed rows so crashed-then-resumed steps are never logged twice.
    """
    log_path = Path(log_path)
    if not log_path.is_file():
        return 0
    kept = []
    removed = 0
    with open(log_path, encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                removed += 1
                continue
            if int(row.get("step", 0)) <= int(max_step):
                kept.append(json.dumps(row, ensure_ascii=True))
            else:
                removed += 1
    if removed:
        log_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    return removed


def schulman_kl(
    cur_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    clamp_max: float = 10.0,
) -> torch.Tensor:
    """Schulman k3 unbiased non-negative per-token KL estimator:
    exp(ref - cur) - (ref - cur) - 1, clamped to [0, clamp_max].
    """
    delta = (ref_logp - cur_logp).clamp(min=-20.0, max=20.0)
    kl = torch.exp(delta) - delta - 1.0
    return kl.clamp(min=0.0, max=clamp_max)


def per_token_logprobs(
    model,
    full_ids: torch.Tensor,
    prompt_len: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return 1D per-token log-probabilities over the completion tokens only.

    Uses `logits_to_keep=comp_len + 1` when supported by the model so logits
    are never materialized over the full prompt sequence.
    """
    if full_ids.ndim == 1:
        full_ids = full_ids.unsqueeze(0)
    total_len = int(full_ids.shape[1])
    comp_len = total_len - int(prompt_len)
    if prompt_len < 1 or comp_len < 1:
        raise ValueError(
            f"Invalid sequence split: total_len={total_len}, prompt_len={prompt_len}"
        )

    attn = torch.ones_like(full_ids)
    use_amp = full_ids.device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=dtype or torch.float32, enabled=use_amp):
        try:
            out = model(
                input_ids=full_ids,
                attention_mask=attn,
                logits_to_keep=comp_len + 1,
                use_cache=False,
            )
            logits = out.logits
            if logits.shape[1] == comp_len + 1:
                shift_logits = logits[:, :-1, :]
            else:
                shift_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :]
        except TypeError:
            out = model(input_ids=full_ids, attention_mask=attn)
            shift_logits = out.logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :]

    target_ids = full_ids[:, prompt_len:].to(shift_logits.device)
    token_nll = F.cross_entropy(
        shift_logits.float().reshape(-1, shift_logits.size(-1)),
        target_ids.reshape(-1),
        reduction="none",
    )
    return (-token_nll).reshape(comp_len)


def stratified_prompt_order(
    rows: list[dict[str, Any]],
    total_prompts: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic accept/reject alternating schedule so every 2 prompts see
    1 accept and 1 reject."""
    if not rows or total_prompts <= 0:
        return []
    rng = random.Random(seed)
    acc = [r for r in rows if str(r.get("label", "")).strip().lower() == "accept"]
    rej = [r for r in rows if str(r.get("label", "")).strip().lower() == "reject"]
    if not acc or not rej:
        out = []
        while len(out) < total_prompts:
            pool = list(rows)
            rng.shuffle(pool)
            out.extend(pool)
        return out[:total_prompts]

    acc_pool, rej_pool = [], []
    out = []
    for i in range(total_prompts):
        if i % 2 == 0:
            if not acc_pool:
                acc_pool = list(acc)
                rng.shuffle(acc_pool)
            out.append(acc_pool.pop())
        else:
            if not rej_pool:
                rej_pool = list(rej)
                rng.shuffle(rej_pool)
            out.append(rej_pool.pop())
    return out


def grpo_update_group(
    model,
    prompt_ids: Sequence[int],
    comp_ids_list: Sequence[Sequence[int]],
    advantages: Sequence[float],
    *,
    beta: float = 0.03,
    kl_clamp: float = 10.0,
    dtype: torch.dtype | None = None,
    scaler: Any = None,
    loss_scale: float = 1.0,
    old_logps: Sequence[torch.Tensor] | None = None,
    ref_logps: Sequence[torch.Tensor] | None = None,
    clip_eps: float = 0.2,
) -> dict[str, float]:
    """Accumulate GRPO policy + Schulman KL gradients micro-batched 1 rollout at a time.

    Uses serving.adapter_off(model, force=True) to obtain reference log-probs
    from the same base weights without loading a second copy of the model.
    """
    device = serving._model_device(model)
    prompt_list = [int(t) for t in prompt_ids]
    prompt_len = len(prompt_list)

    valid_indices = [i for i, c in enumerate(comp_ids_list) if len(c) > 0]
    if not valid_indices:
        return {"loss": 0.0, "pg_loss": 0.0, "kl": 0.0, "n_rollouts": 0}

    denom = float(len(valid_indices)) / float(loss_scale)
    total_loss = 0.0
    total_pg = 0.0
    total_kl = 0.0

    for i in valid_indices:
        comp_i = [int(t) for t in comp_ids_list[i]]
        adv_i = float(advantages[i])
        full_ids_i = torch.tensor([prompt_list + comp_i], dtype=torch.long, device=device)

        if ref_logps is not None:
            ref_lp = ref_logps[i]
        else:
            with torch.no_grad(), serving.adapter_off(model, force=True):
                ref_lp = per_token_logprobs(model, full_ids_i, prompt_len, dtype=dtype).detach()

        cur_lp = per_token_logprobs(model, full_ids_i, prompt_len, dtype=dtype)
        ref_lp_dev = ref_lp.to(cur_lp.device)
        kl = schulman_kl(cur_lp, ref_lp_dev, clamp_max=kl_clamp)

        if old_logps is None:
            pg_loss = -(adv_i * cur_lp).mean()
        else:
            old_lp_dev = old_logps[i].to(cur_lp.device)
            ratio = torch.exp((cur_lp - old_lp_dev).clamp(min=-20.0, max=20.0))
            surr1 = ratio * adv_i
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_i
            pg_loss = -torch.min(surr1, surr2).mean()

        kl_loss = kl.mean()
        loss_i = pg_loss + beta * kl_loss
        scaled_loss = loss_i / denom

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        total_loss += float(loss_i.detach().item())
        total_pg += float(pg_loss.detach().item())
        total_kl += float(kl_loss.detach().item())

        del full_ids_i, cur_lp, ref_lp_dev, kl, pg_loss, kl_loss, loss_i, scaled_loss

    n = float(len(valid_indices))
    return {
        "loss": total_loss / n,
        "pg_loss": total_pg / n,
        "kl": total_kl / n,
        "n_rollouts": len(valid_indices),
    }


def _precompute_rollout_logps(
    model,
    prompt_ids: Sequence[int],
    comp_ids_list: Sequence[Sequence[int]],
    dtype: torch.dtype | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute detached ref_logps and old_logps once before multi-epoch PPO updates.

    Runs in model.eval() so old_logps match the rollout-sampling policy even if
    LoRA dropout > 0.
    """
    device = serving._model_device(model)
    prompt_list = [int(t) for t in prompt_ids]
    prompt_len = len(prompt_list)
    ref_logps, old_logps = [], []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for comp_i in comp_ids_list:
                if not comp_i:
                    empty = torch.zeros(0, dtype=torch.float32)
                    ref_logps.append(empty)
                    old_logps.append(empty)
                    continue
                full_ids_i = torch.tensor(
                    [prompt_list + [int(t) for t in comp_i]], dtype=torch.long, device=device
                )
                with serving.adapter_off(model, force=True):
                    ref_lp = per_token_logprobs(model, full_ids_i, prompt_len, dtype=dtype).detach().cpu()
                old_lp = per_token_logprobs(model, full_ids_i, prompt_len, dtype=dtype).detach().cpu()
                ref_logps.append(ref_lp)
                old_logps.append(old_lp)
                del full_ids_i
    finally:
        if was_training:
            model.train()
    return ref_logps, old_logps


def load_model_and_lora(args):
    """Load base Qwen3-4B (bf16/fp16 via main.load_model or 4-bit QLoRA) and attach fresh LoRA."""
    disable_peft_torchao_probe()
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = pick_dtype(args.dtype)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw = {"revision": args.revision} if args.revision else {}
        tokenizer = AutoTokenizer.from_pretrained(args.base, **kw)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16,
        )
        print(f"[MODEL] Loading {args.base} in 4-bit NF4 (compute_dtype={dtype}) ...")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base,
            quantization_config=bnb_cfg,
            device_map={"": 0} if torch.cuda.is_available() else "auto",
            **kw,
        )
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base_model = tokenizer = None
        if args.base == "Qwen/Qwen3-4B" and not args.revision:
            try:
                import main
                if dtype == torch.bfloat16:
                    os.environ["HIVE_DTYPE"] = "bf16"
                elif dtype == torch.float16:
                    os.environ["HIVE_DTYPE"] = "fp16"
                else:
                    os.environ["HIVE_DTYPE"] = "auto"
                base_model, tokenizer = main.load_model("none")
            except ImportError:
                base_model = tokenizer = None
        if base_model is None:
            kw = {"revision": args.revision} if args.revision else {}
            tokenizer = AutoTokenizer.from_pretrained(args.base, **kw)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            device_map = {"": 0} if torch.cuda.is_available() else None
            print(f"[MODEL] Loading {args.base} in {dtype} ...")
            try:
                base_model = AutoModelForCausalLM.from_pretrained(
                    args.base,
                    dtype=dtype,
                    device_map=device_map,
                    **kw,
                )
            except TypeError:
                base_model = AutoModelForCausalLM.from_pretrained(
                    args.base,
                    torch_dtype=dtype,
                    device_map=device_map,
                    **kw,
                )

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base_model.enable_input_require_grads()

    targets = [t.strip() for t in str(args.targets).split(",") if t.strip()]
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=targets,
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Keep trainable LoRA params in fp32 (required for fp16 GradScaler & stability).
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model, tokenizer, dtype


@torch.no_grad()
def generate_group_rollouts(
    model,
    tokenizer,
    prompt_text: str,
    *,
    group_size: int = 4,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    dtype: torch.dtype | None = None,
) -> tuple[list[int], list[list[int]], list[str], list[bool]]:
    """Generate G rollouts for one rendered prompt in a single batched generate() call."""
    device = serving._model_device(model)
    stops = serving.stop_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    was_training = model.training
    prev_cache = getattr(model.config, "use_cache", False)
    model.eval()
    model.config.use_cache = True
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    try:
        with torch.amp.autocast("cuda", dtype=dtype or torch.float32, enabled=use_amp):
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                eos_token_id=stops,
                pad_token_id=pad_id,
                use_cache=True,
            )
    finally:
        model.config.use_cache = prev_cache
        if was_training:
            model.train()

    prompt_len = len(prompt_ids)
    opened_think = prompt_opens_think(prompt_text)
    comp_ids_list, texts, capped_list = [], [], []
    for i in range(group_size):
        raw_comp = gen[i, prompt_len:].tolist()
        trimmed, capped = trim_completion_ids(raw_comp, stops, pad_token_id=pad_id)
        text = normalize_think_completion(
            tokenizer.decode(trimmed, skip_special_tokens=False),
            prompt_opened_think=opened_think,
        )
        comp_ids_list.append(trimmed)
        texts.append(text)
        capped_list.append(capped)
    return prompt_ids, comp_ids_list, texts, capped_list


@torch.no_grad()
def evaluate_val(
    model,
    tokenizer,
    val_rows: list[dict[str, Any]],
    *,
    max_items: int = 60,
    batch_size: int = 4,
    max_new_tokens: int = 1024,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    dtype: torch.dtype | None = None,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Run validation on val.jsonl and return catch_rate, false_alarm_rate, val_score, etc.

    Defaults to seeded sampling (T=0.6, top_p=0.95, top_k=20) per Qwen3's
    thinking-mode recommendation, isolating RNG state so validation never
    perturbs training randomness.
    """
    rows = val_rows[:max_items] if max_items and max_items > 0 else list(val_rows)
    if not rows:
        return {
            "n_eval": 0,
            "catch_rate": 0.0,
            "false_alarm_rate": 0.0,
            "no_verdict_rate": 0.0,
            "capped_rate": 0.0,
            "avg_reward": 0.0,
            "avg_tokens": 0.0,
            "val_score": 0.0,
        }

    device = serving._model_device(model)
    stops = serving.stop_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prev_pad_side = getattr(tokenizer, "padding_side", "right")
    was_training = model.training
    prev_cache = getattr(model.config, "use_cache", False)
    saved_cpu_rng = torch.get_rng_state()
    saved_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    tokenizer.padding_side = "left"
    model.eval()
    model.config.use_cache = True
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    n_accept = n_reject = 0
    caught = false_alarms = accepted_ok = no_verdict = capped_cnt = 0
    rewards_sum = 0.0
    tokens_sum = 0
    t0 = time.time()

    try:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            prompt_texts = [
                serving.render_text(tokenizer, r["prompt"], thinking=True)
                for r in chunk
            ]
            enc = tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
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

            with torch.amp.autocast("cuda", dtype=dtype or torch.float32, enabled=use_amp):
                gen = model.generate(**enc, **gen_kw)

            plen = enc["input_ids"].shape[1]
            for j, row in enumerate(chunk):
                trimmed, capped = trim_completion_ids(
                    gen[j, plen:].tolist(), stops, pad_token_id=pad_id
                )
                tokens_sum += len(trimmed)
                raw = tokenizer.decode(trimmed, skip_special_tokens=False)
                rew, info = compute_reward(
                    raw,
                    row["label"],
                    capped=capped,
                    prompt_opened_think=prompt_opens_think(prompt_texts[j]),
                )
                rewards_sum += rew
                verdict = info["verdict"]
                if verdict is None:
                    no_verdict += 1
                if capped or not info["think_closed"]:
                    capped_cnt += 1
                if info["gold"] == "reject":
                    n_reject += 1
                    if verdict == "reject":
                        caught += 1
                else:
                    n_accept += 1
                    if verdict == "reject":
                        false_alarms += 1
                    elif verdict == "accept":
                        accepted_ok += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.set_rng_state(saved_cpu_rng)
        if saved_cuda_rng is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(saved_cuda_rng)
            except Exception:
                pass
        tokenizer.padding_side = prev_pad_side
        model.config.use_cache = prev_cache
        if was_training:
            model.train()

    n_total = len(rows)
    catch_rate = caught / max(1, n_reject)
    false_alarm_rate = false_alarms / max(1, n_accept)
    val_score = catch_rate - 1.5 * false_alarm_rate
    return {
        "n_eval": n_total,
        "n_accept": n_accept,
        "n_reject": n_reject,
        "caught": caught,
        "false_alarms": false_alarms,
        "accepted_ok": accepted_ok,
        "catch_rate": round(catch_rate, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "no_verdict_rate": round(no_verdict / n_total, 4),
        "capped_rate": round(capped_cnt / n_total, 4),
        "avg_reward": round(rewards_sum / n_total, 4),
        "avg_tokens": round(tokens_sum / n_total, 1),
        "val_score": round(val_score, 4),
        "eval_seconds": round(time.time() - t0, 1),
    }


def _rmtree_retry(path: Path, retries: int = 5, delay: float = 0.5) -> None:
    """Remove a directory tree with short retries (handles Google Drive FUSE lag)."""
    for attempt in range(retries):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(delay * (attempt + 1))


def _atomic_swap(tmp_dir: Path, final_dir: Path) -> None:
    """Swap tmp_dir into final_dir safely across POSIX, Windows, and Google Drive FUSE.

    When os.replace() fails on FUSE, back up final_dir to old_dir BEFORE removing
    final_dir, and restore old_dir if copying tmp_dir into final_dir fails.
    """
    old_dir = final_dir.parent / (final_dir.name + ".old")
    _rmtree_retry(old_dir)
    backed_up = False
    if final_dir.exists():
        try:
            os.replace(final_dir, old_dir)
            backed_up = True
        except OSError:
            shutil.copytree(final_dir, old_dir)
            backed_up = True
            _rmtree_retry(final_dir)
    try:
        try:
            os.replace(tmp_dir, final_dir)
        except OSError:
            shutil.copytree(tmp_dir, final_dir, dirs_exist_ok=True)
            _rmtree_retry(tmp_dir)
    except Exception:
        if backed_up and old_dir.exists():
            _rmtree_retry(final_dir)
            try:
                os.replace(old_dir, final_dir)
            except OSError:
                shutil.copytree(old_dir, final_dir, dirs_exist_ok=True)
        raise
    _rmtree_retry(old_dir)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    state: dict[str, Any],
    ckpt_dir: Path,
    *,
    tokenizer=None,
    save_optimizer: bool = True,
) -> None:
    """Atomically save PEFT adapter + trainer_state.json (+ optional trainer_state.pt)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_dir.parent / (ckpt_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(tmp_dir))
    serving_meta = {
        "HIVE_SERVING": "v2",
        "role": "judge",
        "thinking": True,
        "chat_template_sha256": (
            serving.chat_template_sha256(tokenizer) if tokenizer is not None else None
        ),
    }
    (tmp_dir / "serving.json").write_text(
        json.dumps(serving_meta, indent=2) + "\n", encoding="utf-8"
    )
    if save_optimizer and optimizer is not None and scheduler is not None:
        torch.save(
            {
                "opt": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "rng": {
                    "py": random.getstate(),
                    "torch": torch.get_rng_state(),
                    "cuda": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    ),
                },
            },
            tmp_dir / "trainer_state.pt",
        )
    # Written last so its presence marks a complete checkpoint directory.
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    _atomic_swap(tmp_dir, ckpt_dir)


_CKPT_RE = re.compile(r"^ckpt_step_(\d+)(?:\.(tmp|old))?$")


def find_latest_checkpoint(resume_path: Path) -> Path | None:
    """Locate the latest complete checkpoint directory under `resume_path`
    (also recovering `.tmp`/`.old` directories if a crash occurred mid-swap)."""
    p = Path(resume_path)
    if not p.exists():
        return None
    if (p / "trainer_state.json").is_file():
        return p
    found: list[tuple[int, int, Path]] = []
    for child in p.iterdir():
        if not child.is_dir():
            continue
        m = _CKPT_RE.match(child.name)
        if m and (child / "trainer_state.json").is_file():
            step_num = int(m.group(1))
            # Prefer clean ckpt_step_<N> (priority 2) over .tmp (1) over .old (0)
            suffix = m.group(2)
            prio = 2 if suffix is None else (1 if suffix == "tmp" else 0)
            found.append((step_num, prio, child))
    if not found:
        return None
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return found[0][2]


def load_checkpoint_into(
    model,
    optimizer,
    scheduler,
    scaler,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Restore PEFT adapter weights + optimizer/scheduler/scaler/RNG state from ckpt_dir."""
    from peft import set_peft_model_state_dict

    ckpt_dir = Path(ckpt_dir)
    safetensors_path = ckpt_dir / "adapter_model.safetensors"
    bin_path = ckpt_dir / "adapter_model.bin"
    if safetensors_path.is_file():
        from safetensors.torch import load_file
        weights = load_file(str(safetensors_path))
    elif bin_path.is_file():
        weights = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter weights found in {ckpt_dir}")

    res = set_peft_model_state_dict(model, weights)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    missing = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
    if unexpected or missing:
        raise RuntimeError(
            f"Resume weights mismatch in {ckpt_dir}: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    pt_path = ckpt_dir / "trainer_state.pt"
    if pt_path.is_file():
        blob = torch.load(pt_path, map_location="cpu", weights_only=False)
        if optimizer is not None and blob.get("opt") is not None:
            optimizer.load_state_dict(blob["opt"])
        if scheduler is not None and blob.get("sched") is not None:
            scheduler.load_state_dict(blob["sched"])
        if scaler is not None and blob.get("scaler") is not None:
            scaler.load_state_dict(blob["scaler"])
        rng = blob.get("rng") or {}
        if rng.get("py") is not None:
            random.setstate(rng["py"])
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(rng["cuda"])
            except Exception:
                pass

    return json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))


def make_scheduler(optimizer, total_steps: int, warmup_steps: int):
    warm = max(1, int(warmup_steps))
    total = max(warm + 1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / float(max(1, total - warm))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="Directory with train.jsonl and val.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and logs")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 QLoRA (recommended on 15 GB T4)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout (0.0 avoids sampling-vs-update policy skew)")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGET_MODULES))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=1, help="Prompts accumulated per optimizer step (1 or 2)")
    ap.add_argument("--group-size", type=int, default=4, help="GRPO rollouts G per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.03, help="KL penalty weight")
    ap.add_argument("--kl-clamp", type=float, default=10.0)
    ap.add_argument("--ppo-epochs", type=int, default=1, help="Policy optimization epochs per rollout batch")
    ap.add_argument("--clip-eps", type=float, default=0.2, help="PPO clip epsilon (used when ppo-epochs > 1)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-items", type=int, default=60)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--eval-temperature", type=float, default=0.6, help="Qwen3 thinking-ON recommended temperature (seeded)")
    ap.add_argument("--eval-at-start", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help="Resume from latest checkpoint in this directory (or --out if omitted)",
    )
    return ap.parse_args(argv)


def train(args) -> dict[str, Any]:
    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    train_rows = read_jsonl(Path(args.data) / "train.jsonl")
    val_rows = read_jsonl(Path(args.data) / "val.jsonl")
    if not train_rows:
        raise SystemExit(f"No training rows found in {args.data / 'train.jsonl'}")
    print(f"[DATA] train={len(train_rows)}, val={len(val_rows)}")

    model, tokenizer, dtype = load_model_and_lora(args)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = make_scheduler(optimizer, args.steps, args.warmup_steps)
    scaler = (
        torch.amp.GradScaler("cuda", init_scale=2 ** 12)
        if should_use_grad_scaler(dtype)
        else None
    )

    state: dict[str, Any] = {
        "step": 0,
        "cursor": 0,
        "best_val_score": -1e9,
        "best_step": None,
        "skipped_steps": 0,
        "last_eval": None,
    }

    if args.resume is not None:
        resume_root = out_dir if args.resume == "AUTO" else Path(args.resume)
        ckpt = find_latest_checkpoint(resume_root)
        if ckpt is not None:
            print(f"[RESUME] Restoring from {ckpt} ...")
            state = load_checkpoint_into(model, optimizer, scheduler, scaler, ckpt)
            # Belt-and-suspenders: also check out_dir/best/trainer_state.json so
            # best/ can never be overwritten by a worse checkpoint after resume.
            best_state_file = out_dir / "best" / "trainer_state.json"
            if best_state_file.is_file():
                try:
                    best_blob = json.loads(best_state_file.read_text(encoding="utf-8"))
                    if float(best_blob.get("best_val_score", -1e9)) > float(state.get("best_val_score", -1e9)):
                        state["best_val_score"] = best_blob["best_val_score"]
                        state["best_step"] = best_blob.get("best_step")
                except Exception:
                    pass
            trimmed_rows = trim_train_log_to_step(log_path, int(state["step"]))
            print(
                f"[RESUME] Resumed at step={state['step']}, cursor={state['cursor']}, "
                f"best_val_score={state.get('best_val_score')} "
                f"(trimmed {trimmed_rows} crashed trailing log rows)"
            )
        else:
            print(f"[RESUME] No checkpoint found in {resume_root}; starting fresh.")

    total_prompts_needed = args.steps * args.prompts_per_step + 16
    schedule = stratified_prompt_order(train_rows, total_prompts_needed, seed=args.seed)

    def _run_eval_and_save(step_num: int) -> dict[str, Any]:
        metrics = evaluate_val(
            model,
            tokenizer,
            val_rows,
            max_items=args.eval_items,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.eval_temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            dtype=dtype,
            seed=args.seed,
        )
        state["last_eval"] = metrics
        print(
            f"[EVAL step={step_num}] catch={metrics['catch_rate']:.3f} "
            f"fa={metrics['false_alarm_rate']:.3f} no_verdict={metrics['no_verdict_rate']:.3f} "
            f"rew={metrics['avg_reward']:+.3f} score={metrics['val_score']:+.3f} "
            f"toks={metrics['avg_tokens']} ({metrics['eval_seconds']}s)",
            flush=True,
        )
        # Update best_val_score and save best/ BEFORE saving ckpt_step_<N> so
        # resuming from ckpt_step_<N> always carries the updated best_val_score.
        if metrics["val_score"] > float(state.get("best_val_score", -1e9)):
            state["best_val_score"] = metrics["val_score"]
            state["best_step"] = step_num
            save_checkpoint(
                model, optimizer, scheduler, scaler, state,
                out_dir / "best",
                tokenizer=tokenizer,
                save_optimizer=False,
            )
            print(f"[BEST] New best adapter saved -> {out_dir / 'best'} (score={metrics['val_score']:+.3f})")
        save_checkpoint(
            model, optimizer, scheduler, scaler, state,
            out_dir / f"ckpt_step_{step_num}",
            tokenizer=tokenizer,
            save_optimizer=True,
        )
        return metrics

    if args.eval_at_start and state["step"] == 0 and val_rows:
        _run_eval_and_save(0)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(int(state["step"]) + 1, args.steps + 1):
        t_step = time.time()
        batch_rows = [
            schedule[(state["cursor"] + b) % len(schedule)]
            for b in range(args.prompts_per_step)
        ]
        state["cursor"] += args.prompts_per_step

        # 1. Rollout generation + verifiable reward scoring for every prompt in this step.
        rollout_groups = []
        all_rewards = []
        all_comp_lens = []
        capped_cnt = 0
        no_verdict_cnt = 0

        for row in batch_rows:
            prompt_text = serving.render_text(tokenizer, row["prompt"], thinking=True)
            prompt_ids, comp_ids_list, texts, capped_list = generate_group_rollouts(
                model,
                tokenizer,
                prompt_text,
                group_size=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                dtype=dtype,
            )
            opened_think = prompt_opens_think(prompt_text)
            rewards = []
            for text, capped, cids in zip(texts, capped_list, comp_ids_list):
                rew, info = compute_reward(
                    text, row["label"], capped=capped, prompt_opened_think=opened_think
                )
                rewards.append(rew)
                all_rewards.append(rew)
                all_comp_lens.append(len(cids))
                if capped or not info["think_closed"]:
                    capped_cnt += 1
                if info["verdict"] is None:
                    no_verdict_cnt += 1

            advs, group_skipped = compute_group_advantages(rewards)
            if not group_skipped:
                rollout_groups.append((prompt_ids, comp_ids_list, advs))

        mean_r = sum(all_rewards) / max(1, len(all_rewards))
        std_r = math.sqrt(
            sum((r - mean_r) ** 2 for r in all_rewards) / max(1, len(all_rewards))
        )
        avg_comp_toks = sum(all_comp_lens) / max(1, len(all_comp_lens))

        step_skipped = len(rollout_groups) == 0
        loss_val = pg_val = kl_val = grad_norm_val = 0.0

        if step_skipped:
            state["skipped_steps"] = int(state.get("skipped_steps", 0)) + 1
        else:
            precomputed = None
            if args.ppo_epochs > 1:
                precomputed = [
                    _precompute_rollout_logps(model, pids, cids, dtype=dtype)
                    for pids, cids, _ in rollout_groups
                ]

            n_active = len(rollout_groups)
            for ep in range(args.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_loss = ep_pg = ep_kl = 0.0
                for g_idx, (pids, cids, advs) in enumerate(rollout_groups):
                    ref_lps = precomputed[g_idx][0] if precomputed is not None else None
                    old_lps = precomputed[g_idx][1] if precomputed is not None else None
                    stats = grpo_update_group(
                        model,
                        pids,
                        cids,
                        advs,
                        beta=args.beta,
                        kl_clamp=args.kl_clamp,
                        dtype=dtype,
                        scaler=scaler,
                        loss_scale=1.0 / float(n_active),
                        old_logps=old_lps,
                        ref_logps=ref_lps,
                        clip_eps=args.clip_eps,
                    )
                    ep_loss += stats["loss"] / n_active
                    ep_pg += stats["pg_loss"] / n_active
                    ep_kl += stats["kl"] / n_active

                if scaler is not None:
                    scaler.unscale_(optimizer)
                gn = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                grad_norm_val = float(gn.item() if hasattr(gn, "item") else gn)
                if math.isfinite(grad_norm_val):
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                else:
                    if scaler is not None:
                        scaler.update()
                    print(f"[WARN step={step}] non-finite grad_norm={grad_norm_val}; skipped optimizer step")
                optimizer.zero_grad(set_to_none=True)
                loss_val, pg_val, kl_val = ep_loss, ep_pg, ep_kl

            scheduler.step()

        state["step"] = step
        cur_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = round(time.time() - t_step, 1)

        log_row: dict[str, Any] = {
            "step": step,
            "prompt_ids": [r.get("id") for r in batch_rows],
            "labels": [r.get("label") for r in batch_rows],
            "kinds": [r.get("kind") for r in batch_rows],
            "rewards": all_rewards,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "skipped": step_skipped,
            "loss": round(loss_val, 5),
            "pg_loss": round(pg_val, 5),
            "kl": round(kl_val, 5),
            "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
            "lr": cur_lr,
            "avg_comp_tokens": round(avg_comp_toks, 1),
            "capped_count": capped_cnt,
            "no_verdict_count": no_verdict_cnt,
            "elapsed_s": elapsed,
        }

        if (args.eval_every > 0 and step % args.eval_every == 0) or step == args.steps:
            eval_metrics = _run_eval_and_save(step)
            log_row["eval"] = eval_metrics

        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(log_row, ensure_ascii=True) + "\n")

        status = "SKIP(0-var)" if step_skipped else f"loss={loss_val:+.4f} kl={kl_val:.4f} gn={grad_norm_val:.2f}"
        print(
            f"step {step:4d}/{args.steps} | {batch_rows[0].get('kind', '?'):11s} "
            f"rew={mean_r:+.2f}±{std_r:.2f} | {status} | toks={avg_comp_toks:.0f} "
            f"cap={capped_cnt} nv={no_verdict_cnt} | {elapsed:.1f}s",
            flush=True,
        )

        if torch.cuda.is_available() and step % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    # Ensure best/ always exists even if val_rows was empty or all eval scores tied at -inf.
    if not (out_dir / "best").exists():
        save_checkpoint(
            model, optimizer, scheduler, scaler, state,
            out_dir / "best",
            tokenizer=tokenizer,
            save_optimizer=False,
        )
    return state


def main(argv=None):
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
