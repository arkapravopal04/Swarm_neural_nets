"""latent_bridge.py -- Hive-side runtime configuration and KV Memory bridge.

Provides environment configuration helpers (pure stdlib at import time so
HIVE_LATENT=off incurs zero torch or latent.kv overhead) and the stateless
AgentMemoryBridge facade over latent.kv.
"""

import contextlib
import logging
import math
import os
import sys

_LOG = logging.getLogger(__name__)
NONFINITE_LOGIT_EVENTS: int = 0

# "nothink" is a control, not a latent mode: think() is skipped and decide()
# runs on its prompt alone, with no KV memory. It shows how much of an arm's
# saving comes from thinking less.
VALID_LATENT_MODES = ("off", "kv", "full", "nothink")
VALID_THINK_MODES = ("raw", "rms_match", "soft_proj", "wa")
_ROLE_LATENT_STEPS = {"decomposer": 12, "executor": 16, "verifier": 12}


def get_latent_mode() -> str:
    """Return validated HIVE_LATENT mode (one of VALID_LATENT_MODES)."""
    mode = os.environ.get("HIVE_LATENT", "off").strip().lower() or "off"
    if mode not in VALID_LATENT_MODES:
        raise ValueError(
            f"Invalid HIVE_LATENT={mode!r}; expected one of {VALID_LATENT_MODES}"
        )
    return mode


def get_latent_mode_for_role(role: str) -> str:
    """Return validated HIVE_LATENT mode for `role` (respecting HIVE_LATENT_EXECUTOR_MODE)."""
    base_mode = get_latent_mode()
    if base_mode in ("kv", "full") and (role or "").strip().lower() == "executor":
        raw = os.environ.get("HIVE_LATENT_EXECUTOR_MODE")
        if raw is not None and raw.strip():
            mode = raw.strip().lower()
            if mode not in VALID_LATENT_MODES:
                raise ValueError(
                    f"Invalid HIVE_LATENT_EXECUTOR_MODE={mode!r}; expected one of {VALID_LATENT_MODES}"
                )
            return mode
    return base_mode


def is_latent_enabled() -> bool:
    """True when HIVE_LATENT keeps KV memories ('kv' or 'full')."""
    return get_latent_mode() in ("kv", "full")


def get_latent_steps() -> int:
    """Return validated HIVE_LATENT_STEPS (positive int, default 16)."""
    raw = os.environ.get("HIVE_LATENT_STEPS")
    steps = 16 if (raw is None or not raw.strip()) else int(raw.strip())
    if steps < 1:
        raise ValueError(f"Invalid HIVE_LATENT_STEPS={steps}; must be >= 1")
    return steps


def get_latent_steps_for_role(role: str, *, has_tool_result: bool = False) -> int:
    """Return validated latent steps for `role` (with optional post-tool override)."""
    role_norm = (role or "").strip().lower()
    role_key = f"HIVE_LATENT_STEPS_{role_norm.upper()}" if role_norm else ""
    raw_role = os.environ.get(role_key) if role_key else None
    if raw_role is not None and raw_role.strip():
        base = int(raw_role.strip())
        if base < 1:
            raise ValueError(f"Invalid {role_key}={base}; must be >= 1")
    else:
        raw_base = os.environ.get("HIVE_LATENT_STEPS")
        if raw_base is not None and raw_base.strip():
            base = int(raw_base.strip())
            if base < 1:
                raise ValueError(f"Invalid HIVE_LATENT_STEPS={base}; must be >= 1")
        else:
            base = _ROLE_LATENT_STEPS.get(role_norm, 16)

    if has_tool_result:
        raw_post = os.environ.get("HIVE_LATENT_STEPS_POST_TOOL")
        if raw_post is not None and raw_post.strip():
            post = int(raw_post.strip())
            if post < 1:
                raise ValueError(
                    f"Invalid HIVE_LATENT_STEPS_POST_TOOL={post}; must be >= 1"
                )
            return post
        return min(base, 6)
    return base


def get_latent_think_mode() -> str:
    """Return validated HIVE_LATENT_MODE ('raw', 'rms_match', 'soft_proj', or 'wa')."""
    mode = os.environ.get("HIVE_LATENT_MODE", "soft_proj").strip().lower() or "soft_proj"
    if mode not in VALID_THINK_MODES:
        raise ValueError(
            f"Invalid HIVE_LATENT_MODE={mode!r}; expected one of {VALID_THINK_MODES}"
        )
    return mode


def get_latent_tau() -> float:
    """Return validated HIVE_LATENT_TAU (finite float > 0, default 1.0)."""
    raw = os.environ.get("HIVE_LATENT_TAU")
    tau = 1.0 if (raw is None or not raw.strip()) else float(raw.strip())
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError(f"Invalid HIVE_LATENT_TAU={tau}; must be finite and > 0")
    return tau


def get_latent_topk() -> int | None:
    """Return validated HIVE_LATENT_TOPK (positive int or None; empty or 0 -> None)."""
    raw = os.environ.get("HIVE_LATENT_TOPK")
    if raw is None or not raw.strip():
        return None
    topk = int(raw.strip())
    if topk < 0:
        raise ValueError(f"Invalid HIVE_LATENT_TOPK={topk}; must be >= 0")
    return None if topk == 0 else topk


def get_latent_topp() -> float:
    """Return validated HIVE_LATENT_TOPP (finite float in (0, 1], default 1.0)."""
    raw = os.environ.get("HIVE_LATENT_TOPP")
    topp = 1.0 if (raw is None or not raw.strip()) else float(raw.strip())
    if not math.isfinite(topp) or topp <= 0.0 or topp > 1.0:
        raise ValueError(
            f"Invalid HIVE_LATENT_TOPP={topp}; must be finite and 0 < p <= 1.0"
        )
    return topp


def get_latent_stop_cos() -> float | None:
    """Return validated HIVE_LATENT_STOP_COS (finite float in [-1, 1] or None)."""
    raw = os.environ.get("HIVE_LATENT_STOP_COS")
    if raw is None or not raw.strip():
        return None
    cos = float(raw.strip())
    if not math.isfinite(cos) or cos < -1.0 or cos > 1.0:
        raise ValueError(
            f"Invalid HIVE_LATENT_STOP_COS={cos}; must be finite and -1.0 <= c <= 1.0"
        )
    return cos


def _kv():
    """Lazily import and return latent.kv without top-level import overhead."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    latent_dir = os.path.join(repo_root, "latent")
    for p in (repo_root, latent_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from latent import kv

    return kv


@contextlib.contextmanager
def _adapter_off_ctx(model):
    """Disable LoRA adapters across both PeftModel and bare models.

    Uses serving.adapter_off(..., force=True) whenever the model can toggle
    adapters (or declares hive_no_adapter), and falls back to nullcontext for
    bare models (e.g. Qwen3ForCausalLM in CPU tests) while still rejecting
    in-place merged adapters.
    """
    import serving

    if hasattr(model, "disable_adapter") or getattr(model, "hive_no_adapter", False):
        with serving.adapter_off(model, force=True):
            yield
    elif serving._is_adapter_merged(model):
        raise TypeError(
            "adapter_off requires an unmerged PEFT model; this model's adapter is merged in place"
        )
    else:
        yield


class AgentMemoryBridge:
    """Stateless bridge between Hive agents and latent.kv Memory objects."""

    @staticmethod
    def prefill_seed(model, tok, prompt_text: str):
        """Prefill `prompt_text` with adapter OFF and return (Memory, last_hidden)."""
        import torch

        ids = tok.encode(prompt_text, add_special_tokens=False)
        if not ids:
            raise ValueError("prompt_text encoded to zero tokens")
        kv = _kv()
        ids_tensor = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad(), _adapter_off_ctx(model):
            mem, logits, q, hidden = kv.run_with_hidden(model, ids_tensor, mem=None)
        last_h = hidden[:, -1:, :].detach()
        del logits, q, hidden
        return mem, last_h

    @staticmethod
    def append_text(model, tok, mem, text: str, *, inplace: bool = False):
        """Append `text` onto `mem` (or a clone when inplace=False) with adapter OFF.

        Returns (mem_new, last_hidden), or (mem, None) when `text` is empty or
        encodes to zero tokens.
        """
        if not text:
            return mem, None
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            return mem, None

        import torch

        kv = _kv()
        ids_tensor = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad(), _adapter_off_ctx(model):
            mem_new, logits, q, hidden = kv.run_with_hidden(
                model, ids_tensor, mem=mem, inplace=inplace
            )
        last_h = hidden[:, -1:, :].detach()
        del logits, q, hidden
        return mem_new, last_h

    @staticmethod
    def think_step_latent(
        model,
        mem,
        last_h=None,
        *,
        steps: int | None = None,
        mode: str | None = None,
        tau: float | None = None,
        res_proj=None,
        inplace: bool = True,
        top_k: int | None = None,
        top_p: float | None = None,
        stop_cos: float | None = None,
        min_steps: int = 4,
        logit_lens_k: int = 0,
        return_last_h: bool = False,
    ):
        """Run continuous latent thinking steps on `mem` with adapter OFF."""
        import torch

        if steps is None:
            steps = get_latent_steps()
        if mode is None:
            mode = get_latent_think_mode()
        if tau is None:
            tau = get_latent_tau()
        if top_k is None:
            top_k = get_latent_topk()
        if top_p is None:
            top_p = get_latent_topp()
        if stop_cos is None:
            stop_cos = get_latent_stop_cos()

        kv = _kv()
        with torch.no_grad(), _adapter_off_ctx(model):
            return kv.think_latent(
                model,
                mem,
                last_h,
                steps,
                mode=mode,
                res_proj=res_proj,
                inplace=inplace,
                tau=tau,
                top_k=top_k,
                top_p=top_p,
                stop_cos=stop_cos,
                min_steps=min_steps,
                logit_lens_k=logit_lens_k,
                return_last_h=return_last_h,
            )

    @staticmethod
    def snapshot(mem) -> int:
        """Return current slot count of `mem` (0 if None)."""
        return 0 if mem is None else int(mem.slots)

    @staticmethod
    def rewind(mem, n_slots: int):
        """Return a new Memory containing only the first `n_slots` slots."""
        if mem is None:
            if n_slots < 0:
                raise ValueError(f"n_slots must be >= 0, got {n_slots}")
            return None
        cur_slots = mem.slots
        if n_slots < 0 or n_slots > cur_slots:
            raise ValueError(
                f"n_slots={n_slots} out of range for Memory with {cur_slots} slots"
            )
        if n_slots == cur_slots:
            return mem

        kv = _kv()
        pairs = [
            (k[:, :, :n_slots, :].clone(), v[:, :, :n_slots, :].clone())
            for k, v in kv.cache_layers(mem.cache)
        ]
        new_cache = kv.build_cache(pairs)
        new_pos = mem.pos[:n_slots].clone()
        new_next_pos = int(new_pos[-1].item()) + 1 if n_slots > 0 else 0
        return kv.Memory(new_cache, new_pos, new_next_pos)

    @staticmethod
    def decide_from_memory(
        model,
        tok,
        mem,
        decide_suffix_text: str,
        *,
        adapter_on: bool = True,
        max_new_tokens: int = 400,
        min_new_tokens: int = 4,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        stop_ids: set[int] | None = None,
        stop_check_fn=None,
    ) -> tuple[str, object]:
        """Prefill `decide_suffix_text` onto a clone of `mem` and decode a decision."""
        import torch
        import serving

        suffix_ids = tok.encode(decide_suffix_text, add_special_tokens=False)
        if not suffix_ids:
            raise ValueError("decide_suffix_text encoded to zero tokens")

        kv = _kv()
        work_mem = mem.clone() if mem is not None else None
        stop_set = (
            set(int(s) for s in serving.stop_ids(tok))
            if stop_ids is None
            else set(int(s) for s in stop_ids)
        )
        stop_list = sorted(stop_set)

        ctx = contextlib.nullcontext() if adapter_on else _adapter_off_ctx(model)
        generated_ids: list[int] = []

        try:
            with torch.no_grad(), ctx:
                suffix_tensor = torch.tensor([suffix_ids], dtype=torch.long)
                work_mem, lg, _ = kv.run(model, suffix_tensor, work_mem, inplace=True)

                for step in range(max_new_tokens):
                    step_logits = lg[0].float().cpu()
                    if not torch.isfinite(step_logits).all():
                        global NONFINITE_LOGIT_EVENTS
                        NONFINITE_LOGIT_EVENTS += 1
                        _LOG.warning(
                            "Non-finite logits in decide_from_memory at step=%d (generated=%d, total_events=%d)",
                            step,
                            len(generated_ids),
                            NONFINITE_LOGIT_EVENTS,
                        )
                        raise RuntimeError(
                            f"Non-finite logits encountered in decide_from_memory at step {step}"
                        )
                    if repetition_penalty != 1.0 and repetition_penalty > 0 and generated_ids:
                        step_logits = step_logits.clone()
                        recent = torch.tensor(list(set(generated_ids)), dtype=torch.long)
                        seen = step_logits[recent]
                        step_logits[recent] = torch.where(
                            seen > 0,
                            seen / float(repetition_penalty),
                            seen * float(repetition_penalty),
                        )
                    if (
                        len(generated_ids) < min_new_tokens
                        and stop_list
                        and step_logits.numel() > len(stop_list)
                    ):
                        step_logits = step_logits.clone()
                        step_logits[stop_list] = float("-inf")

                    if not do_sample or temperature <= 0:
                        next_id = int(step_logits.argmax().item())
                    else:
                        probs = (step_logits / float(temperature)).softmax(-1)
                        if top_p < 1.0:
                            sp, si = probs.sort(descending=True)
                            cut = sp.cumsum(-1) - sp >= float(top_p)
                            sp = sp.masked_fill(cut, 0.0)
                            total = sp.sum()
                            if total > 0:
                                next_id = int(
                                    si[torch.multinomial(sp / total, 1)].item()
                                )
                            else:
                                next_id = int(si[0].item())
                        else:
                            if torch.isfinite(probs).all() and probs.sum() > 0:
                                next_id = int(torch.multinomial(probs, 1).item())
                            else:
                                next_id = int(step_logits.argmax().item())

                    if next_id in stop_set and len(generated_ids) >= min_new_tokens:
                        break

                    generated_ids.append(next_id)
                    if step == max_new_tokens - 1:
                        break
                    work_mem, lg, _ = kv.run(
                        model,
                        torch.tensor([[next_id]], dtype=torch.long),
                        work_mem,
                        inplace=True,
                    )

                    if (
                        stop_check_fn is not None
                        and len(generated_ids) >= min_new_tokens
                        and stop_check_fn(generated_ids)
                    ):
                        break
        except BaseException:
            AgentMemoryBridge.free(work_mem)
            raise

        text = tok.decode(generated_ids, skip_special_tokens=True).strip()
        return text, work_mem

    @staticmethod
    def free(mem, *, empty_cache: bool = True) -> None:
        """Explicitly drop tensor references in `mem` and optionally empty CUDA cache."""
        if mem is None:
            return
        cache = getattr(mem, "cache", None)
        if cache is not None:
            for attr in ("layers", "key_cache", "value_cache"):
                seq = getattr(cache, attr, None)
                if isinstance(seq, list):
                    seq.clear()
            setattr(mem, "cache", None)
        if hasattr(mem, "k"):
            setattr(mem, "k", [])
        if hasattr(mem, "v"):
            setattr(mem, "v", [])
        if hasattr(mem, "pos"):
            setattr(mem, "pos", None)
        if hasattr(mem, "next_pos"):
            setattr(mem, "next_pos", 0)

        if empty_cache:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
