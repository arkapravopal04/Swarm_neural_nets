"""kv.py -- the plumbing for sharing a KV cache between agents.

See README.md for the design and the API contract. Standalone: imports nothing
from the rest of the repo. Batch size 1 everywhere.
"""

import math
import os
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import DynamicCache
except ImportError:  # pragma: no cover - ancient transformers
    DynamicCache = None

SINKS = 4


# --- cache version shim (copied from probes/_cache_compat.py) -----------------
# 5.x: .layers[i].keys/.values; 4.36+: .key_cache/.value_cache; older: tuples.
# Key layout is stable: [batch, kv_heads, seq, head_dim].

def cache_layers(cache):
    if cache is None:
        return []
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


def build_cache(pairs):
    pairs = [(k, v) for k, v in pairs]
    if DynamicCache is None:
        return tuple(pairs)
    try:
        return DynamicCache(ddp_cache_data=pairs)
    except TypeError:
        pass
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(tuple(pairs))
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        cache.update(k, v, i)
    return cache


def cache_len(cache):
    layers = cache_layers(cache)
    return int(layers[0][0].shape[2]) if layers else 0


# --- Memory -------------------------------------------------------------------

@dataclass
class Memory:
    cache: object                # DynamicCache; keys already RoPE-rotated
    pos: torch.LongTensor        # [slots] position number each slot was written at
    next_pos: int                # where the next token continues

    @property
    def slots(self):
        return cache_len(self.cache)

    def clone(self):
        return Memory(build_cache([(k.clone(), v.clone()) for k, v in cache_layers(self.cache)]),
                      self.pos.clone(), self.next_pos)


# --- model introspection (works on a bare model and a PEFT wrapper) -----------

def _device(model):
    return next(model.parameters()).device


def _embed_weight(model):
    """Input embedding weight [V, D] for bare models and PeftModel wrappers."""
    return model.get_input_embeddings().weight


def _lm_head_weight(model):
    """Output lm_head weight [V, D], falling back to input embeddings if tied/None."""
    out = model.get_output_embeddings()
    if out is not None and getattr(out, "weight", None) is not None:
        return out.weight
    return _embed_weight(model)


def _rotary(model):
    for name, mod in model.named_modules():
        if name.endswith("rotary_emb") and hasattr(mod, "inv_freq"):
            return mod.inv_freq.float(), float(getattr(mod, "attention_scaling", 1.0))
    raise RuntimeError("no *rotary_emb module with inv_freq found")


def _q_norms(model):
    found = []
    for name, mod in model.named_modules():
        if name.endswith("self_attn.q_norm"):
            m = re.search(r"layers\.(\d+)\.", name)
            found.append((int(m.group(1)), mod))
    if not found:
        raise RuntimeError("no *self_attn.q_norm modules found")
    return [mod for _, mod in sorted(found, key=lambda t: t[0])]


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope(x, angle_pos, inv_freq, scale=1.0):
    """Rotates x [..., L, D] (fp32) by angle_pos [L] * inv_freq, rotate_half style."""
    freqs = angle_pos.float()[:, None] * inv_freq.to(x.device)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return x * (emb.cos() * scale) + _rotate_half(x) * (emb.sin() * scale)


# --- run ----------------------------------------------------------------------

def _run_ids(model, ids, mem=None, *, inplace=False, logits="last", capture_q=False,
             chunk=1024, return_hidden=False):
    dev = _device(model)
    ids = ids.to(dev)
    L = ids.shape[1]
    if mem is not None and not inplace:
        mem = mem.clone()
    cache = mem.cache if mem is not None else None
    start = mem.next_pos if mem is not None else 0
    pos_all = torch.arange(start, start + L, device=dev)

    grabbed, hooks = [], []
    if capture_q:
        norms = _q_norms(model)
        grabbed = [[] for _ in norms]
        for i, mod in enumerate(norms):
            # q_norm output is the pre-RoPE query, [1, L, H_q, D]
            hooks.append(mod.register_forward_hook(
                lambda _m, _inp, out, i=i: grabbed[i].append(out.detach().float())))

    outs = []
    last_h = None
    try:
        for s in range(0, L, chunk):
            piece = ids[:, s:s + chunk]
            last_chunk = s + chunk >= L
            keep_n = 0 if logits == "all" else 1
            # position_ids explicit, cache_position never passed: HF then derives
            # cache_position from slot count, so the causal mask follows slot order,
            # which stays right after keep() drops slots or restamp() renumbers them.
            out = model(input_ids=piece, past_key_values=cache, use_cache=True,
                        position_ids=pos_all[s:s + chunk][None], logits_to_keep=keep_n,
                        output_hidden_states=(return_hidden and last_chunk))
            cache = out.past_key_values
            if logits == "all":
                outs.append(out.logits.float())
            elif logits == "last" and last_chunk:
                outs.append(out.logits[:, -1].float())
            if return_hidden and last_chunk:
                last_h = out.hidden_states[-1][:, -1:, :].detach().float().clone()
    finally:
        for h in hooks:
            h.remove()

    old_pos = mem.pos.to(dev) if mem is not None else torch.zeros(0, dtype=torch.long, device=dev)
    new = Memory(cache, torch.cat([old_pos, pos_all]), start + L)
    if mem is not None and inplace:
        mem.cache, mem.pos, mem.next_pos = new.cache, new.pos, new.next_pos
        new = mem

    lg = None
    if logits == "all":
        lg = torch.cat(outs, dim=1)
    elif logits == "last":
        lg = outs[-1]

    q = None
    if capture_q:
        inv_freq, scale = _rotary(model)
        q = []
        for parts in grabbed:
            x = torch.cat(parts, dim=1).transpose(1, 2)          # [1, H_q, L, D]
            q.append(_rope(x, pos_all.to(x.device), inv_freq, scale))
    return new, lg, q, last_h


@torch.no_grad()
def run(model, ids, mem=None, *, inplace=False, logits="last", capture_q=False, chunk=1024):
    """Prefills ids [1, L] on top of mem. Returns (Memory, logits, q); see README."""
    new, lg, q, _ = _run_ids(model, ids, mem, inplace=inplace, logits=logits,
                             capture_q=capture_q, chunk=chunk, return_hidden=False)
    return new, lg, q


@torch.no_grad()
def run_with_hidden(model, ids, mem=None, *, inplace=False, logits="last",
                    capture_q=False, chunk=1024):
    """Like run(), also returning last-layer final-token hidden state [1, 1, D] fp32."""
    return _run_ids(model, ids, mem, inplace=inplace, logits=logits,
                    capture_q=capture_q, chunk=chunk, return_hidden=True)


@torch.no_grad()
def run_embeds(model, embeds, mem=None, *, inplace=False, logits="last", return_hidden=False):
    """Prefills embeds [1, L, D] on top of mem. Returns (Memory, logits, last_h)."""
    emb_w = _embed_weight(model)
    dev = emb_w.device
    embeds = embeds.to(device=dev, dtype=emb_w.dtype)
    L = embeds.shape[1]
    if mem is not None and not inplace:
        mem = mem.clone()
    cache = mem.cache if mem is not None else None
    start = mem.next_pos if mem is not None else 0
    pos_all = torch.arange(start, start + L, device=dev)
    keep_n = 0 if logits == "all" else 1
    out = model(inputs_embeds=embeds, past_key_values=cache, use_cache=True,
                position_ids=pos_all[None], logits_to_keep=keep_n,
                output_hidden_states=return_hidden)

    old_pos = mem.pos.to(dev) if mem is not None else torch.zeros(0, dtype=torch.long, device=dev)
    new = Memory(out.past_key_values, torch.cat([old_pos, pos_all]), start + L)
    if mem is not None and inplace:
        mem.cache, mem.pos, mem.next_pos = new.cache, new.pos, new.next_pos
        new = mem

    lg = None
    if logits == "all":
        lg = out.logits.float()
    elif logits == "last":
        lg = out.logits[:, -1].float()
    last_h = out.hidden_states[-1][:, -1:, :].detach().float().clone() if return_hidden else None
    return new, lg, last_h


# --- latent projection & thinking ---------------------------------------------

def compute_wa(model, ridge=1e-2) -> tuple[torch.Tensor, float]:
    """Ridge-regularized alignment W_a = (Wout^T Wout + ridge*I)^-1 (Wout^T Win) on CPU fp32."""
    wout_raw = _lm_head_weight(model)
    win_raw = _embed_weight(model)
    tied = wout_raw.data_ptr() == win_raw.data_ptr()
    wout = wout_raw.detach().cpu().float()
    gram = wout.T @ wout
    if tied:
        rhs = gram.clone()
    else:
        win = win_raw.detach().cpu().float()
        rhs = wout.T @ win
    eye = torch.eye(wout.shape[1], dtype=torch.float32)
    wa = torch.linalg.solve(gram + ridge * eye, rhs)
    rel_diff = float(torch.linalg.norm(wa - eye) / torch.linalg.norm(eye))
    return wa, rel_diff


def _embed_rms(E, chunk=16384):
    """Mean per-token RMS of embedding matrix E [V, D] in fp32 without a full fp32 copy."""
    total, n = 0.0, E.shape[0]
    for s in range(0, n, chunk):
        part = E[s:s + chunk].detach().float()
        total += float(part.pow(2).mean(dim=-1).sqrt().sum())
    return total / max(n, 1)


def _apply_top_p(sorted_probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Apply nucleus probability cutoff to descending-sorted probabilities."""
    cum_probs = sorted_probs.cumsum(dim=-1)
    mask = (cum_probs - sorted_probs) >= float(top_p)
    mask[..., 0] = False
    masked = sorted_probs.masked_fill(mask, 0.0)
    return masked / masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)


class LatentResProj(nn.Module):
    """Small trainable residual bridge: returns W_proj(x) added onto rms_match(h).

    Initialized near zero so at step 0 `rms_match(h) + res_proj(rms_match(h))`
    stays safely on the input embedding norm shell while learning an output->input
    rotation without any vocabulary softmax bottleneck.
    """

    def __init__(self, hidden_size: int, bottleneck: int | None = None, init_scale: float = 1e-3):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = None if bottleneck is None else int(bottleneck)
        self.init_scale = float(init_scale)
        if self.bottleneck is None:
            self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.down = None
            self.up = None
            if self.init_scale == 0.0:
                nn.init.zeros_(self.proj.weight)
            else:
                nn.init.normal_(
                    self.proj.weight,
                    mean=0.0,
                    std=self.init_scale / math.sqrt(max(1, self.hidden_size)),
                )
        else:
            if self.bottleneck < 1:
                raise ValueError(f"bottleneck must be >= 1, got {self.bottleneck}")
            self.proj = None
            self.down = nn.Linear(self.hidden_size, self.bottleneck, bias=False)
            self.up = nn.Linear(self.bottleneck, self.hidden_size, bias=False)
            nn.init.normal_(
                self.down.weight,
                mean=0.0,
                std=1.0 / math.sqrt(max(1, self.hidden_size)),
            )
            if self.init_scale == 0.0:
                nn.init.zeros_(self.up.weight)
            else:
                nn.init.normal_(
                    self.up.weight,
                    mean=0.0,
                    std=self.init_scale / math.sqrt(max(1, self.bottleneck)),
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.proj.weight if self.proj is not None else self.down.weight
        x_in = x.to(device=w.device, dtype=w.dtype)
        if self.proj is not None:
            out = self.proj(x_in)
        else:
            out = self.up(F.silu(self.down(x_in)))
        return out.to(device=x.device, dtype=x.dtype)


def save_res_proj(res_proj: LatentResProj, directory: str) -> str:
    """Save LatentResProj config and weights to `<directory>/res_proj.pt`."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "res_proj.pt")
    payload = {
        "hidden_size": res_proj.hidden_size,
        "bottleneck": res_proj.bottleneck,
        "init_scale": res_proj.init_scale,
        "state_dict": {k: v.detach().cpu() for k, v in res_proj.state_dict().items()},
    }
    torch.save(payload, path)
    return path


def load_res_proj(directory: str, *, device=None, dtype=None) -> LatentResProj | None:
    """Load `<directory>/res_proj.pt` if present, else return None."""
    path = os.path.join(directory, "res_proj.pt")
    if not os.path.isfile(path):
        return None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    mod = LatentResProj(
        hidden_size=int(payload["hidden_size"]),
        bottleneck=payload.get("bottleneck"),
        init_scale=float(payload.get("init_scale", 1e-3)),
    )
    mod.load_state_dict(payload["state_dict"])
    if device is not None or dtype is not None:
        mod = mod.to(device=device, dtype=dtype)
    return mod


def project_latent(h, E, mode="rms_match", *, rms_e=None, tau=1.0, wa=None,
                   res_proj=None, top_k=None, top_p=1.0) -> torch.Tensor:
    """Projects hidden state h [..., D] into input embedding space matching E [V, D].

    Preserves autograd gradients through `h` (and `res_proj` when `mode='res_proj'`),
    while keeping `rms_e` strictly detached so gradients never flow through `E` for
    norm-matching modes.
    """
    if mode == "raw":
        return h.to(device=E.device, dtype=E.dtype)
    if mode == "soft_proj":
        logits = torch.matmul(h.to(device=E.device, dtype=E.dtype), E.T).float() / float(tau)
        if top_k is not None and 0 < top_k < logits.shape[-1]:
            vals, idx = torch.topk(logits, top_k, dim=-1)
            probs = vals.softmax(dim=-1)
            if 0.0 < top_p < 1.0:
                probs = _apply_top_p(probs, top_p)
            E_sel = E[idx]
            return (probs.unsqueeze(-2) @ E_sel.float()).squeeze(-2).to(E.dtype)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = _apply_top_p(sorted_logits.softmax(dim=-1), top_p)
            probs = torch.zeros_like(logits).scatter_(-1, sorted_idx, sorted_probs)
            return torch.matmul(probs.to(E.dtype), E)
        probs = logits.softmax(dim=-1)
        return torch.matmul(probs.to(E.dtype), E)
    hf = h.to(E.device).float()
    if mode in ("rms_match", "res_proj"):
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        if rms_e is None:
            rms_e_val = _embed_rms(E)
        elif isinstance(rms_e, torch.Tensor):
            rms_e_val = rms_e.detach().to(device=hf.device, dtype=torch.float32)
        else:
            rms_e_val = float(rms_e)
        base = hf * (rms_e_val / rms_h)
        if mode == "rms_match":
            return base.to(E.dtype)
        if res_proj is None:
            raise ValueError("res_proj module/callable required for mode='res_proj'")
        delta = res_proj(base).to(device=base.device, dtype=torch.float32)
        return (base + delta).to(E.dtype)
    if mode == "wa":
        if wa is None:
            raise ValueError("wa matrix required for mode='wa'")
        return torch.matmul(hf, wa.to(hf.device, torch.float32)).to(E.dtype)
    raise ValueError(f"unknown latent mode: {mode!r}")


@torch.no_grad()
def think_latent(model, mem, init_hidden, steps, mode="rms_match", *,
                 inplace=False, tau=1.0, wa=None, res_proj=None, logit_lens_k=0,
                 top_k=None, top_p=1.0, stop_cos=None, min_steps=4,
                 return_last_h=False, compute_entropy: bool = False,
                 ablate: str = "none", ablate_seed: int = 0,
                 override_latents: list[torch.Tensor] | None = None,
                 capture_latents: bool = False):
    """Runs `steps` continuous latent thinking steps on top of `mem`.

    `ablate` / `override_latents` control eval-time sanity ablation:
      - "none": normal latent feedback (unless `override_latents` is supplied)
      - "zero": replace each latent input embedding with zeros (same slots/positions)
      - "shuffle": deterministically permute hidden channels of each latent input
      - `override_latents`: list of precomputed in-distribution latent embeddings from
        a different question (`cross_item` donor control, same manifold/norm, wrong item)
    """
    if mem is None or init_hidden is None:
        raise ValueError("think_latent requires non-None mem and init_hidden")
    if ablate not in ("none", "zero", "shuffle"):
        raise ValueError(f"unknown ablate mode: {ablate!r}; expected 'none', 'zero', or 'shuffle'")
    if override_latents is not None and len(override_latents) < steps:
        raise ValueError(
            f"override_latents length ({len(override_latents)}) < requested steps ({steps})"
        )
    if not inplace:
        mem = mem.clone()
    E = _embed_weight(model)
    rms_e = _embed_rms(E) if mode in ("rms_match", "res_proj") else None
    if mode == "wa":
        if wa is None:
            wa, _ = compute_wa(model)
        wa = wa.to(E.device, torch.float32)

    h = init_hidden
    finite = bool(torch.isfinite(h).all())
    h_norms, e_norms, logit_lens_tensors, logit_lens_entropy = [], [], [], []
    captured: list[torch.Tensor] = []
    steps_executed = 0
    nonfinite_logits = 0
    for step in range(steps):
        if not finite:
            break
        h_prev = h
        if override_latents is not None:
            e = override_latents[step].to(device=E.device, dtype=E.dtype)
        else:
            e = project_latent(h, E, mode=mode, rms_e=rms_e, tau=tau, wa=wa,
                               res_proj=res_proj, top_k=top_k, top_p=top_p)
            if ablate == "zero":
                e = torch.zeros_like(e)
            elif ablate == "shuffle":
                gen = torch.Generator(device="cpu").manual_seed(int(ablate_seed) + step)
                perm = torch.randperm(e.shape[-1], generator=gen).to(e.device)
                e = e[..., perm]
        if capture_latents:
            captured.append(e.detach().float().cpu().clone())
        if not torch.isfinite(e).all():
            finite = False
            break
        mem, lg, h = run_embeds(model, e, mem, inplace=True,
                                logits="last" if logit_lens_k > 0 else None,
                                return_hidden=True)
        steps_executed += 1
        e_norms.append(float(e.float().norm()))
        if lg is not None and not torch.isfinite(lg).all():
            nonfinite_logits += 1
            finite = False
            break
        if not torch.isfinite(h).all():
            finite = False
            break
        h_norms.append(float(h.float().norm()))
        if logit_lens_k > 0 and lg is not None:
            logit_lens_tensors.append(torch.topk(lg[0], logit_lens_k).indices)
            if compute_entropy:
                lp = F.log_softmax(lg[0].float(), dim=-1)
                p = lp.exp()
                ent = float(-(torch.where(p > 0, p * lp, torch.zeros_like(lp))).sum(-1).item())
                logit_lens_entropy.append(ent)
        if stop_cos is not None and (step + 1) >= min_steps:
            cos = F.cosine_similarity(h_prev.float().flatten(1), h.float().flatten(1)).item()
            if cos >= stop_cos:
                break

    logit_lens_list = (
        torch.stack(logit_lens_tensors, dim=0).cpu().tolist()
        if logit_lens_tensors
        else []
    )

    stats = {
        "mode": mode,
        "ablate": "cross_item" if (override_latents is not None and ablate == "none") else ablate,
        "steps": steps,
        "steps_executed": steps_executed,
        "finite": finite,
        "nonfinite_logits": nonfinite_logits,
        "h_norm_min": min(h_norms) if h_norms else 0.0,
        "h_norm_max": max(h_norms) if h_norms else 0.0,
        "h_norm_last": h_norms[-1] if h_norms else 0.0,
        "e_norm_min": min(e_norms) if e_norms else 0.0,
        "e_norm_mean": (sum(e_norms) / len(e_norms)) if e_norms else 0.0,
        "e_norm_max": max(e_norms) if e_norms else 0.0,
        "logit_lens": logit_lens_list,
    }
    if capture_latents:
        stats["captured_latents"] = captured
    if logit_lens_k > 0:
        stats["logit_lens_entropy"] = logit_lens_entropy
    if return_last_h:
        return mem, stats, h
    return mem, stats


# --- cutting and renumbering --------------------------------------------------

def keep(mem, idx):
    """Keeps slots idx (plus the sinks). Positions and next_pos are unchanged."""
    idx = idx.long().cpu()
    sinks = torch.arange(min(SINKS, mem.slots))
    idx = torch.unique(torch.cat([sinks, idx]))                  # sorted, deduped
    pairs = []
    for k, v in cache_layers(mem.cache):
        i = idx.to(k.device)
        pairs.append((k.index_select(2, i), v.index_select(2, i)))
    return Memory(build_cache(pairs), mem.pos[idx.to(mem.pos.device)].clone(), mem.next_pos)


@torch.no_grad()
def restamp(model, mem, start=0):
    """Renumbers slots start..start+slots-1 by re-rotating each key by (new - old)."""
    inv_freq, _ = _rotary(model)
    n = mem.slots
    new_pos = torch.arange(start, start + n, device=mem.pos.device)
    delta = new_pos - mem.pos
    pairs = []
    for k, v in cache_layers(mem.cache):
        # pure rotation (no attention_scaling: the cached keys already carry it)
        k2 = _rope(k.float(), delta.to(k.device), inv_freq).to(k.dtype)
        pairs.append((k2, v.clone()))
    return Memory(build_cache(pairs), new_pos, start + n)


def join(model, a, b):
    """a's slots, then b's re-stamped to continue from a.next_pos. b was built
    without seeing a, so its keys/values carry no cross-links to a (no repair).
    b is renumbered contiguously (any gaps in b close up); a's positions are kept."""
    b = restamp(model, b, start=a.next_pos)
    pairs = [(torch.cat([ka, kb], 2), torch.cat([va, vb], 2))
             for (ka, va), (kb, vb) in zip(cache_layers(a.cache), cache_layers(b.cache))]
    return Memory(build_cache(pairs), torch.cat([a.pos, b.pos.to(a.pos.device)]), b.next_pos)


@torch.no_grad()
def join_many(model, mems):
    """Join a non-empty sequence of Memory objects without mutating any input."""
    mems = list(mems)
    if not mems:
        raise ValueError("join_many requires a non-empty sequence of Memory objects")
    if len(mems) == 1:
        return mems[0].clone()

    all_layers = [cache_layers(m.cache) for m in mems]
    n_layers = 0
    first_non_empty_idx = None
    for idx, layers in enumerate(all_layers):
        if len(layers) > 0:
            n_layers = len(layers)
            first_non_empty_idx = idx
            break
    if n_layers == 0:
        return mems[0].clone()

    pos_dev = mems[0].pos.device
    running_pos = mems[0].next_pos
    deltas = [None]
    pos_parts = [mems[0].pos.to(pos_dev)]
    for m in mems[1:]:
        n = m.slots
        new_p = torch.arange(running_pos, running_pos + n, device=m.pos.device)
        deltas.append(new_p - m.pos)
        pos_parts.append(new_p.to(pos_dev))
        running_pos += n
    new_pos = torch.cat(pos_parts, dim=0)

    inv_freq, _ = _rotary(model)
    pairs = []
    for layer_idx in range(n_layers):
        k_dev = all_layers[first_non_empty_idx][layer_idx][0].device
        v_dev = all_layers[first_non_empty_idx][layer_idx][1].device
        k_list = []
        v_list = []
        for piece_idx, layers in enumerate(all_layers):
            if not layers:
                continue
            k, v = layers[layer_idx]
            if piece_idx > 0 and k.shape[2] > 0:
                k = _rope(k.float(), deltas[piece_idx].to(k.device), inv_freq).to(k.dtype)
            k_list.append(k.to(k_dev))
            v_list.append(v.to(v_dev))
        k_cat = k_list[0].clone() if len(k_list) == 1 else torch.cat(k_list, dim=2)
        v_cat = v_list[0].clone() if len(v_list) == 1 else torch.cat(v_list, dim=2)
        pairs.append((k_cat, v_cat))

    return Memory(build_cache(pairs), new_pos, running_pos)


# --- scoring ------------------------------------------------------------------

@torch.no_grad()
def scores(mem, q, upto=None):
    """Attention of captured queries onto the first `upto` slots, -> [upto].

    q is assumed to come from the last L slots of mem (as run() leaves it), so
    query l sits at slot mem.slots - L + l and is masked from later slots; that
    only matters when those slots fall inside `upto` (build's writer window).
    """
    layers = cache_layers(mem.cache)
    upto = mem.slots if upto is None else upto
    total = None
    for (k, _), ql in zip(layers, q):
        K = k[0, :, :upto].float()                               # [H_kv, S, D]
        H_kv, S, D = K.shape
        H_q, L = ql.shape[1], ql.shape[2]
        g = H_q // H_kv
        Q = ql[0].to(K.device).reshape(H_kv, g * L, D)           # heads h*g..h*g+g-1 share kv head h
        att = Q @ K.transpose(1, 2) / math.sqrt(D)               # [H_kv, g*L, S]
        q_slot = torch.arange(mem.slots - L, mem.slots, device=K.device).repeat(g)
        att = att.masked_fill(torch.arange(S, device=K.device)[None, :] > q_slot[:, None], float("-inf"))
        s = att.softmax(-1).sum(dim=(0, 1))
        s = (s / s.sum()).cpu()
        total = s if total is None else total + s
    return total / len(layers)


def pick_last(mem, n, lo=0):
    return torch.arange(max(lo, mem.slots - n), mem.slots)


def pick_top(s, n, lo=0, pool=0):
    """Top-n slots >= lo by score. pool > 0 max-pools scores over +-pool slots first
    (SnapKV-style), so a chosen token pulls in its neighbours: Qwen splits numbers
    into single digits, and run 1 kept '0.045' of '0.0454'."""
    sub = s[lo:].float()
    if pool > 0 and sub.numel():
        pooled = torch.nn.functional.max_pool1d(sub[None, None], 2 * pool + 1, stride=1,
                                                padding=pool)[0, 0]
        sub = pooled + 1e-6 * sub            # break plateau ties toward the real peak
    top = torch.topk(sub, min(n, sub.numel())).indices + lo
    return torch.sort(top.cpu()).values


def build(model, ids, window=32):
    """Prefills ids; the last `window` tokens run with capture_q to score A's slots."""
    L = ids.shape[1]
    w = min(window, L)
    mem = None
    if L > w:
        mem, _, _ = run(model, ids[:, :L - w], logits=None)
    mem, _, q = run(model, ids[:, L - w:], mem, inplace=True, logits=None, capture_q=True)
    return mem, scores(mem, q)


def reader_scores(model, mem, b_ids):
    """B's ids over a clone of mem; returns B's attention onto mem's slots."""
    ext, _, q = run(model, b_ids, mem, logits=None, capture_q=True)
    return scores(ext, q, upto=mem.slots)


@torch.no_grad()
def scores_per_head(mem, q, upto=None) -> torch.Tensor:
    """Attention mass per (layer, kv_head, slot), -> [n_layers, H_kv, upto] fp32 on CPU.

    Exact Eq. (1) of OBF (arXiv:2604.13349) summed across query heads sharing each
    KV head and across all captured query positions.
    """
    layers = cache_layers(mem.cache)
    upto = mem.slots if upto is None else upto
    per_layer = []
    for (k, _), ql in zip(layers, q):
        K = k[0, :, :upto].float()                               # [H_kv, S, D]
        H_kv, S, D = K.shape
        H_q, L = ql.shape[1], ql.shape[2]
        g = H_q // H_kv
        Q = ql[0].to(K.device).reshape(H_kv, g * L, D)
        att = Q @ K.transpose(1, 2) / math.sqrt(D)               # [H_kv, g*L, S]
        q_slot = torch.arange(mem.slots - L, mem.slots, device=K.device).repeat(g)
        att = att.masked_fill(torch.arange(S, device=K.device)[None, :] > q_slot[:, None], float("-inf"))
        s = att.softmax(-1).sum(dim=1)                           # [H_kv, S]
        per_layer.append(s.cpu())
    return torch.stack(per_layer, dim=0)                         # [n_layers, H_kv, S]


@torch.no_grad()
def reader_scores_detailed(model, mem, b_ids) -> tuple[torch.Tensor, torch.Tensor]:
    """Single forward pass returning both global [S] and per-head [L, H_kv, S] reader scores."""
    ext, _, q = run(model, b_ids, mem, logits=None, capture_q=True)
    head_s = scores_per_head(ext, q, upto=mem.slots)             # [L, H_kv, S]
    layer_sum = head_s.sum(dim=1)                                # [L, S]
    layer_norm = layer_sum / layer_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    global_s = layer_norm.mean(dim=0)                            # [S]
    return global_s, head_s


# --- Orthogonal BackFill (OBF, arXiv:2604.13349) ------------------------------

def _obf_retained_basis(v_keep: torch.Tensor, *, pca_rank: int, span_energy: float, eps: float) -> torch.Tensor:
    """Compute orthonormal basis Q [d, r] for the retained value span in fp32.

    For B < d (matching OBF Eq. 2), uses reduced QR on V_keep^T (dropping only
    numerically zero columns if rank-deficient). When B >= d (e.g. budget >= head_dim),
    exact QR would fill all of R^d and zero out the residual R; when `span_energy < 1.0`,
    we instead protect the dominant singular subspace explaining `span_energy` of V_keep's
    energy (capped at `d - max(pca_rank, 1)`), preserving orthogonality to the strong
    retained signal while keeping orthogonal dimensions available for residual backfill.
    """
    B, d = v_keep.shape
    if B == 0 or d == 0:
        return torch.empty((d, 0), dtype=torch.float32, device=v_keep.device)
    if B < d:
        Q, R_qr = torch.linalg.qr(v_keep.T, mode="reduced")      # Q: [d, B], R_qr: [B, B]
        diag_abs = R_qr.diagonal().abs()
        max_diag = float(diag_abs.max().item()) if diag_abs.numel() else 0.0
        if max_diag <= eps:
            return torch.empty((d, 0), dtype=torch.float32, device=v_keep.device)
        keep_cols = diag_abs > (1e-6 * max_diag)
        if keep_cols.all():
            return Q
        return Q[:, keep_cols]

    # B >= d: full-rank V_keep would span all of R^d.
    if span_energy >= 1.0:
        return torch.eye(d, dtype=torch.float32, device=v_keep.device)
    v_norm = float(v_keep.norm().item())
    if v_norm <= eps:
        return torch.empty((d, 0), dtype=torch.float32, device=v_keep.device)
    vu = v_keep / v_norm
    G = vu.T @ vu
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)                          # ascending
    evals = evals.clamp_min(0.0)
    desc_vals = torch.flip(evals, dims=[0])
    total = float(desc_vals.sum().item())
    if total <= eps:
        return torch.empty((d, 0), dtype=torch.float32, device=v_keep.device)
    cum = torch.cumsum(desc_vals, dim=0) / total
    hit = torch.nonzero(cum >= float(span_energy), as_tuple=False)
    r_energy = int(hit[0].item()) + 1 if hit.numel() else d
    max_r = max(1, d - max(int(pca_rank), 1))
    r = max(1, min(r_energy, max_r))
    return evecs[:, -r:]


def _obf_top_k_right_singular(
    R: torch.Tensor,
    a_del: torch.Tensor,
    k: int,
    *,
    svd_method: str = "gram_eigh",
    n_iter: int = 3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return top-k orthonormal right singular vectors C [k', d] of residual R [N, d]."""
    N, d = R.shape
    k = min(int(k), N, d)
    if k <= 0:
        return torch.empty((0, d), dtype=torch.float32, device=R.device)
    r_norm = float(R.norm().item())
    if r_norm <= eps or not math.isfinite(r_norm):
        return torch.empty((0, d), dtype=torch.float32, device=R.device)
    Ru = R / r_norm

    if svd_method == "exact_svd":
        _, svals, Vh = torch.linalg.svd(Ru, full_matrices=False)
        valid = svals[:k] > 1e-7
        return Vh[:k][valid]

    G = Ru.T @ Ru                                                # [d, d], trace = 1
    G = 0.5 * (G + G.T)
    if svd_method == "gram_eigh":
        evals, evecs = torch.linalg.eigh(G)                      # ascending
        top_vals = evals[-k:]
        top_vecs = evecs[:, -k:]
        valid = top_vals > 1e-12
        return top_vecs[:, valid].T                              # [k', d]

    if svd_method == "subspace_iter":
        # Appendix H of arXiv:2604.13349: deterministic init + thin QR power iteration on G.
        row_scores = a_del.clamp_min(0.0) * Ru.norm(dim=-1)
        top_rows = torch.topk(row_scores, k=min(k, N)).indices
        C0 = Ru[top_rows]                                        # [k, d]
        Q0, R0 = torch.linalg.qr(C0.T, mode="reduced")           # [d, k]
        # Guard degenerate init rows by completing with deterministic basis vectors if needed
        diag_ok = R0.diagonal().abs() > 1e-7
        if not diag_ok.all():
            eye_k = torch.eye(d, dtype=torch.float32, device=R.device)[:, :k]
            Q0, _ = torch.linalg.qr(C0.T + 1e-4 * eye_k, mode="reduced")
        C = Q0.T                                                 # [k, d]
        for _ in range(max(1, int(n_iter))):
            Z = (C @ G).T                                        # [d, k]
            Q_it, _ = torch.linalg.qr(Z, mode="reduced")
            C = Q_it.T
        return C

    raise ValueError(f"unknown svd_method: {svd_method!r}")


def _obf_residual_delta(
    v_keep: torch.Tensor,
    v_del: torch.Tensor,
    a_keep: torch.Tensor,
    a_del: torch.Tensor,
    *,
    pca_rank: int = 4,
    svd_method: str = "gram_eigh",
    n_iter: int = 3,
    span_energy: float = 1.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict]:
    """Compute OBF uniform value injection vector delta [d] in fp32 (Eqs. 2-6)."""
    d = v_keep.shape[-1]
    zero = torch.zeros(d, dtype=torch.float32, device=v_keep.device)
    if pca_rank <= 0 or v_del.shape[0] == 0 or v_keep.shape[0] == 0:
        return zero, {"applied": False, "ivn": 0.0, "demand_ratio": 0.0, "rcr": 0.0}

    sum_a_del = float(a_del.sum().item())
    sum_a_keep = float(a_keep.sum().item())
    if sum_a_del <= eps or not (math.isfinite(sum_a_del) and math.isfinite(sum_a_keep)):
        return zero, {"applied": False, "ivn": 0.0, "demand_ratio": 0.0, "rcr": 0.0}

    Q = _obf_retained_basis(v_keep, pca_rank=pca_rank, span_energy=span_energy, eps=eps)
    if Q.shape[1] > 0:
        R = v_del - (v_del @ Q) @ Q.T                            # Eq. (3)
    else:
        R = v_del

    vdel_sq = float(v_del.pow(2).sum().item())
    r_sq = float(R.pow(2).sum().item())
    rcr = r_sq / (vdel_sq + eps)
    if r_sq <= eps * eps or not math.isfinite(r_sq):
        return zero, {"applied": False, "ivn": 0.0, "demand_ratio": 0.0, "rcr": rcr}

    C = _obf_top_k_right_singular(R, a_del, pca_rank, svd_method=svd_method, n_iter=n_iter, eps=eps)
    if C.shape[0] == 0:
        return zero, {"applied": False, "ivn": 0.0, "demand_ratio": 0.0, "rcr": rcr}

    w = a_del / (sum_a_del + eps)                                # Eq. (4)
    r_bar = (w[:, None] * R).sum(dim=0)                          # [d]
    Delta = (r_bar @ C.T) @ C                                    # Eq. (5)
    alpha = sum_a_del / (sum_a_keep + eps)                       # Eq. (6)
    delta = alpha * Delta

    if not torch.isfinite(delta).all():
        return zero, {"applied": False, "ivn": 0.0, "demand_ratio": alpha, "rcr": rcr, "nonfinite": True}
    return delta, {
        "applied": True,
        "ivn": float(delta.norm().item()),
        "demand_ratio": alpha,
        "rcr": rcr,
    }


@torch.no_grad()
def keep_obf(
    mem,
    scores_in,
    n: int,
    *,
    model=None,
    lo: int | None = None,
    granularity: str = "global",
    pca_rank: int | None = None,
    restamp_slots: bool = False,
    svd_method: str = "gram_eigh",
    n_iter: int = 3,
    span_energy: float = 1.0,
    eps: float = 1e-12,
    return_stats: bool = False,
):
    """Attention-based KV retention with Orthogonal BackFill (OBF, arXiv:2604.13349).

    Non-negotiable invariants preserved:
      - Always keeps `SINKS` (default 4) initial slots completely untouched (no backfill
        injected into sinks, sinks excluded from P_keep / P_del).
      - Pooling is strictly OFF (top-n raw attention mass only).
      - Never mutates caller's `mem`.
      - Keys are unchanged except optional fp32 RoPE re-rotation (`restamp_slots=True`).
      - When `granularity` is `"layer"` or `"head"`, `restamp_slots=True` (with `model`)
        re-rotates each layer/head's kept keys contiguously to `0..M-1` so `Memory.pos`
        remains a clean 1D tensor compatible with `join`, `join_many`, and `decode`.
    """
    if granularity not in ("global", "layer", "head"):
        raise ValueError(f"unknown granularity: {granularity!r}; expected 'global', 'layer', or 'head'")

    S = mem.slots
    lo_eff = min(SINKS if lo is None else int(lo), S)
    n_keep = max(0, int(n))
    layers = cache_layers(mem.cache)
    n_layers = len(layers)

    if pca_rank is None:
        pca_rank = 2 if granularity == "head" else 4
    pca_rank = int(pca_rank)

    # Normalize scores_in to both [S] global and [L, H_kv, S] per-head tensors on CPU fp32.
    s_t = scores_in.detach().float().cpu()
    if s_t.ndim == 1:
        if granularity != "global":
            raise ValueError(
                f"granularity={granularity!r} requires 3D per-head scores [L, H_kv, S] "
                "(from kv.reader_scores_detailed)"
            )
        if s_t.shape[0] != S:
            raise ValueError(f"scores length {s_t.shape[0]} != mem.slots {S}")
        h_kv = int(layers[0][0].shape[1]) if layers else 1
        head_s = s_t[None, None, :].expand(n_layers, h_kv, S)
        global_s = s_t
    elif s_t.ndim == 3:
        if s_t.shape[0] != n_layers or s_t.shape[2] != S:
            raise ValueError(
                f"per-head scores shape {tuple(s_t.shape)} incompatible with "
                f"n_layers={n_layers}, slots={S}"
            )
        head_s = s_t
        layer_sum = head_s.sum(dim=1)
        layer_norm = layer_sum / layer_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        global_s = layer_norm.mean(dim=0)
    else:
        raise ValueError(f"scores_in must be 1D [S] or 3D [L, H_kv, S], got shape {tuple(s_t.shape)}")

    eligible = S - lo_eff
    if eligible <= 0 or n_keep >= eligible:
        # Nothing evicted: return unmutated clone (optionally restamped).
        out_mem = restamp(model, mem, start=0) if (restamp_slots and model is not None) else mem.clone()
        empty_stats = {
            "granularity": granularity,
            "pca_rank": pca_rank,
            "evicted": 0,
            "applied_heads": 0,
            "total_heads": n_layers * (int(layers[0][0].shape[1]) if layers else 0),
            "mean_ivn": 0.0,
            "mean_demand_ratio": 0.0,
            "mean_rcr": 0.0,
        }
        return (out_mem, empty_stats) if return_stats else out_mem

    if restamp_slots and model is None:
        raise ValueError("model is required when restamp_slots=True")
    inv_freq = _rotary(model)[0] if restamp_slots else None

    sinks_idx = torch.arange(lo_eff, dtype=torch.long)
    all_elig = torch.arange(lo_eff, S, dtype=torch.long)
    M = lo_eff + n_keep
    new_pos_cpu = torch.arange(0, M, dtype=torch.long)
    mem_pos_cpu = mem.pos.detach().cpu().long()

    def _select_pair(score_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sub = score_1d[lo_eff:]
        top_rel = torch.topk(sub, k=n_keep).indices
        keep_body = torch.sort(top_rel + lo_eff).values
        mask = torch.ones(eligible, dtype=torch.bool)
        mask[top_rel] = False
        del_body = all_elig[mask]
        return keep_body, del_body

    global_keep_body = global_del_body = None
    if granularity == "global":
        global_keep_body, global_del_body = _select_pair(global_s)

    pairs = []
    ivns, demand_ratios, rcrs = [], [], []
    applied_heads = 0
    total_heads = 0

    for l_idx, (k, v) in enumerate(layers):
        dev = k.device
        k_dtype, v_dtype = k.dtype, v.dtype
        H_kv = int(k.shape[1])
        total_heads += H_kv

        layer_keep_body = layer_del_body = None
        if granularity == "layer":
            layer_keep_body, layer_del_body = _select_pair(head_s[l_idx].sum(dim=0))

        k_out = torch.empty((1, H_kv, M, k.shape[-1]), dtype=k_dtype, device=dev)
        v_out = torch.empty((1, H_kv, M, v.shape[-1]), dtype=v_dtype, device=dev)

        for h_idx in range(H_kv):
            if granularity == "global":
                keep_body, del_body = global_keep_body, global_del_body
            elif granularity == "layer":
                keep_body, del_body = layer_keep_body, layer_del_body
            else:
                keep_body, del_body = _select_pair(head_s[l_idx, h_idx])

            full_idx = torch.cat([sinks_idx, keep_body], dim=0)
            full_idx_dev = full_idx.to(dev)
            k_h = k[0, h_idx].index_select(0, full_idx_dev)      # [M, D]
            v_h = v[0, h_idx].index_select(0, full_idx_dev).clone()

            if restamp_slots:
                delta_pos = (new_pos_cpu - mem_pos_cpu[full_idx]).to(dev)
                k_h = _rope(k_h.float(), delta_pos, inv_freq).to(k_dtype)

            if pca_rank > 0 and del_body.numel() > 0 and keep_body.numel() > 0:
                v_keep_f = v_h[lo_eff:].float()                  # [B, D]
                v_del_f = v[0, h_idx].index_select(0, del_body.to(dev)).float()
                a_h = head_s[l_idx, h_idx]
                a_keep_f = a_h[keep_body].to(dev)
                a_del_f = a_h[del_body].to(dev)
                delta_v, st = _obf_residual_delta(
                    v_keep_f,
                    v_del_f,
                    a_keep_f,
                    a_del_f,
                    pca_rank=pca_rank,
                    svd_method=svd_method,
                    n_iter=n_iter,
                    span_energy=span_energy,
                    eps=eps,
                )
                if st["applied"]:
                    applied_heads += 1
                    ivns.append(st["ivn"])
                    demand_ratios.append(st["demand_ratio"])
                    rcrs.append(st["rcr"])
                    # Eq. (7): inject delta uniformly into non-sink retained values ONLY.
                    v_h[lo_eff:] = (v_keep_f + delta_v[None, :]).to(v_dtype)

            k_out[0, h_idx] = k_h
            v_out[0, h_idx] = v_h

        pairs.append((k_out, v_out))

    pos_dev = mem.pos.device
    if restamp_slots:
        out_pos = new_pos_cpu.to(pos_dev)
        out_next_pos = M
    elif granularity == "global":
        full_global_idx = torch.cat([sinks_idx, global_keep_body], dim=0).to(pos_dev)
        out_pos = mem.pos[full_global_idx].clone()
        out_next_pos = mem.next_pos
    else:
        # Un-restamped per-layer/head selection keeps original RoPE angles and advances
        # downstream queries from mem.next_pos (strictly beyond every retained position).
        out_pos = new_pos_cpu.to(pos_dev)
        out_next_pos = mem.next_pos

    out_mem = Memory(build_cache(pairs), out_pos, out_next_pos)
    stats = {
        "granularity": granularity,
        "pca_rank": pca_rank,
        "evicted": int(eligible - n_keep),
        "applied_heads": applied_heads,
        "total_heads": total_heads,
        "mean_ivn": (sum(ivns) / len(ivns)) if ivns else 0.0,
        "mean_demand_ratio": (sum(demand_ratios) / len(demand_ratios)) if demand_ratios else 0.0,
        "mean_rcr": (sum(rcrs) / len(rcrs)) if rcrs else 0.0,
    }
    return (out_mem, stats) if return_stats else out_mem


@torch.no_grad()
def compress_obf(
    model,
    mem,
    b_ids,
    n: int,
    *,
    granularity: str = "layer",
    pca_rank: int | None = None,
    restamp_slots: bool = True,
    svd_method: str = "gram_eigh",
    n_iter: int = 3,
    span_energy: float = 1.0,
    return_stats: bool = False,
):
    """One-shot reader-guided Orthogonal BackFill compression on a Memory."""
    _, head_s = reader_scores_detailed(model, mem, b_ids)
    return keep_obf(
        mem,
        head_s,
        n,
        model=model,
        lo=SINKS,
        granularity=granularity,
        pca_rank=pca_rank,
        restamp_slots=restamp_slots,
        svd_method=svd_method,
        n_iter=n_iter,
        span_energy=span_energy,
        return_stats=return_stats,
    )


# --- decoding -----------------------------------------------------------------

@torch.no_grad()
def decode(model, mem, ids, max_new, stop_ids, temperature=0.0, top_p=1.0, seed=0):
    """Prefills ids on a clone of mem (or fresh if mem is None), then 1 token per step.

    Returned ids exclude the stop token. The returned Memory holds ids plus every
    returned token (the stop token is not fed in).
    """
    stop = set(int(s) for s in stop_ids)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mem, lg, _ = run(model, ids, mem)
    out = []
    for _ in range(max_new):
        if temperature == 0:
            tok = int(lg[0].argmax())
        else:
            probs = (lg[0].float().cpu() / temperature).softmax(-1)
            sp, si = probs.sort(descending=True)
            cut = sp.cumsum(-1) - sp >= top_p                    # keep the smallest set reaching top_p
            sp = sp.masked_fill(cut, 0.0)
            tok = int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])
        if tok in stop:
            break
        out.append(tok)
        mem, lg, _ = run(model, torch.tensor([[tok]]), mem, inplace=True)
    return out, mem


def kl(logits_p, logits_q):
    """Per-row KL(softmax p || softmax q), float32."""
    lp = torch.log_softmax(logits_p.float(), dim=-1)
    lq = torch.log_softmax(logits_q.float().to(lp.device), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1)
