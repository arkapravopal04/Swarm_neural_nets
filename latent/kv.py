"""kv.py -- the plumbing for sharing a KV cache between agents.

See README.md for the design and the API contract. Standalone: imports nothing
from the rest of the repo. Batch size 1 everywhere.
"""

import math
import re
from dataclasses import dataclass

import torch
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


def project_latent(h, E, mode="rms_match", *, rms_e=None, tau=1.0, wa=None,
                   top_k=None, top_p=1.0) -> torch.Tensor:
    """Projects hidden state h [..., D] into input embedding space matching E [V, D]."""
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
    if mode == "rms_match":
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        if rms_e is None:
            rms_e = _embed_rms(E)
        return (hf * (rms_e / rms_h)).to(E.dtype)
    if mode == "wa":
        if wa is None:
            raise ValueError("wa matrix required for mode='wa'")
        return torch.matmul(hf, wa.to(hf.device, torch.float32)).to(E.dtype)
    raise ValueError(f"unknown latent mode: {mode!r}")


@torch.no_grad()
def think_latent(model, mem, init_hidden, steps, mode="rms_match", *,
                 inplace=False, tau=1.0, wa=None, logit_lens_k=0,
                 top_k=None, top_p=1.0, stop_cos=None, min_steps=4,
                 return_last_h=False, compute_entropy: bool = False):
    """Runs `steps` continuous latent thinking steps on top of `mem`."""
    if mem is None or init_hidden is None:
        raise ValueError("think_latent requires non-None mem and init_hidden")
    if not inplace:
        mem = mem.clone()
    E = _embed_weight(model)
    rms_e = _embed_rms(E) if mode == "rms_match" else None
    if mode == "wa":
        if wa is None:
            wa, _ = compute_wa(model)
        wa = wa.to(E.device, torch.float32)

    h = init_hidden
    finite = bool(torch.isfinite(h).all())
    h_norms, e_norms, logit_lens_tensors, logit_lens_entropy = [], [], [], []
    steps_executed = 0
    for step in range(steps):
        if not finite:
            break
        h_prev = h
        e = project_latent(h, E, mode=mode, rms_e=rms_e, tau=tau, wa=wa,
                           top_k=top_k, top_p=top_p)
        if not torch.isfinite(e).all():
            finite = False
            break
        mem, lg, h = run_embeds(model, e, mem, inplace=True,
                                logits="last" if logit_lens_k > 0 else None,
                                return_hidden=True)
        steps_executed += 1
        e_norms.append(float(e.float().norm()))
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
        "steps": steps,
        "steps_executed": steps_executed,
        "finite": finite,
        "h_norm_min": min(h_norms) if h_norms else 0.0,
        "h_norm_max": max(h_norms) if h_norms else 0.0,
        "h_norm_last": h_norms[-1] if h_norms else 0.0,
        "e_norm_mean": (sum(e_norms) / len(e_norms)) if e_norms else 0.0,
        "e_norm_max": max(e_norms) if e_norms else 0.0,
        "logit_lens": logit_lens_list,
    }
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
