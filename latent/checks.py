"""checks.py -- the gate: three exactness checks on the real model (README "The checks").

run_checks(model, a_ids, b_ids) -> dict with "passed" (all three gate checks)
and one entry per check. A 4th diagnostic (sinks + last 16, re-stamped) is
reported but is not part of the gate.
"""

import contextlib

import torch

if __package__:
    from . import kv
    from .kv import keep, kl, pick_last, restamp, run, run_with_hidden, run_embeds, think_latent, _embed_weight
else:
    import kv
    from kv import keep, kl, pick_last, restamp, run, run_with_hidden, run_embeds, think_latent, _embed_weight

COPY_KL = 1e-3       # check 1: max KL, plus top-1 agreement on every B token
PEEK_DIFF = 1e-2     # check 2: max abs logit diff on B's earlier tokens
RESTAMP_KL = 1e-2    # check 3: max KL after shifting positions by +1000
TOP1_MIN = 0.99      # ids vs embeds: the same forward pass, so near-exact agreement
# Copy and multi-hop compare a separate prefill with a joint one: fp16/bf16 round
# them differently, so one near-tie can flip an argmax while the distributions
# agree (KL is the real test). On a short B, 0.99 would fail on a single flip.
COPY_TOP1_MIN = 0.95


def _model_dtype(model):
    params = getattr(model, "parameters", None)
    if callable(params):
        try:
            p = next(params())
            return getattr(p, "dtype", None)
        except StopIteration:
            return None
    return None


def _thresholds(model):
    if _model_dtype(model) == torch.bfloat16:
        return {"copy_kl": 2e-3, "peek_diff": 5e-2, "restamp_kl": RESTAMP_KL}
    return {"copy_kl": COPY_KL, "peek_diff": PEEK_DIFF, "restamp_kl": RESTAMP_KL}


def _import_serving():
    try:
        import serving
        return serving
    except ModuleNotFoundError:
        import os
        import sys
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        import serving
        return serving


def _top1(x, y):
    return float((x.argmax(-1) == y.argmax(-1)).float().mean())


@torch.no_grad()
def check_latent_step(model, a_ids, b_ids):
    thr = _thresholds(model)
    mem_a, _, _, last_h = run_with_hidden(model, a_ids, logits=None)
    _, lg_ids, _ = run(model, b_ids, mem_a, logits="all")
    E = _embed_weight(model)
    b_emb = E[b_ids.to(E.device)]
    _, lg_emb, _ = run_embeds(model, b_emb, mem_a, logits="all")
    max_kl = float(kl(lg_ids[0], lg_emb[0]).max())
    top1 = float((lg_ids[0].argmax(-1) == lg_emb[0].argmax(-1)).float().mean())
    embeds_max_kl = max_kl < thr["copy_kl"]
    embeds_top1 = top1 >= TOP1_MIN

    m_rms, stats_rms = think_latent(model, mem_a, last_h, steps=8, mode="rms_match")
    m_soft, stats_soft = think_latent(model, mem_a, last_h, steps=8, mode="soft_proj")
    rms_ok = (
        bool(stats_rms["finite"])
        and m_rms.slots == mem_a.slots + 8
        and m_rms.next_pos == mem_a.next_pos + 8
        and stats_rms["e_norm_mean"] > 0.0
    )
    soft_ok = (
        bool(stats_soft["finite"])
        and m_soft.slots == mem_a.slots + 8
        and m_soft.next_pos == mem_a.next_pos + 8
        and stats_soft["e_norm_mean"] > 0.0
    )
    latent_finite = bool(stats_rms["finite"]) and bool(stats_soft["finite"])
    passed = embeds_max_kl and embeds_top1 and rms_ok and soft_ok
    return {
        "embeds_max_kl": max_kl,
        "embeds_top1": top1,
        "latent_finite": latent_finite,
        "latent_slots": m_rms.slots,
        "rms_match_ok": rms_ok,
        "soft_proj_ok": soft_ok,
        "rms_e_norm_mean": stats_rms["e_norm_mean"],
        "soft_e_norm_mean": stats_soft["e_norm_mean"],
        "passed": passed,
    }


@torch.no_grad()
def check_multihop_join(model, a_ids, b_ids, c_ids, d_ids=None):
    """Verify kv.join_many([mem_a, mem_b, mem_c]) matches iterative kv.join."""
    thr = _thresholds(model)
    if d_ids is None:
        d_ids = c_ids
    mem_a, _, _ = run(model, a_ids, logits=None)
    mem_b, _, _ = run(model, b_ids, logits=None)
    mem_c, _, _ = run(model, c_ids, logits=None)

    joined_many = kv.join_many(model, [mem_a, mem_b, mem_c])
    joined_iter = kv.join(model, kv.join(model, mem_a, mem_b), mem_c)

    _, lg_many, _ = run(model, d_ids, joined_many, logits="all")
    _, lg_iter, _ = run(model, d_ids, joined_iter, logits="all")

    max_kl = float(kl(lg_many[0], lg_iter[0].to(lg_many.device)).max())
    top1 = _top1(lg_many[0], lg_iter[0].to(lg_many.device))
    expected_slots = mem_a.slots + mem_b.slots + mem_c.slots
    slots_ok = (
        joined_many.slots == expected_slots
        and joined_many.next_pos == expected_slots
        and torch.equal(joined_many.pos.cpu(), joined_iter.pos.cpu())
    )
    finite = bool(torch.isfinite(lg_many).all())
    passed = finite and slots_ok and (max_kl < thr["copy_kl"]) and (top1 >= COPY_TOP1_MIN)
    return {
        "max_kl": max_kl,
        "top1": top1,
        "slots": joined_many.slots,
        "finite": finite,
        "passed": passed,
    }


@torch.no_grad()
def check_adapter_off_kl(peft_model, base_logits_or_none, ids, *, require_adapter=False):
    """Run ids with adapter disabled and check finiteness and optional KL vs base."""
    serving = _import_serving()
    if serving._is_adapter_merged(peft_model):
        return {
            "finite": False,
            "max_kl": None,
            "merged": True,
            "adapter_loaded": True,
            "passed": False,
        }

    has_disable = hasattr(peft_model, "disable_adapter")
    explicit_no_adapter = bool(getattr(peft_model, "hive_no_adapter", False))
    if require_adapter and not has_disable:
        return {
            "finite": False,
            "max_kl": None,
            "merged": False,
            "adapter_loaded": False,
            "reason": "adapter_not_loaded",
            "passed": False,
        }

    if has_disable or explicit_no_adapter:
        ctx = serving.adapter_off(peft_model, force=True)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        _, lg, _ = run(peft_model, ids, logits="all")

    finite = bool(torch.isfinite(lg).all())
    max_kl = None
    kl_ok = True
    if base_logits_or_none is not None:
        base_lg = base_logits_or_none.float()
        cur_lg = lg.float()
        if base_lg.ndim == 3:
            base_lg = base_lg[0]
        if cur_lg.ndim == 3:
            cur_lg = cur_lg[0]
        max_kl = float(kl(cur_lg, base_lg.to(cur_lg.device)).max())
        kl_ok = max_kl < 1e-4

    return {
        "finite": finite,
        "max_kl": max_kl,
        "kl_checked": base_logits_or_none is not None,
        "merged": False,
        "adapter_loaded": has_disable,
        "passed": finite and kl_ok,
    }


def _toggle_restore_kl(model):
    """Allowed KL between two adapter-OFF passes. GPU kernels need not be
    bit-identical run to run: one fp16 rounding step on a p~0.5 token is
    ~6e-5, one bf16 step ~4e-3. A real leak is adapter-sized (>=1e-3)."""
    dt = _model_dtype(model)
    if dt == torch.bfloat16:
        return 2e-3
    if dt == torch.float16:
        return 1e-4
    return 1e-5


@torch.no_grad()
def check_adapter_toggle(peft_model, ids, *, restore_kl=None, min_effect_kl=None):
    """Run ids adapter OFF, ON, OFF again.

    Proves what the adapter-off check alone cannot: the adapter is live (ON
    differs from OFF), its own logits are finite, and switching it off really
    restores the earlier output (no leak through the disable path).
    """
    serving = _import_serving()
    if serving._is_adapter_merged(peft_model) or not hasattr(peft_model, "disable_adapter"):
        return {"passed": False, "reason": "no switchable adapter"}
    if restore_kl is None:
        restore_kl = _toggle_restore_kl(peft_model)
    with serving.adapter_off(peft_model, force=True):
        _, off1, _ = run(peft_model, ids, logits="all")
    _, on, _ = run(peft_model, ids, logits="all")
    with serving.adapter_off(peft_model, force=True):
        _, off2, _ = run(peft_model, ids, logits="all")
    on_finite = bool(torch.isfinite(on).all())
    off_finite = bool(torch.isfinite(off1).all() and torch.isfinite(off2).all())
    restore = float(kl(off2[0].float(), off1[0].float()).max()) if off_finite else float("inf")
    effect = float(kl(on[0].float(), off1[0].float()).max()) if (on_finite and off_finite) else 0.0
    # The adapter's effect must clear the run-to-run noise floor by a margin,
    # or a dead adapter could pass on kernel noise alone.
    effect_floor = min_effect_kl if min_effect_kl is not None else max(restore_kl, 10.0 * restore)
    passed = on_finite and off_finite and restore < restore_kl and effect > effect_floor
    return {
        "restore_kl_max": restore_kl,
        "effect_kl_floor": effect_floor,
        "adapter_on_finite": on_finite,
        "adapter_off_finite": off_finite,
        "off_restore_max_kl": restore,
        "adapter_effect_max_kl": effect,
        "passed": bool(passed),
    }


@torch.no_grad()
def run_checks(model, a_ids, b_ids, verbose=True):
    thr = _thresholds(model)
    Lb = b_ids.shape[1]
    mem_a, _, _ = run(model, a_ids, logits=None)

    # 1. copy = reading: run(A) then run(B) vs one run(A+B)
    _, lb, _ = run(model, b_ids, mem_a, logits="all")
    _, lab, _ = run(model, torch.cat([a_ids, b_ids], dim=1), logits="all")
    ref = lab[:, -Lb:]
    c1_kl = float(kl(lb[0], ref[0].to(lb.device)).max())
    c1_top1 = _top1(lb[0], ref[0].to(lb.device))
    # fp16/bf16: a separate prefill and a joint one round differently, so a near-tie can
    # flip one argmax while the distributions agree; the KL bound is the real test.
    c1 = {"max_kl": c1_kl, "top1": c1_top1, "passed": c1_kl < thr["copy_kl"] and c1_top1 >= COPY_TOP1_MIN}

    # 2. no peeking: change B's last token, earlier B logits must not move
    b2 = b_ids.clone()
    b2[0, -1] = (b2[0, -1] + 1) % model.config.vocab_size
    _, lb2, _ = run(model, b2, mem_a, logits="all")
    c2_diff = float((lb2[0, :-1] - lb[0, :-1]).abs().max()) if Lb > 1 else 0.0
    c2 = {"max_abs_diff": c2_diff, "passed": c2_diff < thr["peek_diff"]}

    # 3. re-stamp is exact: shift the whole memory by +1000, continue B there
    mem_s = restamp(model, mem_a, start=1000)
    _, lbs, _ = run(model, b_ids, mem_s, logits="all")
    c3_kl = float(kl(lbs[0], lb[0]).max())
    c3 = {"max_kl": c3_kl, "top1": _top1(lbs[0], lb[0]), "passed": c3_kl < thr["restamp_kl"]}

    # latent step check
    c_lat = check_latent_step(model, a_ids, b_ids)

    # multihop join check
    La = a_ids.shape[1]
    mid = max(1, La // 2)
    a1 = a_ids[:, :mid]
    a2 = a_ids[:, mid:] if La > 1 else a_ids
    c_mh = check_multihop_join(model, a1, a2, b_ids, d_ids=b_ids)

    # 4. diagnostic (not gated): sinks + last 16 slots of A, re-stamped, then B
    mem_c = restamp(model, keep(mem_a, pick_last(mem_a, 16)), start=0)
    _, lbc, _ = run(model, b_ids, mem_c, logits="all")
    c4 = {"slots": mem_c.slots, "finite": bool(torch.isfinite(lbc).all()),
          "top1_vs_full": _top1(lbc[0], lb[0]), "max_kl": float(kl(lbc[0], lb[0]).max())}

    res = {
        "passed": c1["passed"] and c2["passed"] and c3["passed"] and c_lat["passed"] and c_mh["passed"],
        "thresholds": thr,
        "copy": c1,
        "no_peek": c2,
        "restamp": c3,
        "latent_step": c_lat,
        "multihop_join": c_mh,
        "cut_last16": c4,
    }
    if verbose:
        print_table(res)
    return res


def print_table(res):
    ok = lambda b: "PASS" if b else "FAIL"
    thr = res.get("thresholds") or {}
    copy_kl = thr.get("copy_kl", COPY_KL)
    peek_diff = thr.get("peek_diff", PEEK_DIFF)
    restamp_kl = thr.get("restamp_kl", RESTAMP_KL)
    c1, c2, c3, c_lat, c_mh, c4 = (
        res["copy"],
        res["no_peek"],
        res["restamp"],
        res["latent_step"],
        res["multihop_join"],
        res["cut_last16"],
    )
    rows = [
        ("1 copy = reading", f"max KL {c1['max_kl']:.2e} (<{copy_kl:g}), top-1 {c1['top1']:.3f} (>={COPY_TOP1_MIN:g})", ok(c1["passed"])),
        ("2 no peeking", f"max |diff| {c2['max_abs_diff']:.2e} (<{peek_diff:g})", ok(c2["passed"])),
        ("3 re-stamp +1000", f"max KL {c3['max_kl']:.2e} (<{restamp_kl:g}), top-1 {c3['top1']:.3f}", ok(c3["passed"])),
        ("latent step", f"embeds max KL {c_lat['embeds_max_kl']:.2e}, top1 {c_lat['embeds_top1']}, "
                        f"finite {c_lat['latent_finite']}, slots {c_lat['latent_slots']}", ok(c_lat["passed"])),
        ("multihop join", f"max KL {c_mh['max_kl']:.2e} (<{copy_kl:g}), top-1 {c_mh['top1']:.3f} (>={COPY_TOP1_MIN:g}), "
                          f"slots {c_mh['slots']}", ok(c_mh["passed"])),
        ("4 sinks+last16 (diag)", f"{c4['slots']} slots, finite {c4['finite']}, top-1 vs full {c4['top1_vs_full']:.3f}, "
                                  f"max KL {c4['max_kl']:.2e}", "info"),
    ]
    print(f"{'check':<24}{'measured':<70}result")
    for name, meas, r in rows:
        print(f"{name:<24}{meas:<70}{r}")
    print(f"GATE: {ok(res['passed'])}")
