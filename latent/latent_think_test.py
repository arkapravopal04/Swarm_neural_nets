"""Phase 1 training-free latent thinking benchmark on g6 items.

Standalone within latent/: imports only stdlib, torch, kv, and thinker_test helpers.
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv  # noqa: E402
from thinker_test import (  # noqa: E402
    FINISH,
    G6_IDS,
    _append,
    _read_jsonl,
    load_items,
    parse_answer,
)

ARMS = [
    "none",
    "text_cot",
    "raw_16",
    "rms_8",
    "rms_16",
    "rms_32",
    "rms_64",
    "soft_12",
    "soft_16",
    "soft_18",
    "soft_24",
    "soft_32",
    "wa_16",
    "wa_32",
    "handoff_rms_32",
]

_LATENT_MODE_MAP = {
    "raw": "raw",
    "rms": "rms_match",
    "soft": "soft_proj",
    "wa": "wa",
}


def _stop_ids(tok):
    return [
        t
        for t in (
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
        )
        if t is not None
    ]


def _encode(tok, text, device):
    ids = tok.encode(text, add_special_tokens=False)
    return torch.tensor([ids], dtype=torch.long, device=device)


def _parse_latent_arm(arm):
    if "_" not in arm:
        raise ValueError(f"Unknown arm: {arm!r}")
    prefix, steps_str = arm.rsplit("_", 1)
    if prefix not in _LATENT_MODE_MAP or not steps_str.isdigit():
        raise ValueError(f"Unknown arm: {arm!r}")
    return _LATENT_MODE_MAP[prefix], int(steps_str)


def _run_arm(model, tok, item, idx, arm, stop, wa, dev, max_new=1200):
    if arm == "none":
        prompt = (
            f"<|im_start|>user\n{item['text']}{FINISH}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        out_ids, mem = kv.decode(model, None, _encode(tok, prompt, dev), max_new=max_new, stop_ids=stop)
        return tok.decode(out_ids, skip_special_tokens=True), mem.slots, None

    if arm == "text_cot":
        prompt = (
            f"<|im_start|>user\n{item['text']}{FINISH}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        out_ids, mem = kv.decode(model, None, _encode(tok, prompt, dev), max_new=1024, stop_ids=stop)
        reply = tok.decode(out_ids, skip_special_tokens=True)
        if "</think>" not in reply:
            close_text = "\n</think>\n\n"
            more_ids, mem = kv.decode(
                model, mem, _encode(tok, close_text, dev), max_new=max_new, stop_ids=stop
            )
            reply = reply + close_text + tok.decode(more_ids, skip_special_tokens=True)
        return reply, mem.slots, None

    if arm == "handoff_rms_32":
        a_prompt = (
            f"<|im_start|>user\n{item['text']}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        mem, _, _, last_h = kv.run_with_hidden(model, _encode(tok, a_prompt, dev), logits=None)
        mem, stats = kv.think_latent(model, mem, last_h, steps=32, mode="rms_match", inplace=True)
        mem, _, _ = kv.run(
            model, _encode(tok, "\n</think>\n<|im_end|>\n", dev), mem, inplace=True, logits=None
        )
        b_prompt = (
            f"<|im_start|>user\nFrom your work above, give the final answer.{FINISH}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        out_ids, mem = kv.decode(
            model, mem, _encode(tok, b_prompt, dev), max_new=max_new, stop_ids=stop
        )
        return tok.decode(out_ids, skip_special_tokens=True), mem.slots, stats

    mode, steps = _parse_latent_arm(arm)
    prompt = (
        f"<|im_start|>user\n{item['text']}{FINISH}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    mem, _, _, last_h = kv.run_with_hidden(model, _encode(tok, prompt, dev), logits=None)
    ll_k = 5 if (idx < 3 and arm in ("rms_32", "soft_32")) else 0
    mem, stats = kv.think_latent(
        model,
        mem,
        last_h,
        steps=steps,
        mode=mode,
        inplace=True,
        tau=1.0,
        wa=wa,
        logit_lens_k=ll_k,
    )
    close_ids = _encode(tok, "\n</think>\n\n", dev)
    out_ids, mem = kv.decode(model, mem, close_ids, max_new=max_new, stop_ids=stop)
    return tok.decode(out_ids, skip_special_tokens=True), mem.slots, stats


def run_latent_think_test(model, tok, items, out_dir, arms=None, *, max_new=1200, keep_adapter=False):
    arms = list(ARMS) if arms is None else list(arms)
    os.makedirs(out_dir, exist_ok=True)
    dev = next(model.parameters()).device
    stop = _stop_ids(tok)

    done_by_arm = {
        arm: {r["id"] for r in _read_jsonl(os.path.join(out_dir, f"answers_{arm}.jsonl"))}
        for arm in arms
    }

    if keep_adapter:
        adapter_ctx = contextlib.nullcontext()
    else:
        adapter_ctx = (
            model.disable_adapter()
            if hasattr(model, "disable_adapter")
            else contextlib.nullcontext()
        )

    with adapter_ctx, torch.no_grad():
        if any(a.startswith("wa_") for a in arms):
            wa, wa_rel_diff = kv.compute_wa(model, ridge=1e-2)
        else:
            wa, wa_rel_diff = None, None

        for idx, item in enumerate(items):
            iid = item["id"]
            for arm in arms:
                if iid in done_by_arm[arm]:
                    continue
                t0 = time.perf_counter()
                reply, slots, stats = _run_arm(model, tok, item, idx, arm, stop, wa, dev, max_new=max_new)
                dt = time.perf_counter() - t0

                ans, parsed = parse_answer(reply)
                print(f"[{idx + 1}/{len(items)}] {iid} {arm:<15s} slots={slots:4d} parsed={int(parsed)} {dt:5.1f}s ans={ans[:32]!r}", flush=True)
                stats_clean = (
                    {k: v for k, v in stats.items() if k != "logit_lens"}
                    if stats is not None
                    else None
                )

                row = {
                    "id": iid,
                    "answer": ans,
                    "unit": item.get("unit"),
                    "parsed": parsed,
                    "raw_reply": reply,
                    "slots": slots,
                    "seconds": round(dt, 3),
                    "stats": stats_clean,
                }
                _append(os.path.join(out_dir, f"answers_{arm}.jsonl"), row)
                done_by_arm[arm].add(iid)

                if stats and stats.get("logit_lens"):
                    decoded_steps = [
                        {
                            "step": step_idx,
                            "token_ids": top_ids,
                            "tokens": [
                                tok.decode([tid], skip_special_tokens=False) for tid in top_ids
                            ],
                        }
                        for step_idx, top_ids in enumerate(stats["logit_lens"])
                    ]
                    _append(
                        os.path.join(out_dir, "logit_lens_sample.jsonl"),
                        {"id": iid, "arm": arm, "steps": decoded_steps},
                    )

    item_ids = {item["id"] for item in items}
    arm_summary = {}
    for arm in arms:
        rows = [
            r
            for r in _read_jsonl(os.path.join(out_dir, f"answers_{arm}.jsonl"))
            if r["id"] in item_ids
        ]
        n = len(rows)
        if n:
            arm_summary[arm] = {
                "n": n,
                "mean_slots": round(sum(r["slots"] for r in rows) / n, 2),
                "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 3),
                "parsed_rate": round(sum(1 for r in rows if r.get("parsed")) / n, 4),
            }
        else:
            arm_summary[arm] = {
                "n": 0,
                "mean_slots": 0.0,
                "mean_seconds": 0.0,
                "parsed_rate": 0.0,
            }

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if torch.cuda.is_available()
        else 0.0
    )
    meta = {
        "wa_rel_diff": wa_rel_diff,
        "peak_vram_gib": peak_vram_gib,
        "arms": arm_summary,
    }
    with open(os.path.join(out_dir, "latent_think_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class _SmokeTokenizer:
    _SPECIAL = {
        "<|im_end|>": 1,
        "<|endoftext|>": 2,
        "<|im_start|>": 3,
        "<think>": 4,
        "</think>": 5,
    }

    def convert_tokens_to_ids(self, token):
        return self._SPECIAL.get(token)

    def encode(self, text, add_special_tokens=False):
        ids = [10 + (b % 246) for b in text.encode("utf-8")]
        return ids or [10]

    def decode(self, ids, skip_special_tokens=False):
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


def _run_smoke():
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
    model = (
        Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa")
        .to("cpu", torch.float32)
        .eval()
    )
    tok = _SmokeTokenizer()

    smoke_arms = [
        "none",
        "text_cot",
        "raw_16",
        "rms_8",
        "soft_12",
        "soft_16",
        "wa_16",
        "handoff_rms_32",
    ]
    items = [
        {"id": G6_IDS[0], "text": "Compute 2 + 3.", "unit": None},
        {"id": G6_IDS[1], "text": "Compute 7 * 6 s.", "unit": "s"},
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        meta = run_latent_think_test(model, tok, items, tmpdir, arms=smoke_arms, max_new=16)
        for arm in smoke_arms:
            ans_path = os.path.join(tmpdir, f"answers_{arm}.jsonl")
            assert os.path.isfile(ans_path), f"missing {ans_path}"
            rows = _read_jsonl(ans_path)
            assert len(rows) == 2, f"{arm}: expected 2 rows, got {len(rows)}"
            for r in rows:
                for key in ("id", "answer", "unit", "parsed", "raw_reply", "slots", "seconds", "stats"):
                    assert key in r, f"{arm}: missing key {key}"

        meta_path = os.path.join(tmpdir, "latent_think_meta.json")
        assert os.path.isfile(meta_path), f"missing {meta_path}"
        with open(meta_path, encoding="utf-8") as f:
            loaded_meta = json.load(f)
        assert loaded_meta["wa_rel_diff"] is not None
        assert loaded_meta["peak_vram_gib"] == 0.0
        assert set(loaded_meta["arms"].keys()) == set(smoke_arms)
        for arm in smoke_arms:
            assert loaded_meta["arms"][arm]["n"] == 2
        assert meta["arms"] == loaded_meta["arms"]
        print(f"PASS smoke: {len(smoke_arms)} arms x {len(items)} items verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke test")
    args = parser.parse_args()
    if args.smoke:
        _run_smoke()
    else:
        parser.print_help()
