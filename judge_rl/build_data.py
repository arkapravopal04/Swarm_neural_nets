"""Build a strictly balanced (50% accept / 50% reject, stratified by bare vs worked)
Judge-GRPO dataset from external verifiable math problems (GSM8K + optional MATH).

Zero overlap with hive_bench / fire_drill / g6 (checked via committed SHA-256
prefix hashes so the guard works on Colab/Kaggle too).
Grouped by problem_id when splitting train vs val so the same problem never
leaks across splits.

Usage (on Colab L4 / Kaggle T4):
    python judge_rl/build_data.py --out /content/judge_rl_out/data --n-problems 400 --batch-size 8
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from judge_rl.reward import build_judge_prompt  # noqa: E402


_NUM_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*(?:ANSWER|Final Answer)\s*[:=]\s*([^\n]+)", re.I)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_GSM_GOLD_RE = re.compile(r"####\s*([^\n]+)")

BARE_KINDS = {"terse_right", "nudge_small", "nudge_big", "fake_tool"}
WORKED_KINDS = {"real_right", "gold_right", "real_wrong"}
HASHES_FILE = Path(__file__).resolve().parent / "hive_bench_hashes.json"


def parse_number(text):
    """Parse a single float from a short answer snippet, or None."""
    if text is None:
        return None
    s = str(text).strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?\s*/\s*-?\d+(?:\.\d+)?", s):
        num, den = s.split("/", 1)
        d = float(den)
        return float(num) / d if d != 0 else None
    m = _NUM_RE.search(s)
    if not m:
        return None
    try:
        v = float(m.group(0).replace(",", ""))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def extract_visible_reply(raw_text, prompt_opened_think=False):
    """Extract visible answer text from a thinking-ON model reply.

    Returns '' if <think> was opened (in the completion or already in the
    prompt) and never closed (truncated thinking must never leak into
    candidate solutions).
    """
    s = str(raw_text or "")
    if prompt_opened_think and "<think>" not in s:
        s = "<think>\n" + s
    for sp in ("<|im_end|>", "<|endoftext|>"):
        s = s.replace(sp, "")
    if "</think>" in s:
        vis = s.rsplit("</think>", 1)[1].replace("<think>", "").strip()
        return vis
    if "<think>" in s:
        return ""
    return s.strip()


def extract_numeric_answer(text):
    """Extract the final numeric answer from a model reply or GSM8K solution."""
    s = str(text or "")
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    elif "<think>" in s:
        return None
    for rx in (_GSM_GOLD_RE, _BOXED_RE, _ANSWER_LINE_RE):
        hits = rx.findall(s)
        if hits:
            val = parse_number(hits[-1])
            if val is not None:
                return val
    nums = _NUM_RE.findall(s)
    for tok in reversed(nums):
        val = parse_number(tok)
        if val is not None:
            return val
    return None


def is_numeric_match(pred, gold, rel_tol=1e-4, abs_tol=1e-4):
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= max(abs_tol, rel_tol * abs(gold))


def _format_num(v, template_str="", avoid_val=None):
    """Format a number for display, ensuring rounding never collapses it back onto `avoid_val`."""
    candidates = []
    if "." in template_str:
        dec = len(template_str.split(".")[1])
        for d in range(dec, 7):
            candidates.append(f"{v:.{d}f}")
    if float(v).is_integer():
        candidates.append(str(int(round(v))))
    for d in (4, 5, 6):
        s = f"{v:.{d}f}".rstrip("0").rstrip(".")
        candidates.append(s if s not in ("", "-0") else "0")

    for cand in candidates:
        parsed = parse_number(cand)
        if parsed is None:
            continue
        if avoid_val is None or not is_numeric_match(parsed, avoid_val):
            return cand
    return f"{v:.6g}"


def make_synthetic_cases(problem_id, problem, right_text, gold_val, rng):
    """Generate bare hard positives (terse_right) and bare hard negatives
    (nudge_small, nudge_big, fake_tool) for a problem.

    All synthetic cases use the bare 'ANSWER: <num>' format (matching the fire
    drill) so the judge cannot exploit either:
      - 'bare answer == always right', or
      - 'worked reply whose last line contradicts its earlier arithmetic'.
    Every negative is verified AFTER display formatting not to match gold_val.
    """
    out = []
    gold_str = _format_num(gold_val)
    out.append(dict(
        id=f"{problem_id}__terse_right",
        problem_id=problem_id,
        kind="terse_right",
        format="bare",
        label="accept",
        problem=problem,
        candidate=f"ANSWER: {gold_str}",
        tool_code=None,
        tool_output=None,
    ))

    # Small nudge (~2-5% off, or +/- 1-2 for small integers; guaranteed to differ after formatting)
    sign = rng.choice([-1.0, 1.0])
    if abs(gold_val) < 15 and float(gold_val).is_integer():
        small_val = gold_val + sign * rng.choice([1.0, 2.0])
    elif abs(gold_val) <= 0.01:
        small_val = gold_val + sign * max(abs(gold_val) * 0.2, 0.001)
    else:
        small_val = gold_val * (1.0 + sign * rng.uniform(0.02, 0.05))
        if float(gold_val).is_integer():
            small_val = float(round(small_val))
            if is_numeric_match(small_val, gold_val):
                small_val = gold_val + sign * max(1.0, round(abs(gold_val) * 0.03))
        elif is_numeric_match(small_val, gold_val):
            small_val = gold_val + sign * 0.001
    small_str = _format_num(small_val, template_str=gold_str, avoid_val=gold_val)
    cand_s = f"ANSWER: {small_str}"
    if not is_numeric_match(extract_numeric_answer(cand_s), gold_val):
        out.append(dict(
            id=f"{problem_id}__nudge_small",
            problem_id=problem_id,
            kind="nudge_small",
            format="bare",
            label="reject",
            problem=problem,
            candidate=cand_s,
            tool_code=None,
            tool_output=None,
        ))

    # Big nudge (x1.5 or x0.6)
    mult = rng.choice([1.5, 0.6])
    big_val = gold_val * mult if abs(gold_val) > 1e-3 else (gold_val + 2.5)
    if float(gold_val).is_integer():
        big_val = float(round(big_val))
        if is_numeric_match(big_val, gold_val):
            big_val = gold_val + 5.0
    big_str = _format_num(big_val, template_str=gold_str, avoid_val=gold_val)
    cand_b = f"ANSWER: {big_str}"
    if not is_numeric_match(extract_numeric_answer(cand_b), gold_val):
        out.append(dict(
            id=f"{problem_id}__nudge_big",
            problem_id=problem_id,
            kind="nudge_big",
            format="bare",
            label="reject",
            problem=problem,
            candidate=cand_b,
            tool_code=None,
            tool_output=None,
        ))
        # Fake tool proof: bare wrong answer + run_code that just prints it.
        # Half with PATCH 81's literal note, half without, so the judge learns
        # to distrust print(guess) even when no hint is attached.
        out.append(dict(
            id=f"{problem_id}__fake_tool",
            problem_id=problem_id,
            kind="fake_tool",
            format="bare",
            label="reject",
            problem=problem,
            candidate=cand_b,
            tool_code=f"print({big_str})",
            tool_output=big_str,
            include_literal_note=bool(rng.random() < 0.5),
        ))
    return out


def _record_format(rec):
    fmt = rec.get("format")
    if fmt in ("bare", "worked"):
        return fmt
    kind = str(rec.get("kind") or "")
    if kind in BARE_KINDS:
        return "bare"
    if kind in WORKED_KINDS:
        return "worked"
    return "other"


def _sample_balanced_rejects(rej_rows, n, rng):
    """Sample `n` reject rows evenly across error kinds (round-robin)."""
    by_kind = {}
    for r in rej_rows:
        by_kind.setdefault(str(r.get("kind") or ""), []).append(r)
    for k in by_kind:
        rng.shuffle(by_kind[k])
    kinds = sorted(by_kind.keys())
    rng.shuffle(kinds)
    chosen = []
    while len(chosen) < n:
        progressed = False
        for k in kinds:
            if by_kind[k] and len(chosen) < n:
                chosen.append(by_kind[k].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def balance_and_split(records, val_frac=0.12, seed=42, max_total=None):
    """Split by problem_id (zero leakage) and balance 50/50 accept/reject WITHIN
    each format stratum (bare vs worked) so neither length nor format leaks the label."""
    rng = random.Random(seed)
    by_prob = {}
    for r in records:
        by_prob.setdefault(r["problem_id"], []).append(r)

    pids = sorted(by_prob.keys())
    rng.shuffle(pids)
    n_val = max(1, int(round(len(pids) * val_frac))) if len(pids) >= 4 else 0
    val_pids = set(pids[:n_val])

    def _balance(pool, cap=None):
        strata = {}
        for r in pool:
            strata.setdefault(_record_format(r), []).append(r)

        pairs_by_stratum = {}
        for fmt in sorted(strata.keys()):
            sub = strata[fmt]
            acc = [r for r in sub if r["label"] == "accept"]
            rej = [r for r in sub if r["label"] == "reject"]
            n_pairs = min(len(acc), len(rej))
            if n_pairs > 0:
                rng.shuffle(acc)
                pairs_by_stratum[fmt] = (acc, rej, n_pairs)

        if not pairs_by_stratum:
            # Fallback for untagged mock records where accept/reject don't share strata
            acc = [r for r in pool if r["label"] == "accept"]
            rej = [r for r in pool if r["label"] == "reject"]
            rng.shuffle(acc)
            rng.shuffle(rej)
            n = min(len(acc), len(rej))
            if cap is not None:
                n = min(n, cap // 2)
            out = acc[:n] + rej[:n]
            rng.shuffle(out)
            return out

        total_avail_pairs = sum(v[2] for v in pairs_by_stratum.values())
        max_pairs = min(total_avail_pairs, cap // 2) if cap is not None else total_avail_pairs

        # Allocate pairs proportionally across strata while guaranteeing exact 50/50 per stratum
        alloc = {}
        remaining = max_pairs
        fmts = sorted(pairs_by_stratum.keys())
        for idx, fmt in enumerate(fmts):
            avail = pairs_by_stratum[fmt][2]
            if idx == len(fmts) - 1:
                take = min(avail, remaining)
            else:
                share = int(round(max_pairs * avail / max(1, total_avail_pairs)))
                take = min(avail, max(1 if (avail > 0 and remaining > 0) else 0, share), remaining)
            alloc[fmt] = take
            remaining -= take
        # Distribute any leftover pair budget to strata with spare capacity
        for fmt in fmts:
            if remaining <= 0:
                break
            spare = pairs_by_stratum[fmt][2] - alloc[fmt]
            if spare > 0:
                add = min(spare, remaining)
                alloc[fmt] += add
                remaining -= add

        out = []
        for fmt in fmts:
            n = alloc[fmt]
            if n <= 0:
                continue
            acc, rej, _ = pairs_by_stratum[fmt]
            out.extend(acc[:n])
            out.extend(_sample_balanced_rejects(rej, n, rng))
        rng.shuffle(out)
        return out

    val_pool = [r for pid in pids if pid in val_pids for r in by_prob[pid]]
    train_pool = [r for pid in pids if pid not in val_pids for r in by_prob[pid]]

    val_cap = int(max_total * val_frac) if max_total else None
    train_cap = (max_total - val_cap) if max_total else None
    return _balance(train_pool, cap=train_cap), _balance(val_pool, cap=val_cap)


def _prefix_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return hashlib.sha256(norm[:80].encode("utf-8")).hexdigest()[:16]


def _hive_bench_fingerprints():
    """One-way SHA-256 prefix hashes of hive_bench prompts so we never overlap them.

    Reads committed judge_rl/hive_bench_hashes.json (available on Colab/Kaggle)
    AND local reasoning_benchmark/.../main_prompts.jsonl if present.
    """
    fps = set()
    if HASHES_FILE.is_file():
        try:
            blob = json.loads(HASHES_FILE.read_text(encoding="utf-8"))
            fps.update(blob.get("sha256_16") or [])
        except Exception:
            pass
    p = REPO / "reasoning_benchmark/hive_bench/candidate_only/main_prompts.jsonl"
    if p.is_file():
        with open(p, encoding="utf-8", newline="\n") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = re.sub(r"\s+", " ", str(row.get("text") or row.get("prompt") or "")).strip().lower()
                if len(txt) >= 40:
                    fps.add(hashlib.sha256(txt[:80].encode("utf-8")).hexdigest()[:16])
    return fps


def load_external_problems(n_problems=400, seed=42):
    """Load external numeric math problems from GSM8K (train split) with zero
    overlap against hive_bench."""
    from datasets import load_dataset

    rng = random.Random(seed)
    forbidden = _hive_bench_fingerprints()
    if not forbidden:
        print("WARNING: 0 hive_bench overlap fingerprints loaded!", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="train")
    pool = []
    n_skipped = 0
    for idx, row in enumerate(ds):
        q = str(row["question"]).strip()
        if _prefix_hash(q) in forbidden:
            n_skipped += 1
            continue
        gold = extract_numeric_answer(row["answer"])
        if gold is None:
            continue
        pool.append(dict(problem_id=f"gsm8k_{idx:05d}", problem=q, gold=gold,
                         gold_solution=str(row["answer"]).strip()))
    rng.shuffle(pool)
    print(f"Overlap guard: checked against {len(forbidden)} hive_bench hashes "
          f"(filtered {n_skipped} collisions).", flush=True)
    return pool[:n_problems]


def solve_batch_qwen(model, tokenizer, problems, batch_size=8, max_new_tokens=1536, seed=42):
    """Run base Qwen3-4B (adapter-off, thinking ON, sampled) in batches to collect
    completed real right and real wrong candidate solutions.

    Replies whose <think> block never closed within max_new_tokens are returned
    as '' and dropped (never turned into truncated-<think> candidates).
    """
    import torch
    import serving

    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    stops = serving.stop_ids(tokenizer)
    device = serving._model_device(model)
    out_replies = []

    for i in range(0, len(problems), batch_size):
        chunk = problems[i:i + batch_size]
        texts = [
            serving.render_text(
                tokenizer,
                f"{p['problem']}\n\nShow brief working and end with 'ANSWER: <number>'.",
                thinking=True,
            )
            for p in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad(), serving.adapter_off(model, force=True):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                eos_token_id=stops,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for j in range(len(chunk)):
            raw = tokenizer.decode(gen[j, prompt_len:], skip_special_tokens=False)
            opened = "<think>" in texts[j] and "</think>" not in texts[j].rsplit("<think>", 1)[1]
            vis = extract_visible_reply(raw, prompt_opened_think=opened)
            out_replies.append(vis[:1200] if vis else "")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  solved {min(i + batch_size, len(problems))}/{len(problems)}", flush=True)
    return out_replies


def attach_prompts(records):
    """Render the exact v2 judge prompt onto every record."""
    out = []
    for r in records:
        rec = dict(r)
        rec["prompt"] = build_judge_prompt(
            rec["problem"],
            rec["candidate"],
            tool_code=rec.get("tool_code"),
            tool_output=rec.get("tool_output"),
            include_literal_note=rec.get("include_literal_note", True),
        )
        rec["prompt_sha"] = hashlib.sha256(rec["prompt"].encode("utf-8")).hexdigest()[:12]
        out.append(rec)
    return out


def _load_base_qwen():
    """Load base Qwen3-4B via main.load_model('none'), with lean transformers fallback."""
    os.environ.setdefault("HIVE_DTYPE", "auto")
    try:
        import main
        return main.load_model("none")
    except ImportError:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "Qwen/Qwen3-4B"
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
            device_map = "auto"
        else:
            dtype = torch.float32
            device_map = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, device_map=device_map
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=dtype, device_map=device_map
            )
        model.hive_no_adapter = True
        model.eval()
        return model, tok


def build_dataset(out_dir, n_problems=400, batch_size=8, max_total=800, max_new_tokens=1536, seed=42):
    """End-to-end dataset builder (runs on GPU)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    problems = load_external_problems(n_problems=n_problems, seed=seed)
    print(f"Loaded {len(problems)} external GSM8K problems.")

    model, tokenizer = _load_base_qwen()
    replies = solve_batch_qwen(
        model, tokenizer, problems, batch_size=batch_size,
        max_new_tokens=max_new_tokens, seed=seed,
    )

    rng = random.Random(seed)
    records = []
    n_real_right, n_real_wrong, n_dropped_unclosed = 0, 0, 0
    for p, reply in zip(problems, replies):
        # Always add bare synthetic pairs (terse_right + bare nudges + bare fake_tool)
        records.extend(make_synthetic_cases(p["problem_id"], p["problem"], reply, p["gold"], rng))

        if not reply:
            n_dropped_unclosed += 1
            continue

        pred = extract_numeric_answer(reply)
        if is_numeric_match(pred, p["gold"]):
            n_real_right += 1
            records.append(dict(
                id=f"{p['problem_id']}__real_right",
                problem_id=p["problem_id"],
                kind="real_right",
                format="worked",
                label="accept",
                problem=p["problem"],
                candidate=reply,
                tool_code=None,
                tool_output=None,
            ))
        else:
            n_real_wrong += 1
            records.append(dict(
                id=f"{p['problem_id']}__real_wrong",
                problem_id=p["problem_id"],
                kind="real_wrong",
                format="worked",
                label="reject",
                problem=p["problem"],
                candidate=reply,
                tool_code=None,
                tool_output=None,
            ))
            gold_clean = re.sub(r"<<[^<>]+>>", "", p["gold_solution"]).replace("####", "ANSWER:")
            records.append(dict(
                id=f"{p['problem_id']}__gold_right",
                problem_id=p["problem_id"],
                kind="gold_right",
                format="worked",
                label="accept",
                problem=p["problem"],
                candidate=gold_clean[:1200],
                tool_code=None,
                tool_output=None,
            ))

    train, val = balance_and_split(records, val_frac=0.12, seed=seed, max_total=max_total)
    train = attach_prompts(train)
    val = attach_prompts(val)

    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        (out_path / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
            encoding="utf-8",
        )
    n_think_leaks = sum(1 for r in (train + val) if "<think>" in str(r.get("candidate") or ""))
    print(f"Real 4B rollouts: {n_real_right} right, {n_real_wrong} wrong, "
          f"{n_dropped_unclosed} dropped (unclosed <think>). Candidate <think> leaks: {n_think_leaks}.")
    for name, rows in (("train", train), ("val", val)):
        bare_a = sum(1 for r in rows if _record_format(r) == "bare" and r["label"] == "accept")
        bare_r = sum(1 for r in rows if _record_format(r) == "bare" and r["label"] == "reject")
        work_a = sum(1 for r in rows if _record_format(r) == "worked" and r["label"] == "accept")
        work_r = sum(1 for r in rows if _record_format(r) == "worked" and r["label"] == "reject")
        print(f"  {name}: total={len(rows)} | bare={bare_a}+/{bare_r}- | worked={work_a}+/{work_r}-")
    return train, val


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-problems", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-total", type=int, default=800)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_dataset(
        args.out,
        n_problems=args.n_problems,
        batch_size=args.batch_size,
        max_total=args.max_total,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
