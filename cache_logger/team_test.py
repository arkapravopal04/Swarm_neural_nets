"""Can a team of small models beat one, when the split is perfect?

12 made-up jobs of 4 parts, answers worked out by code. In 6 the parts are
separate; in 6 every later part needs the answer of the one before.
  solo  one thinker gets the whole job and 4 x 4,096 tokens to think
  team  one thinker per part, 4,096 tokens each, told the whole job, its own
        part and the answers its team-mates gave (their mistakes included)
Same model (plain Qwen3-4B, thinking on), same sampling, no tools, no boss, no
judge: the split and the joining are done for the team, so this is the most a
hive built this way could get. It says nothing about how well the boss splits.

  python cache_logger/team_test.py make           writes the notebook
  python team_test.py run --card 0 --first solo   one worker on one GPU
  python team_test.py score DIR
"""
import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-4B"
PARTS, CAP, CLOSE_TOKENS = 4, 4096, 400
LEAD = 6            # of 48 parts, set before the run: a smaller lead is not a win
TOO_EASY = 44       # the lone thinker at or above this leaves no room for the team
STOP_NEW_AFTER = 5 * 3600


# ---------------------------------------------------------------- the parts
# Each kind returns (text, answer). `given` is None, or the number that the
# answer of the part before stands for; `ref` is how the text names it.

def _start(given, ref, base, mod):
    """A figure of the part: a plain number, or one built on the last answer."""
    if given is None:
        return base, str(base)
    assert given >= 0, f"negative linked input {given} makes modulo ambiguous"
    return base + given % mod, f"{base} plus the remainder when {ref} is divided by {mod}"


def packing(r, given=None, ref=None):
    items = [(r.randint(3, 14), r.randint(10, 60)) for _ in range(8)]
    a, b = r.sample(range(8), 2)
    cap, cap_text = _start(given, ref, r.randint(24, 32), 7)
    best = max(sum(items[i][1] for i in s) for n in range(9) for s in itertools.combinations(range(8), n)
               if sum(items[i][0] for i in s) <= cap and not {a, b} <= set(s))
    listing = "; ".join(f"{'ABCDEFGH'[i]} {w} kg worth {v}" for i, (w, v) in enumerate(items))
    return (f"A van can carry at most W kg, where W is {cap_text}. The crates are: {listing}. Each crate is taken "
            f"whole or left. Crates {'ABCDEFGH'[a]} and {'ABCDEFGH'[b]} may not travel together. "
            "What is the greatest total worth the van can carry?"), best


def route(r, given=None, ref=None):
    names = "SABCDT"
    while True:
        edges = {(i, j): (r.randint(2, 15), r.randint(1, 6)) for i in range(6) for j in range(i + 1, 6)
                 if j - i <= 3 and r.random() < 0.85}
        base = r.randint(8, 11)
        fuel, fuel_text = _start(given, ref, base, 4)
        paths = []
        for n in range(5):
            for mid in itertools.combinations(range(1, 5), n):
                p = (0, *mid, 5)
                if all(e in edges for e in zip(p, p[1:])):
                    paths.append((sum(edges[e][0] for e in zip(p, p[1:])), sum(edges[e][1] for e in zip(p, p[1:]))))
        ok = [c for c, f in paths if f <= fuel]
        if ok and min(ok) > min(c for c, _ in paths):     # the fuel limit has to matter
            break
    listing = "; ".join(f"{names[i]} to {names[j]}: cost {c}, fuel {f}" for (i, j), (c, f) in sorted(edges.items()))
    return (f"One-way roads: {listing}. A trip from S to T may use at most F units of fuel, where F is {fuel_text}. "
            "What is the lowest total cost of such a trip?"), min(ok)


def queue(r, given=None, ref=None):
    jobs = [[r.randint(2, 7), 0, r.randint(1, 9)] for _ in range(5)]
    total = sum(j[0] for j in jobs)
    for j in jobs:
        j[1] = r.randint(j[0] + 1, max(j[0] + 2, int(total * 0.75)))
    base = r.randint(2, 5)
    rate, rate_text = _start(given, ref, base, 5)
    jobs[0][2] = rate
    best = None
    for order in itertools.permutations(jobs):
        t = cost = 0
        for d, due, p in order:
            t += d
            cost += p * max(0, t - due)
        best = cost if best is None else min(best, cost)
    listing = "; ".join(f"job {i + 1} takes {d} h, due at hour {due}, fine {'R' if i == 0 else p} per hour late"
                        for i, (d, due, p) in enumerate(jobs))
    return (f"One machine does five jobs one after another from hour 0, with no gaps: {listing}. "
            f"R is {rate_text}. In the best order, what is the lowest total fine?"), best


def seating(r, given=None, ref=None):
    who = "ABCDEF"
    a, b, c, d, e, f = r.sample(who, 6)
    k, k_text = _start(given, ref, r.randint(1, 2), 3)
    n = 0
    for p in itertools.permutations(who):
        at = {x: i for i, x in enumerate(p)}
        n += (abs(at[a] - at[b]) != 1 and at[c] < at[d] and abs(at[e] - at[f]) > k)
    return (f"Six people {', '.join(who)} sit in a row of six seats. {a} and {b} are not next to each other. "
            f"{c} sits somewhere to the left of {d}. The seat numbers of {e} and {f} differ by more than K, where K is "
            f"{k_text}. How many seatings are possible?"), n


def counting(r, given=None, ref=None):
    a, b = r.sample([4, 6, 7, 9, 10, 15], 2)
    c, digit = r.choice([8, 11, 14]), r.randint(1, 9)
    top, top_text = _start(given, ref, r.randint(300, 420), 97)
    n = sum((x % a == 0 or x % b == 0) and x % c != 0 and str(digit) not in str(x) for x in range(1, top + 1))
    return (f"Let N be {top_text}. How many whole numbers from 1 to N are divisible by {a} or by {b} (or both), "
            f"are not divisible by {c}, and do not contain the digit {digit}?"), n


def account(r, given=None, ref=None):
    while True:
        start, start_text = _start(given, ref, r.randint(180, 320), 89)
        fee, limit = r.randint(3, 9), r.randint(20, 60)
        moves = [(r.choice(["in", "out", "out"]), r.randint(25, 160)) for _ in range(14)]
        money, refused = start, 0
        for i, (way, x) in enumerate(moves, 1):
            if way == "in":
                money += x + (x // 10 if i % 3 == 0 else 0)
            elif money - x - fee >= limit:
                money -= x + fee
            else:
                refused += 1
                money -= 2 * refused
        if money >= 0:          # whole-number answer, and unambiguous modulo in linked jobs
            break
    listing = ", ".join(f"{i}. {way} {x}" for i, (way, x) in enumerate(moves, 1))
    return (f"An account starts with {start_text}. It handles these moves in order: {listing}. A payment in is added; if "
            f"its position in the list is a multiple of 3, a bonus of one tenth of it, rounded down, is added too. "
            f"A payment out also costs a fee of {fee}; it goes through only if the account would hold at least {limit} "
            "after both, otherwise nothing is paid and the account loses 2 times the number of payments refused so far, "
            "this one included. What does the account hold at the end?"), money


KINDS = {f.__name__: f for f in (packing, route, queue, seating, counting, account)}


def make_jobs(seed=2027):
    r = random.Random(seed)
    jobs = []
    for n in range(12):
        linked = n % 2 == 1
        parts, last = [], None
        # The six kinds in turn, so both halves of the test hold each kind equally often.
        kinds = [list(KINDS)[(n // 2 * 4 + k) % 6] for k in range(PARTS)]
        r.shuffle(kinds)
        for k, kind in enumerate(kinds, 1):
            use = linked and k > 1
            text, answer = KINDS[kind](r, last if use else None, f"the answer to part {k - 1}" if use else None)
            parts.append({"kind": kind, "text": text, "answer": answer})
            last = answer
        jobs.append({"id": f"{'linked' if linked else 'separate'}-{n // 2 + 1}", "linked": linked, "parts": parts})
    return jobs


# ---------------------------------------------------------------- the prompts

def job_text(job):
    return "\n\n".join(f"Part {k}. {p['text']}" for k, p in enumerate(job["parts"], 1))


def solo_prompt(job):
    return (f"This job has {PARTS} parts. Every answer is a whole number.\n\n{job_text(job)}\n\n"
            "Solve every part. End with one line per part, exactly in this form:\n"
            + "\n".join(f"PART {k}: <number>" for k in range(1, PARTS + 1)))


def team_prompt(job, k, earlier):
    known = "".join(f"Part {j}: {'no answer was found' if a is None else a}\n" for j, a in sorted(earlier.items()))
    return (f"This job has {PARTS} parts, shared out in a team. Every answer is a whole number.\n\n{job_text(job)}\n\n"
            + (f"Answers your team-mates found for earlier parts:\n{known}\n" if known else "")
            + f"Solve part {k} only. End with one line, exactly in this form:\nPART {k}: <number>")


_ANS_BODY = (
    r"PART\s*(\d)[^\w-]{0,6}:[^\w-]{0,6}(?:\\boxed\s*\{\s*)?[^\w-]{0,4}"
    r"(-?\d(?:[\d,]*\d)?)(?!(?:\d|,\d))(?:\.0+(?!\d)|(?!\.\d))"
)
_ANS_LINE_RE = re.compile(r"(?m)^\s*(?:[-*>#]\s*)?(?:\*{1,2}|_{1,2})?" + _ANS_BODY, re.IGNORECASE)
_ANS_ANY_RE = re.compile(_ANS_BODY, re.IGNORECASE)


def read_answers(text):
    """{part: number}, the last line for each part, from after the thinking."""
    raw = str(text)
    if "<think>" in raw and "</think>" not in raw:
        return {}
    said = raw.rsplit("</think>", 1)[-1].replace("\u2212", "-")
    out = {}
    for k, v in _ANS_LINE_RE.findall(said):
        out[int(k)] = int(v.replace(",", ""))
    fallback = {}
    for k, v in _ANS_ANY_RE.findall(said):
        fallback[int(k)] = int(v.replace(",", ""))
    for ki, val in fallback.items():
        out.setdefault(ki, val)
    return out


# ---------------------------------------------------------------- the model

def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0}).eval()
    return model, tok


TELL_EVERY = 500


def teller(prompt_len):
    """Prints the pace while a reply is written. It never stops one."""
    import torch
    t0 = time.time()

    def tell(ids, scores, **_):
        n = ids.shape[1] - prompt_len
        if n % TELL_EVERY == 0:
            dt = max(time.time() - t0, 1e-6)
            mem = (f", card memory {torch.cuda.memory_allocated(ids.device) / 2**30:.1f} GB "
                   f"(peak {torch.cuda.max_memory_allocated(ids.device) / 2**30:.1f} GB)"
                   if ids.device.type == "cuda" else "")
            print(f"  {n} tokens, {ids.shape[0]} at once, {n / dt:.1f} a second each{mem}", flush=True)
        return torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    return tell


def _close_prefix(said, forced, expect=None):
    """Continuation prefix when generation hit `cap`, or None if every expected
    part was already answered after </think>."""
    if "</think>" not in said:
        return "\n\nI have run out of room, so I answer now.\n</think>\n\n" + forced
    if expect:
        got = read_answers(said)
        missing = [k for k in expect if k not in got]
        if not missing:
            return None
        return f"\nPART {missing[0]}:"
    return "\n" + forced


def closer(tok, plen, cap, forced, expect, eos):
    """Makes a reply that reaches `cap` stop and answer, inside the same run of
    the model. Reading the long reply again to continue it does not fit on a
    T4: that needs memory that grows with the square of the length."""
    import torch
    queue, done = {}, set()

    def step(ids, scores):
        n = ids.shape[1] - plen
        if n < cap:
            return scores
        if n == cap:
            for i, row in enumerate(ids[:, plen:].tolist()):
                if any(t in eos for t in row):
                    done.add(i)
                    continue
                close = _close_prefix(tok.decode(row, skip_special_tokens=False), forced, expect=expect)
                queue[i] = eos[:1] if close is None else list(tok(close, add_special_tokens=False)["input_ids"])
        out = torch.full_like(scores, float("-inf"))
        for i in range(ids.shape[0]):       # the closing words first, then the likeliest token
            if i in done:
                out[i, eos[-1]] = 0
            else:
                t = queue[i].pop(0) if queue.get(i) else int(scores[i].argmax())
                out[i, t] = 0
                if t in eos:
                    done.add(i)
        return out
    return step


def think(model, tok, prompts, cap, forced, expect=None):
    """One reply per prompt. A thinker that runs out of room is told to stop
    and answer, in the solo and the team runs alike."""
    import gc
    import torch
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    shown = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True) for p in prompts]
    enc = tok(shown, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    plen = enc["input_ids"].shape[1]
    if enc["input_ids"].device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(enc["input_ids"].device)
    try:
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cap + CLOSE_TOKENS, do_sample=True, temperature=0.6, top_p=0.95,
                                 top_k=20, eos_token_id=eos, pad_token_id=eos[-1],
                                 logits_processor=[closer(tok, plen, cap, forced, expect, eos)],
                                 stopping_criteria=[teller(plen)])[:, plen:].tolist()
    finally:
        del enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    rows = []
    for text, new in zip(shown, out):
        new = next((new[:i] for i, t in enumerate(new) if t in eos), new)
        said = tok.decode(new, skip_special_tokens=False)
        opened_think = "<think>" in text.rsplit("<|im_start|>assistant", 1)[-1]
        stored = ("<think>\n" + said) if (opened_think and "<think>" not in said) else said
        rows.append({"text": stored, "tokens": len(new), "capped": len(new) >= cap})
    return rows


def halving(call, prompts, **k):
    """Runs the batch; when the card is full, runs it in two halves."""
    import gc
    import torch
    try:
        return call(prompts, **k)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    print(f"card full with {len(prompts)} at once, trying {len(prompts) // 2}", flush=True)
    m = len(prompts) // 2
    return halving(call, prompts[:m], **k) + halving(call, prompts[m:], **k)


# ---------------------------------------------------------------- the run

def chunks(jobs):
    """The work, in pieces either GPU can take. Both sides of the test use the
    same jobs; the seed goes with the piece, not with the card."""
    half = [[j for j in jobs if j["linked"] == want] for want in (False, True)]
    team = [("team", [j["id"] for j in h[i:i + 3]]) for h in half for i in range(0, len(h), 3)]
    pairs = [j for pair in zip(*half) for j in pair]
    solo = [("solo", [j["id"] for j in pairs[i:i + 2]]) for i in range(0, len(pairs), 2)]
    return team, solo


def run_chunk(arm, group, call):
    if arm == "solo":
        got = halving(call, [solo_prompt(j) for j in group], cap=PARTS * CAP, forced="PART 1:",
                      expect=tuple(range(1, PARTS + 1)))
        return [{"arm": arm, "job": j["id"], "answers": read_answers(g["text"]), "calls": [g]} for j, g in zip(group, got)]
    rows = [{"arm": arm, "job": j["id"], "answers": {}, "calls": []} for j in group]
    for k in range(1, PARTS + 1):
        prompts = [team_prompt(j, k, row["answers"] if j["linked"] else {}) for j, row in zip(group, rows)]
        for row, g in zip(rows, halving(call, prompts, cap=CAP, forced=f"PART {k}:", expect=(k,))):
            row["answers"][k] = read_answers(g["text"]).get(k)
            row["calls"].append(g)
    return rows


def _chunk_seed(name):
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = {j["id"]: j for j in make_jobs()}
    team, solo = chunks(list(jobs.values()))
    order = solo + team[::-1] if args.first == "solo" else team + solo[::-1]    # each card then helps the other
    model, tok = load()
    ready = out / f".ready_{args.card}"
    ready.write_text("ready\n", encoding="utf-8")
    print(f"card {args.card} ready ({MODEL})", flush=True)
    import torch
    try:
        for arm, ids in order:
            name = f"{arm}_{'_'.join(ids)}"
            done = out / f"{name}.json"
            if done.exists():
                continue
            if time.time() - t0 > STOP_NEW_AFTER:
                print("time is up, starting nothing new", flush=True)
                break
            taken = out / f"{name}.taken"
            try:
                os.close(os.open(taken, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            try:
                torch.manual_seed(_chunk_seed(name))
                print(f"starting {name}", flush=True)
                t = time.time()
                rows = run_chunk(arm, [jobs[i] for i in ids], lambda p, **k: think(model, tok, p, **k))
                for row in rows:
                    row["seconds"] = round((time.time() - t) / len(rows), 1)
                tmp = done.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, done)
                print(f"card {args.card} {arm:<5}{', '.join(ids):<40}{time.time() - t:7.0f} s, tokens "
                      f"{[sum(c['tokens'] for c in r['calls']) for r in rows]}", flush=True)
            finally:
                taken.unlink(missing_ok=True)
    finally:
        ready.unlink(missing_ok=True)


# ---------------------------------------------------------------- the score

def score(folder):
    jobs = {j["id"]: j for j in make_jobs()}
    rows = [r for f in sorted(Path(folder).glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    # Read again from the saved text, so a report never rests on an older reading.
    for r in rows:
        said = [read_answers(c["text"]) for c in r["calls"]]
        r["got"] = said[0] if r["arm"] == "solo" else {k: a.get(k) for k, a in enumerate(said, 1)}
        r["right"] = [r["got"].get(k) == p["answer"] for k, p in enumerate(jobs[r["job"]]["parts"], 1)]
        r["tokens"], r["capped"] = sum(c["tokens"] for c in r["calls"]), sum(c["capped"] for c in r["calls"])
    by = {(r["arm"], r["job"]): r for r in rows}
    both = [i for i in jobs if ("solo", i) in by and ("team", i) in by]
    lines = [f"{len(both)} of {len(jobs)} jobs finished by both sides", "",
             f"{'':<22}{'one thinker':>14}{'perfect team':>14}"]

    def total(arm, ids, f):
        return sum(f(by[arm, i]) for i in ids)
    groups = [("separate parts", [i for i in both if not jobs[i]["linked"]]),
              ("linked parts", [i for i in both if jobs[i]["linked"]]), ("all", both)]
    for name, ids in groups:
        lines.append(f"{name + ' right':<22}" + "".join(
            f"{str(total(a, ids, lambda r: sum(r['right']))) + '/' + str(PARTS * len(ids)):>14}" for a in ("solo", "team")))
    lines.append(f"{'whole jobs right':<22}" + "".join(
        f"{str(total(a, both, lambda r: all(r['right']))) + '/' + str(len(both)):>14}" for a in ("solo", "team")))
    lines.append(f"{'tokens used':<22}" + "".join(f"{total(a, both, lambda r: r['tokens']):>14,}" for a in ("solo", "team")))
    lines.append(f"{'ran out of room':<22}" + "".join(
        f"{str(total(a, both, lambda r: r['capped'])) + '/' + str(len(both) * n):>14}" for a, n in (("solo", 1), ("team", PARTS))))
    lines.append(f"{'parts not answered':<22}" + "".join(
        f"{total(a, both, lambda r: sum(r['got'].get(k) is None for k in range(1, PARTS + 1))):>14}" for a in ("solo", "team")))
    s, t = (total(a, both, lambda r: sum(r["right"])) for a in ("solo", "team"))
    sj, tj = (total(a, both, lambda r: all(r["right"])) for a in ("solo", "team"))
    if len(both) < len(jobs):
        verdict = "NOT FINISHED: no verdict"
    elif max(s, t) - min(s, t) >= LEAD and (tj >= sj if t > s else sj >= tj):
        verdict = "THE TEAM WINS" if t > s else "THE LONE THINKER WINS"
    elif s >= TOO_EASY:
        verdict = "TOO EASY: the lone thinker left the team no room to win, make the jobs harder"
    else:
        verdict = f"NO CLEAR DIFFERENCE (a win needs {LEAD} more parts and no fewer whole jobs)"
    lines += ["", verdict, "", f"{'job':<14}{'one thinker':<26}{'perfect team':<26}right answers"]
    for i in both:
        def show(r):
            return " ".join(f"{'' if ok else 'x'}{r['got'].get(k)}" for k, ok in enumerate(r["right"], 1))
        lines.append(f"{i:<14}{show(by['solo', i]):<26}{show(by['team', i]):<26}" + " ".join(str(p["answer"]) for p in jobs[i]["parts"]))
    return "\n".join(lines)


# ---------------------------------------------------------------- the notebook

CELL_1 = """# 1 of 3. One thinker against a perfectly split team, plain Qwen3-4B.
# Before: GPU T4 x2, Internet ON. No dataset and no repo needed. Then: Run All.
!pip -q install transformers==5.22.2 accelerate==1.15.0
from importlib.metadata import version
assert version('transformers') == '5.22.2', 'the install failed (is Internet on?)'
assert version('accelerate') == '1.15.0', 'accelerate install failed (is Internet on?)'
import torch
print(torch.cuda.device_count(), 'GPU(s)')
assert torch.cuda.device_count() >= 1, 'switch the GPU on'"""
CELL_2 = "%%writefile /kaggle/working/team_test.py\n"
CELL_3 = """# 3 of 3. The run and the result. If it stops, run this cell again: finished pieces are kept.
import glob, os, subprocess, sys, time, zipfile, torch
OUT = '/kaggle/working/team_test'
os.makedirs(OUT, exist_ok=True)
for pat in ('/*.taken', '/*.tmp', '/.ready_*'):   # left by a run that was stopped
    for f in glob.glob(OUT + pat):
        os.remove(f)
slots = list(enumerate(('solo', 'team')))[:torch.cuda.device_count()]
log_paths = [f'{OUT}/card{card}.log' for card, _ in slots]
seen = {p: (os.path.getsize(p) if os.path.exists(p) else 0) for p in log_paths}
workers, logs = [], []
t0, n, told = time.time(), -1, 0
try:
    for idx, (card, first) in enumerate(slots):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card),
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   HF_HUB_DISABLE_XET='1', PYTHONUNBUFFERED='1')
        log = open(f'{OUT}/card{card}.log', 'a', encoding='utf-8')
        logs.append(log)
        workers.append(subprocess.Popen(
            [sys.executable, '/kaggle/working/team_test.py', 'run',
             '--card', str(card), '--first', first, '--out', OUT],
            env=env, stdout=log, stderr=log))
        # Stagger card 1 until card 0 finishes downloading and loading weights
        # so the two workers never race on the HF cache or host RAM.
        if idx < len(slots) - 1:
            ready = f'{OUT}/.ready_{card}'
            wait_t0 = time.time()
            while (not os.path.exists(ready)
                   and workers[-1].poll() is None
                   and time.time() - wait_t0 < 900):
                time.sleep(2)
    while any(w.poll() is None for w in workers):
        time.sleep(10)
        done = len(glob.glob(OUT + '/*.json'))
        if done != n:
            n = done
            print(f'{(time.time() - t0) / 60:5.0f} min: {n} of 10 pieces done', flush=True)
        if time.time() - told > 120:         # print new milestones + latest pace line per card
            told = time.time()
            for f in log_paths:
                if not os.path.exists(f):
                    continue
                with open(f, 'rb') as fh:
                    fh.seek(seen[f])
                    chunk = fh.read()
                cut = chunk.rfind(b'\\n')
                if cut < 0:
                    continue
                seen[f] += cut + 1
                raw_lines = chunk[:cut].decode('utf-8', errors='replace').split('\\n')
                lines = [l.rsplit('\\r', 1)[-1] for l in raw_lines if l.rsplit('\\r', 1)[-1].strip()]
                events = [l for l in lines if not (l.startswith('  ') and ' tokens, ' in l)]
                paces = [l for l in lines if l.startswith('  ') and ' tokens, ' in l]
                tag = os.path.splitext(os.path.basename(f))[0]
                for l in events[-8:] + paces[-1:]:
                    print(f'{(time.time() - t0) / 60:5.0f} min: {tag} {l.strip()[:150]}', flush=True)
finally:
    for w in workers:
        if w.poll() is None:
            w.terminate()
    for w in workers:
        if w.poll() is None:
            try:
                w.wait(timeout=10)
            except subprocess.TimeoutExpired:
                w.kill()
                w.wait()
    for log in logs:
        log.close()
failed = [w.returncode for w in workers if w.returncode]
if failed:
    print(f'WARNING: worker(s) exited non-zero: {[w.returncode for w in workers]}', flush=True)
    for f in sorted(glob.glob(OUT + '/*.log')):
        with open(f, encoding='utf-8', errors='replace') as fh:
            print(f, fh.read()[-2500:])
report = subprocess.run(
    [sys.executable, '/kaggle/working/team_test.py', 'score', OUT],
    capture_output=True, text=True, encoding='utf-8', errors='replace')
print(report.stdout, report.stderr[-2000:])
with open(OUT + '/report.txt', 'w', encoding='utf-8') as fh:
    fh.write(report.stdout)
with zipfile.ZipFile('/kaggle/working/team_test.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for pat in ('/*.json', '/*.log', '/report.txt'):
        for f in sorted(glob.glob(OUT + pat)):
            z.write(f, os.path.basename(f))
if failed:
    print('RUN HAD ERRORS (see logs above). Partial results zipped to /kaggle/working/team_test.zip')
else:
    print('download /kaggle/working/team_test.zip, then stop the session')"""


def make(path):
    cells = [{"id": f"cell-{k}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": s.splitlines(keepends=True)}
             for k, s in enumerate((CELL_1, CELL_2 + Path(__file__).read_text(encoding="utf-8"), CELL_3))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("make")
    p = sub.add_parser("run")
    p.add_argument("--card", default="0")
    p.add_argument("--first", choices=("solo", "team"), default="solo")
    p.add_argument("--out", default="team_test")
    sub.add_parser("score").add_argument("folder")
    args = ap.parse_args()
    if args.what == "make":
        make(Path(__file__).parent / "drill" / "team_test_kaggle.ipynb")
    elif args.what == "run":
        run(args)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(score(args.folder))


if __name__ == "__main__":
    main()
