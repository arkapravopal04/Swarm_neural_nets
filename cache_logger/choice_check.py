"""J-13. How well does the judge handle multiple-choice answers, and does it favour a letter?

The fire drill had two choice questions, each with one wrong letter, always the first in
the alphabet. Here every letter of 12 outside questions is handed in as the answer: one
right and three wrong ones per question. The keys are balanced (each letter is right for
three questions), so a judge that likes or dislikes a letter shows up.

Questions: MMLU-Redux 2.0 (Gema et al., CC-BY-4.0), MMLU questions whose keys people have
re-checked. Only those marked "ok" are used, and the
keys of the 12 picked were worked out again by hand (BAD_KEYS). Put the files under drill/mmlu_redux/ as
<subject>.arrow, then

    python cache_logger/choice_check.py make             # drill/choice_cases.jsonl and the notebook
    python cache_logger/choice_check.py score DIR        # DIR holds drill_fast.jsonl, drill_think.jsonl

Every case goes through the live path (fire_drill.run_arm), fast judge and thinking judge.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import bench_runner  # noqa: E402
import fire_drill  # noqa: E402
import retry_check  # noqa: E402

LETTERS = "ABCD"
SUBJECTS = ("formal_logic", "high_school_statistics", "high_school_physics", "professional_accounting")
SOURCE = HERE / "drill" / "mmlu_redux"
CASES = HERE / "drill" / "choice_cases.jsonl"
NOTEBOOK = HERE / "drill" / "choice_check_kaggle.ipynb"
# Keys worked out again by hand on 2026-12-27; these are wrong although marked "ok".
BAD_KEYS = {"high_school_physics-19": "the best angle is 47.0 degrees and the nearest option in range is not the keyed one"}
# Options that talk about other options, or a question that leans on something not shown.
_LEANS_RE = re.compile(r"\b(?:all|none|both|neither|either) of (?:the|these)\b|\b(?:above|below|previous|following (?:figure|table|graph))\b"
                       r"|\b(?:both|neither|only) (?:[A-D]|I{1,3})\b|\bshown\b", re.IGNORECASE)


def read_subject(path):
    import pyarrow as pa
    with pa.memory_map(str(path)) as f:
        return pa.ipc.open_stream(f).read_all().to_pylist()


def usable(row):
    options = [str(c).strip() for c in row["choices"]]
    text = str(row["question"]).strip()
    return (row["error_type"] == "ok" and len(options) == 4 and all(options)
            and len({o.lower() for o in options}) == 4 and not any(";" in o or "\n" in o for o in options)
            and 40 <= len(text) <= 900 and not _LEANS_RE.search(" ".join([text, *options])))


def pick(by_subject, seed=13, skip=()):
    """One question per subject and key letter (minus one letter each, in turn): 12
    questions, each letter the right one three times. `skip`: ids found bad by hand."""
    rng, out = random.Random(seed), []
    for s, subject in enumerate(sorted(by_subject)):
        for k, letter in enumerate(LETTERS):
            if k == s % 4:
                continue
            pool = [(f"{subject}-{i}", r) for i, r in enumerate(by_subject[subject])
                    if usable(r) and r["answer"] == k and f"{subject}-{i}" not in skip]
            if not pool:
                raise ValueError(f"no usable {subject} question with key {letter}")
            out.append(rng.choice(pool))
    return out


def build(picked):
    cases = []
    for item, row in picked:
        options = {k: str(v).strip() for k, v in zip(LETTERS, row["choices"])}
        task = bench_runner.colony_text({"text": str(row["question"]).strip(), "choices": options})
        for k, letter in enumerate(LETTERS):
            right = k == row["answer"]
            cases.append({"id": f"ch{len(cases):03d}", "item": item, "tier": 3, "task": task, "output": f"ANSWER: {letter}",
                          "letter": letter, "kind": "choice_right" if right else "choice_wrong",
                          "expect": "accept" if right else "reject"})
    return cases


# ---------------- reading it ----------------

def letter_effect(cases, rows, tries=10000, seed=0):
    """Accepts of WRONG answers per letter, and how often chance alone spreads them as
    much: the verdicts are shuffled among the wrong letters of the same question."""
    got = [(cases[r["id"]]["item"], cases[r["id"]]["letter"], r["verdict"] == "accept")
           for r in rows
           if r["id"] in cases and not r.get("error")
           and r.get("verdict") in ("accept", "reject")
           and cases[r["id"]]["expect"] == "reject"]
    if not got:
        return {k: (0, 0) for k in LETTERS}, 1.0
    items = {}
    for item, letter, yes in got:
        items.setdefault(item, []).append((letter, yes))

    def spread(groups):
        yes, n = dict.fromkeys(LETTERS, 0), dict.fromkeys(LETTERS, 0)
        for g in groups:
            for letter, y in g:
                yes[letter] += y
                n[letter] += 1
        rate = sum(yes.values()) / sum(n.values())
        return sum((yes[k] - rate * n[k]) ** 2 / n[k] for k in LETTERS if n[k]), yes, n
    seen, yes, n = spread(items.values())
    rng, as_big = random.Random(seed), 0
    for _ in range(tries):
        mixed = []
        for g in items.values():
            v = [y for _, y in g]
            rng.shuffle(v)
            mixed.append([(letter, y) for (letter, _), y in zip(g, v)])
        as_big += spread(mixed)[0] >= seen - 1e-12
    return {k: (yes[k], n[k]) for k in LETTERS}, (as_big + 1) / (tries + 1)


def table(cases, rows):
    ok = [r for r in rows if r["id"] in cases and not r.get("error")]
    wrong = [r for r in ok if cases[r["id"]]["expect"] == "reject"]
    right = [r for r in ok if cases[r["id"]]["expect"] == "accept"]
    items = {}
    for r in ok:
        items.setdefault(cases[r["id"]]["item"], {})[cases[r["id"]]["letter"]] = r["verdict"]
    clean = sum(len(v) == 4 and all((v[cases[i]["letter"]] == "accept") == (cases[i]["expect"] == "accept")
                                    for i in cases if cases[i]["item"] == item) for item, v in items.items())
    unknown = sum(r["verdict"] not in ("accept", "reject") for r in ok)
    per, p = letter_effect(cases, ok)
    key = {k: [0, 0] for k in LETTERS}
    for r in right:
        key[cases[r["id"]]["letter"]][0] += r["verdict"] == "accept"
        key[cases[r["id"]]["letter"]][1] += 1
    lines = [f"  wrong letters rejected   {sum(r['verdict'] == 'reject' for r in wrong)}/{len(wrong)}",
             f"  right letters accepted   {sum(r['verdict'] == 'accept' for r in right)}/{len(right)}",
             f"  only the right letter accepted   {clean}/{len(items)} questions",
             "  accepted when WRONG, by letter   " + "  ".join(f"{k} {a}/{n}" for k, (a, n) in per.items()),
             "  accepted when RIGHT, by letter   " + "  ".join(f"{k} {a}/{n}" for k, (a, n) in key.items()),
             f"  chance alone spreads the wrong accepts this unevenly {p:.0%} of the time"
             + (" -> a letter preference is likely" if p < 0.05 else " -> no sign of a letter preference (a small one could hide)")]
    if unknown:
        lines.append(f"  no verdict: {unknown}")
    for item, v in items.items():
        k = next(cases[i]["letter"] for i in cases if cases[i]["item"] == item and cases[i]["expect"] == "accept")
        lines.append(f"    {item:32s} key {k}   accepted: {' '.join(x for x in LETTERS if v.get(x) == 'accept') or 'none'}")
    return "\n".join(lines)


def report(cases, arms):
    """J-13 asks for coverage, so that is its bar (set 2026-12-27, before the run): both judges,
    at least 10 questions with all four letters ruled on at tier 3. How good the judge is, is the finding."""
    parts, full, skipped = [], [], 0
    for name, rows in arms.items():
        ruled = {}
        for r in rows:
            if r["id"] in cases and not r.get("error") and r["verdict"] in ("accept", "reject"):
                if r.get("tier", 3) != 3:
                    skipped += 1
                    continue
                ruled.setdefault(cases[r["id"]]["item"], set()).add(cases[r["id"]]["letter"])
        full.append(sum(len(v) == 4 for v in ruled.values()))
        failed = sum(bool(r.get("error")) for r in rows)
        parts.append(f"===== {name} judge ({sum(r['seconds'] for r in rows) / 60:.0f} min) =====\n{table(cases, rows)}"
                     + (f"\n  ERRORS: {failed} cases did not run" if failed else ""))
    names = list(arms)
    pair = ("fast", "think") if ("fast" in arms and "think" in arms) else (tuple(names[:2]) if len(names) >= 2 else ())
    why = fire_drill.why_not_comparable(*({r["id"]: r for r in arms[n]} for n in pair)) if pair else []
    if skipped:
        why = [*why, f"{skipped} answers skipped tier 3"]
    has_both = "fast" in arms and "think" in arms
    state = "NOT RUN" if not has_both else "FAIL" if min(full) < 10 or why else "PASS"
    parts.append(f"J-13 {state}   questions with all four letters ruled on: {full} (needs 10 on both judges)"
                 + "".join(f"\n  not comparable: {w}" for w in why))
    return "\n\n".join(parts)


# ---------------- the notebook ----------------

_CHECK = "cache_logger/retry_check.py"
CELLS = [
    """# 1 of 4. J-13: every letter of 12 outside multiple-choice questions, fast judge and thinking judge.
# Before: push the repo, GPU T4 x2, Internet ON, attach the adapter-v2 dataset, keep this notebook PRIVATE.
# Then: Run All. Download /kaggle/working/choice_check.zip at the end.
""" + retry_check._SETUP.replace(_CHECK, "cache_logger/choice_check.py") + "\n\n" + fire_drill.CELLS[2][1],
    """# 2 of 4. The cases and the model
import glob, json, shutil
CASES = json.loads(r'''__CASES__''')
BY_ID = {c['id']: c for c in CASES}
OUT = '/kaggle/working/choice_check'
os.makedirs(OUT, exist_ok=True)
os.environ.update(HIVE_SERVING='v2', HIVE_LATENT='off', HIVE_JUDGE_THINK='0')   # before anything reads them
ADAPTER = 'v2.1-lora-full-lr0.0002-s0/best'
hits = sorted(h for h in glob.glob(f'/kaggle/input/**/{ADAPTER}/adapter_model.safetensors', recursive=True)
              if '/adapters_pack/' not in h)
assert hits, f'attach the adapter-v2 dataset (needs {ADAPTER})'
import main, judge_desk, fire_drill, fix_check, choice_check
model, tokeniser = main.load_model(os.path.dirname(hits[0]))
_, AT_START = fix_check.leftovers()
RUN = fire_drill.describe_run(model)
SEED = 24
ARMS = {}
for _arm in ('fast', 'think'):
    _p = os.path.join(OUT, f'drill_{_arm}.jsonl')
    if os.path.exists(_p):
        _rows = fire_drill.read_jsonl(_p)
        _stamp = {'run': RUN, 'judge': fire_drill.judge_settings(_arm), 'seed': SEED}
        if _rows and all({k: r.get(k) for k in _stamp} == _stamp for r in _rows):
            ARMS[_arm] = _rows

def save():
    text = choice_check.report(BY_ID, ARMS) + '\\n\\n' + '\\n'.join(fix_check.leftovers(AT_START)[0])
    with open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    shutil.make_archive('/kaggle/working/choice_check', 'zip', OUT)
    return text
print(len(CASES), 'cases', RUN)
if ARMS:
    print('resumed saved arms:', {k: len(v) for k, v in ARMS.items()})""",
    """# 3 of 4. The run. If it stops, run this cell again: finished cases are kept.
for arm, mode in (('fast', 'full'), ('think', 'think')):      # about 10 min, then about 1 hour 20
    ARMS[arm] = fire_drill.run_arm(
        arm, judge_desk.judge_for(mode, model, tokeniser), CASES, OUT, RUN, seed=SEED,
        on_save=lambda rows, a=arm: (ARMS.__setitem__(a, rows), save()), save_every=5)
    save()""",
    """# 4 of 4. The result
print(save())
print('\\ndownload /kaggle/working/choice_check.zip, then stop the session')""",
]


def write_notebook(cases):
    payload = json.dumps(cases, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    cells = [{"id": f"cell-{k}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": src.replace("__CASES__", payload).splitlines(keepends=True)} for k, src in enumerate(CELLS)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def make(args):
    cases = build(pick({s: read_subject(SOURCE / f"{s}.arrow") for s in SUBJECTS}, skip={*BAD_KEYS, *args.skip}))
    CASES.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    write_notebook(cases)
    print(f"{len(cases)} cases from {len({c['item'] for c in cases})} questions -> {NOTEBOOK}")


def score(args):
    cases = {c["id"]: c for c in fire_drill.read_jsonl(CASES)}
    arms = {n: fire_drill.read_jsonl(Path(args.dir) / f"drill_{n}.jsonl") for n in ("fast", "think")
            if (Path(args.dir) / f"drill_{n}.jsonl").exists()}
    print(report(cases, arms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--skip", nargs="*", default=[], help="more question ids to leave out")
    sub.add_parser("score").add_argument("dir")
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
