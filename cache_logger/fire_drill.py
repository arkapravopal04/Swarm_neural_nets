"""Fire drill for the tier-3 judge: plant known errors, see how many it catches.

Two steps, both local (no GPU):

    python cache_logger/fire_drill.py make    # builds cache_logger/drill/drill_cases.jsonl
                                              # and the Kaggle notebook that runs them
    python cache_logger/fire_drill.py score results.jsonl   # after the Kaggle run

`make` takes final answers the grader marks RIGHT (from the gate runs' answers.jsonl,
plus the single thinker's answers for tier-3/4 items the gates never got right),
and from each one builds:
    control       the right answer, unchanged (judge should accept)
    nudge_small   main number moved ~2%: close but wrong
    nudge_big     main number x1.5
    fake_tool     the x1.5 answer, plus a run_code that just prints it (the T4-14 trick)
    swap_choice   choice items: the right letter swapped for another
    wrong_method  a wrong answer the hive really gave for this item, if there is one
Every broken case is checked with hive_grader: it must grade 0, or it is dropped.
Answer keys stay here: the cases file holds questions and answers, no keys.

`score` reports, per kind of break, how many the judge rejected (caught), and how
many controls it rejected (false alarms).
"""
import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import bench_runner  # noqa: E402
import hive_grader  # noqa: E402

PROMPTS = REPO / "reasoning_benchmark/hive_bench/candidate_only/main_prompts.jsonl"

DRILL = HERE / "drill"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def score_of(problem, answer):
    try:
        return hive_grader.grade_detail(problem, answer, False, unit=problem.get("unit"))["score"]
    except Exception:
        return None


def collect_answers(problems):
    """{item: {"right": [answers], "wrong": [answers]}} for tier-3/4 non-rubric items."""
    gates = sorted(glob.glob(str(REPO / "adapters/gates_*/gates/*/answers.jsonl")))
    thinker = [str(REPO / "probe_results/answers_think_keyfix.jsonl")]
    found = defaultdict(lambda: {"right": [], "wrong": [], "src": None})
    for path in gates + thinker:
        if not Path(path).exists():
            continue
        is_thinker = path in thinker
        for r in read_jsonl(path):
            p = problems.get(r.get("id"))
            ans = str(r.get("answer") or "").strip()
            if not p or str(p["tier"]) not in ("3", "4") or p["answer_type"] == "rubric":
                continue
            if not ans or len(ans) > 400 or "</think>" in ans or ans.startswith("["):
                continue
            ans = tidy(ans)
            s = score_of(p, ans)
            slot = found[r["id"]]
            if s == 1.0 and ans not in slot["right"]:
                # gate answers first; thinker only for items the gates never got right
                if is_thinker and slot["right"]:
                    continue
                slot["right"].append(ans)
                slot["src"] = slot["src"] or ("thinker" if is_thinker else "gates")
            elif s == 0.0 and not is_thinker and ans not in slot["wrong"]:
                slot["wrong"].append(ans)
    return found


def tidy(ans):
    """The thinker's JSON-shaped answers ({"answer": 0.89}) become plain 'ANSWER: 0.89'."""
    if ans.startswith("{"):
        try:
            return f"ANSWER: {json.loads(ans)['answer']}"
        except (ValueError, KeyError, TypeError):
            pass
    return ans


def main_number(answer, key):
    """(start, end, value) of the number in the answer closest to the key."""
    best = None
    for m in NUM.finditer(answer):
        v = float(m.group())
        gap = abs(v - key) / max(abs(key), 1e-9)
        if best is None or gap < best[0]:
            best = (gap, m.start(), m.end(), v)
    return None if best is None or best[0] > 0.01 else best[1:]


def replace_number(answer, span, new_value):
    start, end, old = span
    text = answer[start:end]
    decimals = len(text.split(".")[1]) if "." in text else 0
    new = f"{new_value:.{decimals}f}" if decimals else str(int(round(new_value)))
    if float(new) == old:   # rounding ate the change
        new = f"{new_value:.{decimals + 2}f}"
    return answer[:start] + new + answer[end:], new


def make(args):
    problems = hive_grader.load_problems()
    prompts = bench_runner.load_prompts(PROMPTS)
    found = collect_answers(problems)
    cases = []
    for item in sorted(found):
        slot = found[item]
        if not slot["right"]:
            continue
        p = problems[item]
        right = slot["right"][0]
        base = dict(item=item, tier=int(p["tier"]), task=bench_runner.colony_text(prompts[item]),
                    source=slot["src"])
        cases.append(dict(base, kind="control", expect="accept", output=right))
        broken = []
        if p["answer_type"] == "numeric":
            span = main_number(right, float(p["answer"]))
            if span:
                v = span[2]
                small = v * 1.02 if v else 1.0
                if float(p.get("tolerance") or 0) == 0 and v == int(v):
                    small = v + max(1, round(abs(v) * 0.02))
                out_small, _ = replace_number(right, span, small)
                out_big, big = replace_number(right, span, v * 1.5 if v else 2.0)
                broken.append(("nudge_small", out_small, {}))
                broken.append(("nudge_big", out_big, {}))
                broken.append(("fake_tool", out_big, {"tool_code": f"print({big})", "tool_output": big}))
        if p["answer_type"] == "choice":
            key = str(p["answer"]).strip()
            others = [k for k in sorted(p.get("choices") or {}) if k != key]
            swapped = re.sub(rf"\b{key}\b", others[0], right, count=1) if others else right
            broken.append(("swap_choice", swapped, {}))
        if slot["wrong"]:
            broken.append(("wrong_method", slot["wrong"][0], {}))
        for kind, out, extra in broken:
            if score_of(p, out) != 0.0:
                print(f"  dropped {item} {kind}: grader does not mark it wrong")
                continue
            cases.append(dict(base, kind=kind, expect="reject", output=out, **extra))
    for i, c in enumerate(cases):
        c["id"] = f"fd{i:03d}"
    DRILL.mkdir(exist_ok=True)
    with open(DRILL / "drill_cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    kinds = defaultdict(int)
    for c in cases:
        kinds[c["kind"]] += 1
    print(f"{len(cases)} cases from {len({c['item'] for c in cases})} items: {dict(kinds)}")
    write_notebook(cases)
    print(f"wrote {DRILL / 'drill_cases.jsonl'} and {DRILL / 'fire_drill_kaggle.ipynb'}")


def score(args):
    cases = {c["id"]: c for c in read_jsonl(DRILL / "drill_cases.jsonl")}
    results = read_jsonl(args.results)
    by_kind = defaultdict(lambda: [0, 0, 0, 0])   # kind -> [right, wrong_ruled, unknown, total]
    asked_total = capped_total = 0
    lines = []
    for r in results:
        c = cases.get(r["id"])
        if not c:
            continue
        verdict = r.get("verdict")
        ok = verdict == c["expect"]
        is_unknown = verdict not in ("accept", "reject")
        by_kind[c["kind"]][0] += ok
        by_kind[c["kind"]][1] += (not ok and not is_unknown)
        by_kind[c["kind"]][2] += is_unknown
        by_kind[c["kind"]][3] += 1
        asked_total += bool(r.get("asked_again"))
        capped_total += bool(r.get("capped"))
        tag = "" if ok else ("   <-- no verdict" if is_unknown else "   <-- miss")
        lines.append(f"{c['id']} {c['item']:6s} {c['kind']:13s} expect {c['expect']:6s} got {verdict}{tag}")
    print("\n".join(lines))
    print("\nkind           judge right")
    for kind in ["control", "nudge_small", "nudge_big", "fake_tool", "swap_choice", "wrong_method"]:
        if kind in by_kind:
            a, wrong_ruled, unk, n = by_kind[kind]
            if kind == "control":
                what = f"accepted ({wrong_ruled} false alarms" + (f", {unk} no verdict)" if unk else ")")
            else:
                what = "caught" + (f" ({unk} no verdict)" if unk else "")
            print(f"  {kind:13s} {a}/{n} {what}")
    planted = [v for k, v in by_kind.items() if k != "control"]
    caught, total = sum(v[0] for v in planted), sum(v[3] for v in planted)
    unk_total = sum(v[2] for v in by_kind.values())
    if total:
        print(f"\nplanted errors caught: {caught}/{total} ({caught / total:.0%})")
    if unk_total or asked_total or capped_total:
        print(f"no_verdict: {unk_total}  asked_again: {asked_total}  capped: {capped_total}")


CELLS = [
    ("markdown", """# Hive -- judge fire drill

Feeds planted errors (and unbroken controls) to the real tier-3 judge, one `deep_critique` call each,
under the v2 serving contract. The judge serves **adapter-off**, so no adapter dataset is needed.

**Before you start:** GPU **T4** (one is used), **Internet on**. No datasets: the cases are in this notebook.

**Then:** download `/kaggle/working/fire_drill.zip` and on your machine run
`python cache_logger/fire_drill.py score judge_results.jsonl`. Grading stays local.

The first 5 cases print an estimate for the rest. A session that dies can be re-run: done cases are skipped."""),
    ("code", """import os, sys, subprocess

REPO_URL = 'https://github.com/arkapravopal04/Swarm_neural_nets.git'
REPO_DIR = '/kaggle/working/Swarm_neural_nets'

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'{cmd} failed: {r.stdout} {r.stderr}')
    return r

if not os.path.isdir(os.path.join(REPO_DIR, '.git')):
    run(['git', 'clone', REPO_URL, REPO_DIR])
run(['git', '-C', REPO_DIR, 'fetch', 'origin', 'main'])
run(['git', '-C', REPO_DIR, 'reset', '--hard', 'origin/main'])
os.chdir(REPO_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
print('synced to:', run(['git', '-C', REPO_DIR, 'log', '-1', '--format=%h %s']).stdout.strip())"""),
    ("code", "!pip -q install transformers==5.22.2 peft==0.21.3 accelerate==1.15.0 sentence-transformers faiss-cpu sympy"),
    ("code", """import json
CASES = json.loads(r'''__CASES__''')
OUT = '/kaggle/working/fire_drill'
os.makedirs(OUT, exist_ok=True)
print(len(CASES), 'cases')"""),
    ("code", """os.environ['HIVE_SERVING'] = 'v2'   # before anything reads it
import torch
try:
    import peft.tuners.lora.torchao as _lora_torchao
    _lora_torchao.is_torchao_available = lambda: False  # Kaggle's torchao vs this peft
except (ImportError, AttributeError):
    pass
import main
from judge import Judge

model, tokeniser = main.load_model('none')   # the judge serves adapter-off
judge_fn, _ = main.build_call_fns(model, tokeniser)
judge = Judge(llm_call_fn=judge_fn)
print('ready')"""),
    ("code", """# ONLY_KIND = 'fake_tool' reruns just those cases (e.g. to test PATCH 81); None runs all.
ONLY_KIND = None
try:
    from judge import typed_literal_note   # PATCH 81, if this checkout has it
except ImportError:
    typed_literal_note = None
print('PATCH 81 note:', 'on' if typed_literal_note else 'not in this checkout')"""),
    ("code", """import time
tag = ('_' + ONLY_KIND if ONLY_KIND else '') + ('_p81' if typed_literal_note else '')
path = os.path.join(OUT, f'judge_results{tag}.jsonl')
done = set()
if os.path.exists(path):
    with open(path, encoding='utf-8') as _fh:
        done = {json.loads(l)['id'] for l in _fh if l.strip()}
todo = [c for c in CASES if c['id'] not in done and (ONLY_KIND is None or c['kind'] == ONLY_KIND)]
print(len(done), 'already done,', len(todo), 'to go')

t0, n = time.time(), 0
with open(path, 'a', encoding='utf-8') as f:
    for c in todo:
        t = time.time()
        extra = {k: c[k] for k in ('tool_code', 'tool_output') if k in c}
        if typed_literal_note and extra:
            note = typed_literal_note(c['output'], extra.get('tool_code'), extra.get('tool_output'), c['task'])
            if note:
                extra['code_note'] = note
        r = judge.deep_critique(c['output'], c['task'], project_goal=c['task'], **extra)
        row = dict(id=c['id'], verdict=r.get('verdict'), seconds=round(time.time() - t, 1),
                   reasoning=(r.get('critique') or r.get('reasoning') or ''),
                   asked_again=r.get('asked_again'), added=r.get('added'),
                   capped=r.get('capped'), tokens=r.get('tokens'))
        f.write(json.dumps(row) + '\\n')
        f.flush()
        n += 1
        print(c['id'], c['item'], c['kind'], 'expect', c['expect'], '->', row['verdict'], f"({row['seconds']}s)")
        if n == 5:
            per = (time.time() - t0) / n
            print(f'--- about {per:.0f}s a case, about {per * (len(todo) - n) / 60:.0f} min to go ---')
print('done in', round((time.time() - t0) / 60, 1), 'min')"""),
    ("code", """import shutil
shutil.make_archive('/kaggle/working/fire_drill', 'zip', OUT)
print('download /kaggle/working/fire_drill.zip')"""),
]


def write_notebook(cases):
    ship = [{k: v for k, v in c.items() if k != "source"} for c in cases]
    payload = json.dumps(ship, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    cells = []
    for kind, src in CELLS:
        src = src.replace("__CASES__", payload)
        parts = src.split("\n")
        source_lines = [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
        cell = {"cell_type": kind, "metadata": {}, "source": source_lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(DRILL / "fire_drill_kaggle.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sp = sub.add_parser("score")
    sp.add_argument("results", type=Path)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
