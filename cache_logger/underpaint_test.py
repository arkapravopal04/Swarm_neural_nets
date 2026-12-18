"""Blind underpainting test: can our own 4B write the cheap checks a human wrote by hand?

The hand test (7 items the judge accepted wrong) found that each wrong answer is
caught by a cheap check written from the question alone. This asks the served
model to write the same thing, blind, in two arms:
    free   "write your own cheap checks"
    menu   "pick from these six check types"
Each reply has the four-part underpainting and a Python `check(answer)`.

    python cache_logger/underpaint_test.py make     # builds the Kaggle notebook
    python cache_logger/underpaint_test.py score underpaint_results.jsonl

`score` runs each check() (in a subprocess, with a timeout) on the hive's wrong
answer (should return False) and on the right answer from the local key (should
return True). Keys never go into the notebook.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import bench_runner  # noqa: E402
import hive_grader  # noqa: E402
from cache_logger import fire_drill  # noqa: E402

OUT_NB = HERE / "drill" / "underpaint_kaggle.ipynb"
REPORT = HERE / "out" / "underpaint_report.md"

# The hive's shipped wrong final answers, gates_g6_p78_81 (g6 s0, 2026-12-17).
WRONG = {"T3-01": 5.0, "T3-02": 4186.20, "T3-04": 0.2, "T3-06": 0.72916667,
         "T3-07": 0.79166667, "T4-07": 0.51830256, "T4-13": "B"}
# Items the hive got right in that run: only the false-alarm side applies.
RIGHT_ONLY = ["T3-08", "T3-13", "T3-14", "T4-11"]

TEMPLATE = """You are planning how a problem should be solved and checked, before anyone solves it.
Do NOT solve the problem and do NOT state its final answer.

PROBLEM:
{task}

Write an underpainting with exactly these four headings:
Goal: one line: what must be returned, in what form and unit.
Key state / constraints: every fixed fact the answer must respect. Nothing may change these.
Cheap check(s) to catch a wrong answer: quick tests a wrong final answer would fail and the right one would pass.
Rough pieces: the order of the steps, without doing the arithmetic.
{menu}
Then write your checks as one Python function:
```python
def check(answer):
    # answer: the final answer as the problem asks for it
    # (a float for a number, a capital letter such as "C" for a choice)
    # return False if the answer must be wrong, True otherwise
    ...
```
Prefer cheap properties a right answer must have over re-solving the whole problem.
Standard library only (math, itertools)."""

MENU = """
Choose your checks from these types (use the ones that fit, name the type of each):
1. plug back: put the answer back into the problem's equations or conditions; they must hold.
2. sanity bound: a range the answer must lie in (sign, bigger or smaller than a known value).
3. best-check: for minimize or maximize, nearby allowed values must not do better.
4. conservation / ledger: totals that must add up (mass, probability, money, counts).
5. exhaustive: for small yes/no or choice problems, test every case.
6. answer form: the answer is the asked-for quantity, unit and type.
"""


def items():
    return list(WRONG) + RIGHT_ONLY


def make(args):
    prompts = bench_runner.load_prompts(fire_drill.PROMPTS)
    cases = []
    for item in items():
        task = bench_runner.colony_text(prompts[item])
        for arm, menu in (("free", ""), ("menu", MENU)):
            cases.append(dict(id=f"{item}_{arm}", item=item, arm=arm,
                              prompt=TEMPLATE.format(task=task, menu=menu)))
    write_notebook(cases)
    print(f"{len(cases)} prompts ({len(items())} items x 2 arms) -> {OUT_NB}")


CELLS = [
    ("markdown", """# Hive -- blind underpainting test

Asks the served 4B to write an underpainting and a Python `check(answer)` for 11 questions, blind
(7 the judge accepted wrong, 4 the hive got right), in two arms: **free** checks and a **menu** of six check types.
v2 serving, **adapter off** (as the phaser and `think()` run), greedy, thinking off. No datasets needed.

**Before you start:** GPU **T4**, **Internet on**.

**Then:** download `/kaggle/working/underpaint.zip` and on your machine run
`python cache_logger/underpaint_test.py score underpaint_results.jsonl`. Grading stays local.

A session that dies can be re-run: done prompts are skipped."""),
    fire_drill.CELLS[1],   # clone / reset to origin/main
    fire_drill.CELLS[2],   # pinned pip install
    ("code", """import json
CASES = json.loads(r'''__CASES__''')
OUT = '/kaggle/working/underpaint'
os.makedirs(OUT, exist_ok=True)
print(len(CASES), 'prompts')"""),
    ("code", """os.environ['HIVE_SERVING'] = 'v2'   # before anything reads it
import torch
try:
    import peft.tuners.lora.torchao as _lora_torchao
    _lora_torchao.is_torchao_available = lambda: False  # Kaggle's torchao vs this peft
except (ImportError, AttributeError):
    pass
import main, serving

model, tokeniser = main.load_model('none')   # planning runs adapter-off under v2
plan_fn = serving.call_fn(model, tokeniser, greedy=True, max_new_tokens=1200)
print('ready')"""),
    ("code", """import time
path = os.path.join(OUT, 'underpaint_results.jsonl')
done = set()
if os.path.exists(path):
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8') if l.strip()}
todo = [c for c in CASES if c['id'] not in done]
print(len(done), 'already done,', len(todo), 'to go')

t0, n = time.time(), 0
with open(path, 'a', encoding='utf-8') as f:
    for c in todo:
        t = time.time()
        reply = plan_fn(c['prompt'])
        row = dict(id=c['id'], item=c['item'], arm=c['arm'], seconds=round(time.time() - t, 1), reply=reply)
        f.write(json.dumps(row, ensure_ascii=False) + '\\n')
        f.flush()
        n += 1
        print(c['id'], f"({row['seconds']}s, {len(reply)} chars)")
        if n == 3:
            per = (time.time() - t0) / n
            print(f'--- about {per:.0f}s a prompt, about {per * (len(todo) - n) / 60:.0f} min to go ---')
print('done in', round((time.time() - t0) / 60, 1), 'min')"""),
    ("code", """import shutil
shutil.make_archive('/kaggle/working/underpaint', 'zip', OUT)
print('download /kaggle/working/underpaint.zip')"""),
]


def write_notebook(cases):
    payload = json.dumps(cases, ensure_ascii=False, indent=1).replace("'''", "' ''")
    cells = []
    for kind, src in CELLS:
        src = src.replace("__CASES__", payload)
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT_NB.parent.mkdir(exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
RUNNER = """
import json, sys
ns = {}
try:
    exec(compile(open(sys.argv[1], encoding='utf-8').read(), 'check', 'exec'), ns)
except Exception as e:
    print(json.dumps({"error": "define: " + repr(e)[:200]})); sys.exit()
out = {}
for name, val in json.loads(sys.argv[2]).items():
    try:
        out[name] = bool(ns["check"](val))
    except Exception as e:
        out[name] = "error: " + repr(e)[:150]
print(json.dumps(out))
"""


def run_check(code, values):
    """{name: True/False/'error..'} from running check() on each value, or {'error': ..}."""
    if "def check" not in code:
        return {"error": "no check() defined"}
    with tempfile.TemporaryDirectory() as d:
        src, runner = Path(d) / "check.py", Path(d) / "run.py"
        src.write_text(code, encoding="utf-8")
        runner.write_text(RUNNER, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(runner), str(src), json.dumps(values)],
                               capture_output=True, text=True, timeout=20, cwd=d)
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": "crash: " + (r.stderr or "")[-200:]}


def section(reply, head):
    m = re.search(rf"{re.escape(head)}[^\n]*\n?(.*?)(?=\n\s*(?:\*\*)?(?:Goal|Key state|Cheap check|Rough pieces|```)|\Z)",
                  reply, re.S | re.I)
    return (m.group(1) if m else "").strip()


def key_value(p):
    return str(p["answer"]).strip() if p["answer_type"] == "choice" else float(p["answer"])


def score(args):
    problems = hive_grader.load_problems()
    rows = fire_drill.read_jsonl(args.results)
    lines = ["# Blind underpainting test", ""]
    tally = {}
    for r in sorted(rows, key=lambda r: (r["arm"], items().index(r["item"]))):
        p = problems[r["item"]]
        blocks = CODE_RE.findall(r["reply"])
        code = next((b for b in blocks if "def check" in b), blocks[-1] if blocks else "")
        values = {"right": key_value(p)}
        if r["item"] in WRONG:
            values["wrong"] = WRONG[r["item"]]
        res = run_check(code, values)
        raised = [v for v in res.values() if isinstance(v, str) and v.startswith("error")]
        if raised and "error" not in res:
            res = {"error": "raises " + raised[0][7:]}
        t = tally.setdefault(r["arm"], dict(runs=0, caught=0, wrong_n=0, false_alarm=0, right_n=0, broken=0))
        if "error" in res:
            t["broken"] += 1
            status = f"BROKEN ({res['error']})"
        else:
            t["runs"] += 1
            t["right_n"] += 1
            fa = res["right"] is not True
            t["false_alarm"] += fa
            status = "right answer " + ("REJECTED (false alarm)" if fa else "accepted")
            if "wrong" in res:
                t["wrong_n"] += 1
                caught = res["wrong"] is False
                t["caught"] += caught
                status = ("wrong answer CAUGHT" if caught else "wrong answer missed") + "; " + status
        lines += [f"## {r['item']} / {r['arm']}  ({r.get('seconds')}s)", "", f"**{status}**", "",
                  "Key state:", "", section(r["reply"], "Key state") or "(none found)", "",
                  "Cheap checks:", "", section(r["reply"], "Cheap check") or "(none found)", "",
                  "```python", code.strip() or "(no code)", "```", ""]
        print(f"{r['item']:6} {r['arm']:5} {status}")
    print()
    for arm, t in tally.items():
        print(f"{arm:5}: wrong caught {t['caught']}/{len(WRONG)}, false alarms {t['false_alarm']}/{t['right_n']} "
              f"checks that ran, broken {t['broken']}")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nfull replies: {REPORT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sp = sub.add_parser("score")
    sp.add_argument("results", type=Path)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
