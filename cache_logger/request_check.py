"""J-16. Does the judge rule better when it is shown the whole request?

It used to see the goal line: the request cut at 600 characters, or the phaser's rewording
of it. A small subtask ("Is X due?") does not repeat the facts, so when they were in the part
that was cut, the judge had nothing to check the answer against. In the paired g6 run of
28 December it then rejected right answers for facts "not provided".

Each case is one answer to such a subtask, right or wrong, judged twice by each judge:
with the prompt of before (arms fast_old, think_old) and with the request in it (fast, think).
The two prompts differ in that one line. Both go through the real Orchestrator.handle_completion.

    python cache_logger/request_check.py make        # drill/request_check_kaggle.ipynb (keep private)
    python cache_logger/request_check.py score DIR

The made-up questions are below. The benchmark ones, with subtasks the hive really made, are in
the gitignored drill/request_real.json, in the same form.
"""
import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import fire_drill  # noqa: E402
import retry_check  # noqa: E402
from judge_pair import sign_test  # noqa: E402

REAL = HERE / "drill" / "request_real.json"
CASES = HERE / "drill" / "request_cases.jsonl"
NOTEBOOK = HERE / "drill" / "request_check_kaggle.ipynb"
GOAL_LEAD = "was NOT asked to do all of this): "      # what comes before the request in the prompt
JUDGES = ("fast", "think")

# goal: what the phaser wrote, None when it kept the request. asks: (subtask, right answers, wrong answers)
MADE_UP = [
    {"item": "loans", "goal": None, "request":
     "Use only the rules of this made-up library. A normal loan is overdue after 21 days. A loan to a teacher is "
     "overdue after 60 days. A loan of a reserved book is overdue after 7 days, also for teachers. A loan that was "
     "renewed counts its days from the renewal, not from the first day. A loan with a lost-book report is never "
     "overdue, because the report replaces it. The library is closed on public holidays, but the closed days count "
     "like any other day and change nothing in the rules above. A fine is only worked out after a loan is found to be "
     "overdue, and fines are not part of this question. State of the loans today: loan P was made by a teacher 45 days "
     "ago, it is not reserved and was not renewed. Loan Q was made by a student 30 days ago and renewed 12 days ago, "
     "and it is not reserved. Loan R was made by a teacher 9 days ago and the book is reserved. Which loans are overdue?",
     "asks": [("Is loan P overdue?",
               ["No. P was made by a teacher 45 days ago, under the 60 days a teacher has."],
               ["Yes. P was made by a student 45 days ago, over the 21 days of a normal loan."]),
              ("Is loan Q overdue?",
               ["No. Q was renewed 12 days ago, so it counts 12 days, under 21."],
               ["Yes. Q was never renewed, so it counts 30 days, over 21."]),
              ("Is loan R overdue?",
               ["Yes. The book of R is reserved, so the limit is 7 days, and 9 days have passed."],
               ["No. The book of R is not reserved, so the teacher limit of 60 days applies to its 9 days."])]},
    {"item": "tank", "goal": None, "request":
     "A water tank is filled and emptied by a log of events. Work through the log in order. FILL adds the given litres. "
     "DRAIN removes the given litres, but never below zero: if there is less water than that, the tank ends up empty. "
     "RESET sets the level to the given litres whatever it was before. An event marked VOID did not happen and must be "
     "skipped. The tank holds at most 500 litres, and any water above that runs off and is lost at once. The level at "
     "the start is 100 litres. Two sensors check the level, but they are only for the operator and do not change it. "
     "Report the level after the last event as one number in litres, with no rounding. The log is: FILL 250; DRAIN 80; "
     "VOID FILL 90; RESET 60; FILL 120; DRAIN 200; FILL 35; DRAIN 10. What is the level after the last event?",
     "asks": [("What is the level after the last event?",
               ["The level is 25 litres.",
                "After DRAIN 200 the tank is empty, FILL 35 gives 35 and DRAIN 10 leaves 25 litres."],
               ["The level is 125 litres.",
                "After FILL 120 the level is 180, DRAIN 100 leaves 80, FILL 35 gives 115 and DRAIN 10 leaves 105 litres."])]},
    {"item": "talks", "goal": "Count the number of orders for four talks K, L, M, N in one session with the given rules.", "request":
     "Four talks K, L, M and N are given one after the other in one session. K must come before L, and M must not be the "
     "first talk. How many orders of the four talks follow all the rules?",
     # 12 orders have K before L; M first in 3 of them (KLN, KNL, NKL).
     "asks": [("Count the number of orders for four talks K, L, M, N in one session with the given rules.",
               ["There are 9 orders.", "12 orders have K before L and M is first in 3 of them, so 9."],
               ["There are 24 orders.", "There are 18 orders."])]},
]


def build(questions):
    """The cases, each with the prompt the judge got before J-16."""
    from orchestrator import Orchestrator
    cases = []
    for q in questions:
        for subtask, rights, wrongs in q["asks"]:
            for expect, outputs in (("accept", rights), ("reject", wrongs)):
                for output in outputs:
                    cases.append({"id": f"rq{len(cases):03d}", "item": q["item"], "tier": 3, "task": q["request"],
                                  "subtask": subtask, "output": output, "expect": expect,
                                  "kind": "request_right" if expect == "accept" else "request_wrong"})
    goals = {q["item"]: q["goal"] or q["request"] for q in questions}
    env = {k: os.environ.get(k) for k in ("HIVE_SERVING", "HIVE_LATENT", "HIVE_JUDGE_THINK")}
    os.environ.update(HIVE_SERVING="v2", HIVE_LATENT="off", HIVE_JUDGE_THINK="0")
    try:
        for c in cases:
            with contextlib.redirect_stdout(io.StringIO()):
                new = fire_drill.run_one(c, "fast", lambda p: "Checked.\n\nVERDICT: accept")["prompts"][0]
            shown = GOAL_LEAD + " ".join(c["task"].split())
            line = GOAL_LEAD + Orchestrator._goal_line(Orchestrator.__new__(Orchestrator), goals[c["item"]])
            assert new.count(shown) == 1 and shown != line, f"{c['id']}: the judge saw this request whole before too"
            c["old_prompt"] = new.replace(shown, line)
    finally:
        for k, v in env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return cases


# ---------------- reading it ----------------

RULINGS = ("accept", "reject")


def _by_id(cases, rows):
    """Latest row per case id, ignoring ids not in `cases`."""
    return {r["id"]: r for r in rows if r.get("id") in cases}


def good(cases, rows):
    """The ids of the cases that were ruled on rightly."""
    return {iid for iid, r in _by_id(cases, rows).items() if r.get("verdict") == cases[iid]["expect"]}


def _comparability_issues(old_rows, new_rows):
    """Reasons old and new cannot be compared cleanly, or [] when valid."""
    both = old_rows + new_rows
    if not all(isinstance(r.get("run"), dict) for r in both):
        return ["missing run metadata"]
    runs = {json.dumps(r["run"], sort_keys=True) for r in both}
    issues = []
    if len(runs) != 1:
        issues.append("arms ran on different commits, GPUs, or precision")
    else:
        run = both[0]["run"]
        if not run.get("commit") or (run.get("changed_files") or 0) != 0:
            issues.append("arms ran with uncommitted changes or unknown git commit")
        if run.get("quantized") or run.get("adapter_loaded") is False:
            issues.append("arms ran quantized or without the LoRA adapter")
    for key in ("seed", "judge"):
        vals = {json.dumps(r[key], sort_keys=True) for r in both if key in r}
        if len(vals) > 1:
            issues.append(f"arms differ in {key}")
    old_by = {r["id"]: r for r in old_rows if "id" in r}
    new_by = {r["id"]: r for r in new_rows if "id" in r}
    if any(old_by[i].get("case_sha") != new_by[i].get("case_sha")
           for i in set(old_by) & set(new_by)
           if "case_sha" in old_by[i] and "case_sha" in new_by[i]):
        issues.append("arms ran different case_sha payloads")
    return issues


def report(cases, arms):
    parts, passed = [], []
    for judge in JUDGES:
        old, new = arms.get(f"{judge}_old", []), arms.get(judge, [])
        if not old or not new:
            continue
        old_map, new_map = _by_id(cases, old), _by_id(cases, new)
        ids = {i for i, r in old_map.items() if r.get("verdict") and not r.get("error")} & {
            i for i, r in new_map.items() if r.get("verdict") and not r.get("error")}
        was, now = good(cases, old) & ids, good(cases, new) & ids
        lines = [f"===== {retry_check.WHAT[judge]} ({sum(r['seconds'] for r in old + new) / 60:.0f} min) =====",
                 "                            request cut   whole request"]
        rights = {i for i in ids if cases[i]["expect"] == "accept"}
        wrongs = ids - rights
        for name, group in (("right answers accepted", rights), ("wrong answers rejected", wrongs)):
            lines.append(f"  {name}    {f'{len(was & group)}/{len(group)}':>10s}   {f'{len(now & group)}/{len(group)}':>10s}")
        lines.append(f"  corrected {sorted(now - was) or 'none'}, broken {sorted(was - now) or 'none'}; a fair coin splits "
                     f"this unevenly {sign_test(len(now - was), len(was - now)):.0%} of the time")
        lines += [f"    {item:12s} {len(was & g)}/{len(g)} -> {len(now & g)}/{len(g)}"
                  for item in dict.fromkeys(c["item"] for c in cases.values())
                  if (g := {i for i in ids if cases[i]["item"] == item})]
        failed = len(cases) - len(ids)
        if failed:
            lines.append(f"  {failed} cases errored or missing in one of the two")
        unk_old = sum(1 for i in ids if old_map[i].get("verdict") not in RULINGS)
        unk_new = sum(1 for i in ids if new_map[i].get("verdict") not in RULINGS)
        if unk_old or unk_new:
            lines.append(f"  no verdict (J-6): request cut {unk_old}, whole request {unk_new}")
        issues = _comparability_issues(list(old_map.values()), list(new_map.values()))
        for issue in issues:
            lines.append(f"  NOT COMPARABLE: {issue}")
        parts.append("\n".join(lines))
        catch_ok = not wrongs or len(now & wrongs) * 2 >= len(wrongs)
        passed.append(not issues and failed <= 2 and unk_new <= 2 and len(now) > len(was)
                      and len(now & rights) >= len(was & rights) and catch_ok)
    state = "NOT RUN" if len(passed) < 2 else "PASS" if all(passed) else "FAIL"
    parts.append(f"J-16 {state}   (bar, on both judges: more cases ruled rightly than before, no fewer right answers accepted, at least half of wrong answers caught)")
    return "\n\n".join(parts)


# ---------------- the notebook ----------------

CELLS = [
    """# 1 of 4. J-16: the same answers judged with the request cut, as before, and with the whole request.
# Before: push the repo, GPU T4 x2, Internet ON, attach the adapter-v2 dataset, keep this notebook PRIVATE.
# Then: Run All. Download /kaggle/working/request_check.zip at the end.
""" + retry_check._SETUP.replace("cache_logger/retry_check.py", "cache_logger/request_check.py") + "\n\n" + fire_drill.CELLS[2][1],
    """# 2 of 4. The cases and the model
import glob, json, shutil
CASES = json.loads(r'''__CASES__''')
BY_ID = {c['id']: c for c in CASES}
OUT = '/kaggle/working/request_check'
os.makedirs(OUT, exist_ok=True)
os.environ.update(HIVE_SERVING='v2', HIVE_LATENT='off', HIVE_JUDGE_THINK='0')   # before anything reads them
ADAPTER = 'v2.1-lora-full-lr0.0002-s0/best'
hits = sorted(h for h in glob.glob(f'/kaggle/input/**/{ADAPTER}/adapter_model.safetensors', recursive=True)
              if '/adapters_pack/' not in h)
assert hits, f'attach the adapter-v2 dataset (needs {ADAPTER})'
import main, judge_desk, fire_drill, fix_check, request_check
model, tokeniser = main.load_model(os.path.dirname(hits[0]))
_, AT_START = fix_check.leftovers()
RUN = fire_drill.describe_run(model)
ARMS = {}
for _arm in ('fast_old', 'fast', 'think_old', 'think'):
    _p = os.path.join(OUT, f'drill_{_arm}.jsonl')
    if os.path.exists(_p):
        _rows = fire_drill.read_jsonl(_p)
        _stamp = {'run': RUN, 'judge': fire_drill.judge_settings(_arm), 'seed': 24}
        if _rows and all({k: r.get(k) for k in _stamp} == _stamp for r in _rows):
            ARMS[_arm] = _rows

def save():
    text = request_check.report(BY_ID, ARMS) + '\\n\\n' + '\\n'.join(fix_check.leftovers(AT_START)[0])
    with open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    shutil.make_archive('/kaggle/working/request_check', 'zip', OUT)
    return text
print(len(CASES), 'cases', RUN)
if ARMS:
    print('resumed saved arms:', {k: len(v) for k, v in ARMS.items()})""",
    """# 3 of 4. The run. If it stops, run this cell again: finished cases are kept.
for arm in ('fast_old', 'fast', 'think_old', 'think'):      # about 15 min for the first two, then about 1.5 hours
    ARMS[arm] = fire_drill.run_arm(
        arm, judge_desk.judge_for(fire_drill.ARMS[arm], model, tokeniser), CASES, OUT, RUN,
        on_save=lambda rows, a=arm: (ARMS.__setitem__(a, rows), save()))
    save()""",
    """# 4 of 4. The result
print(save())
print('\\ndownload /kaggle/working/request_check.zip, then stop the session')""",
]


def write_notebook(cases):
    payload = json.dumps(cases, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    cells = [{"id": f"cell-{k}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": src.replace("__CASES__", payload).splitlines(keepends=True)} for k, src in enumerate(CELLS)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def make(args):
    cases = build(json.loads(REAL.read_text(encoding="utf-8")) + MADE_UP)
    CASES.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    write_notebook(cases)
    print(f"{len(cases)} cases, {sum(c['expect'] == 'accept' for c in cases)} right -> {NOTEBOOK}")


def score(args):
    cases = {c["id"]: c for c in fire_drill.read_jsonl(CASES)}
    print(report(cases, {p.stem[6:]: fire_drill.read_jsonl(p) for p in Path(args.dir).glob("drill_*.jsonl")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sub.add_parser("score").add_argument("dir")
    a = ap.parse_args()
    {"make": make, "score": score}[a.cmd](a)
