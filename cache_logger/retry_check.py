"""Do J-10, J-11 and J-15 hold on the real model? One four-cell Kaggle notebook.

Each case is a RETRY: the task already had one REPORT rejected (scripted), then the
real judge rules on this one through the real Orchestrator.handle_completion. If it
is rejected, the same REPORT is handed in once more, which must not reach the judge.
The cases come from the GPU run of 26 December: the wrong answers its thinking judge
accepted, right answers it accepted, and wrong ones it caught.

    python cache_logger/retry_check.py make      # writes drill/retry_check_kaggle.ipynb

The notebook holds benchmark questions: keep it private on Kaggle.
"""
import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import fire_drill  # noqa: E402

LAST_RUN = HERE / "drill" / "run6_think.jsonl"
NOTEBOOK = HERE / "drill" / "retry_check_kaggle.ipynb"
RIGHT_N, CAUGHT_N = 16, 8
WHAT = {"think": "thinking judge", "fast": "fast judge"}


def pick(cases, rows):
    """All wrong answers the judge accepted, then RIGHT_N right ones it accepted and
    CAUGHT_N wrong ones it caught, taken in turn over the questions."""
    got = {r["id"]: r["verdict"] for r in rows}

    def spread(want, verdict, n):
        by_item = {}
        for c in sorted(cases, key=lambda c: not c["kind"].startswith("real")):     # real answers first
            if c["expect"] == want and got.get(c["id"]) == verdict:
                by_item.setdefault(c["item"], []).append(c)
        out = []
        while by_item and len(out) < n:
            for item in list(by_item):
                out.append(by_item[item].pop(0))
                if not by_item[item]:
                    del by_item[item]
        return out[:n]
    picked = spread("reject", "accept", 10 ** 6) + spread("accept", "accept", RIGHT_N) + spread("reject", "reject", CAUGHT_N)
    return [{k: v for k, v in c.items() if k not in ("old_prompt", "source")} for c in picked]


def run_retry(case, judge_fn, think):
    """One case as a retry, then the same REPORT again if it was rejected."""
    import judge_desk
    from colony_state import AgentNode, ColonyState
    from event_queue import Event, Messenger
    from judge import Judge
    from orchestrator import Orchestrator
    from problem_phaser import supplied_data
    from task_graph import TaskGraph, TaskNode
    from text_utils import _is_bare_fault
    calls, script = [], ["REASONING: The OUTPUT gives no answer.\n\nVERDICT: reject"]

    def ask(prompt):
        if script:
            return script.pop()
        calls.append(prompt)
        out = judge_fn(prompt)
        ask.last = getattr(judge_fn, "last", None)
        return out
    ask.go_on, ask.greedy = getattr(judge_fn, "go_on", None), getattr(judge_fn, "greedy", False)
    judge, seen = Judge(llm_call_fn=ask), []
    decide = judge.decide
    judge.decide = lambda *a, **k: seen.append(decide(*a, **k)) or seen[-1]
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(), judge=judge)
    orch.MAX_TASK_ATTEMPTS = 5      # room for the third REPORT
    orch.spec = {"raw_text": case["task"], "supplies_data": any(supplied_data(case["task"]))}
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description=case["task"], dependencies=set()))
    earlier = case.get("earlier", ())
    for k, (question, result) in enumerate(earlier):
        orch.task_graph.add_task(TaskNode(task_id=f"e{k}", description=question, dependencies=set(),
                                          parent_task_id="root", status=2, result=result))
    orch.task_graph.add_task(TaskNode(task_id="t1", description=case["task"], parent_task_id="root",
                                      dependencies={f"e{k}" for k in range(len(earlier))}))

    def report(name, said, tool=None):
        agent = AgentNode(agent_id=name, role="executor", status="running", parent_id=None,
                          task=case["task"], task_id="t1")
        if tool:
            agent.last_tool_args = {"code_string": tool[0]}
            agent.last_tool_result = f"[TOOL RESULT - run_code]: SUCCESS: {tool[1]}"
        orch.colony.register_agent(agent)
        event = Event(type="completion_request", from_agent=name)
        event.payload.update(agent_id=name, parent_id=None, task_id="t1", result=said)
        orch.handle_completion(event)
        return agent
    tool = (case["tool_code"], case["tool_output"]) if "tool_code" in case else None
    with judge_desk._thinking(think):
        report("agent_1", "I could not work out an answer to this question.")
        if script or not orch.rejected_reports.get("t1"):
            raise RuntimeError("the scripted reject of the first REPORT did not happen")
        agent = report("agent_2", case["output"], tool)
        v, asked = seen[-1], len(calls)
        accepted = orch.task_graph.tasks["t1"].status == 2
        again = None
        if v["verdict"] == "execute" and not v.get("no_verdict"):
            report("agent_3", case["output"], tool)
            again = len(calls) - asked
            accepted_again = orch.task_graph.tasks["t1"].status == 2
    critiques = v.get("critiques") or []
    looks = [c["verdict"] for c in critiques]
    note = (agent.fail_reason or "").removeprefix("REJECTED BY REVIEW -- ") if not accepted else None
    return {"looks": looks, "second_look": v.get("second_look"), "accepted": accepted, "tier": v.get("tier"),
            "calls_when_handed_in_again": again, "accepted_when_handed_in_again": again is not None and accepted_again,
            "note": note, "bare": bool(note and _is_bare_fault(note.strip())),
            "no_verdict": bool(v.get("no_verdict")), "critiques": critiques, "prompts": calls,
            "counts": dict(orch.colony.verdict_counts)}


def run_all(arm, judge_fn, cases, out, run, seed=24, on_save=None, save_every=5):
    """Every case, saved one by one. A stopped run goes on where it was, never over
    rows of another commit, GPU or seed. Seed 24 repeats the first look of the last run."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"retry_{arm}.jsonl"
    old = [r for r in fire_drill.read_jsonl(path)] if path.exists() else []
    if any(r.get("run") != run or r.get("seed", seed) != seed for r in old):
        raise RuntimeError(f"{path} holds rows of another run (commit, GPU or seed): delete {out} or use a new session")
    rows = [r for r in old if not r.get("error")]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = {r["id"] for r in rows}
    todo, start = [c for c in cases if c["id"] not in done], time.time()
    print(f"{WHAT[arm]}: {len(done)} already done, {len(todo)} to go", flush=True)
    with open(path, "a", encoding="utf-8") as f, open(out / f"retry_{arm}.log", "a", encoding="utf-8") as log:
        for n, c in enumerate(todo, 1):
            torch.manual_seed(seed)
            t, error, got = time.time(), None, {}
            try:
                with contextlib.redirect_stdout(log):
                    print(f"\n===== {c['id']} {c['kind']} ({arm})")
                    got = run_retry(c, judge_fn, arm == "think")
            except Exception as e:      # out of memory included
                error = f"{type(e).__name__}: {str(e)[:300]}"
            if error:                   # outside the except: its traceback holds GPU tensors
                got = {"error": error}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            rows.append({"id": c["id"], "kind": c["kind"], "expect": c["expect"], "run": run, "seed": seed,
                         "seconds": round(time.time() - t, 1), **got})
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            f.flush()
            log.flush()
            print(f"  {c['id']} {c['kind']}: want {c['expect']}, looks {error or got['looks']} "
                  f"({rows[-1]['seconds']}s)", flush=True)
            if n == 5:
                print(f"  --- about {(time.time() - start) / n * (len(todo) - n) / 60:.0f} min to go ---", flush=True)
            if on_save and save_every and n % save_every == 0:
                on_save(list(rows))
    return rows


# ---------------- J-11: the same checks, quiet and busy ----------------

HEAVY = 30
SPECS = [("sanity_bound", {"op": ">=", "value": 0}, 5), ("sanity_bound", {"op": "<=", "value": 3}, 5),
         ("best_check", {"sense": "min", "objective": "(x-2)**2 + 1", "var": "x", "range": [0, 5]}, 1),
         # seconds of real work, so a busy machine stretches it
         ("exhaustive_bool", {"vars": list("abcdefghijkl"), "constraints": ["a or not a"] * HEAVY,
                              "options": {"A": "b or not b"}}, "A")]


def busy_check():
    """Made-up checks one after the other, on a quiet machine and with every processor taken."""
    from cache_logger import typed_checks_test as t

    def once():
        return [t._run_one(kind, spec, answer)[0] for kind, spec, answer in SPECS]
    start = time.time()
    quiet = once()
    quiet_s = time.time() - start
    hogs = [subprocess.Popen([sys.executable, "-c", "import time\ne = time.time() + 600\nwhile time.time() < e: pass"])
            for _ in range(2 * (os.cpu_count() or 2))]
    try:
        start = time.time()
        busy = once()
        busy_s = time.time() - start
    finally:
        for h in hogs:
            h.kill()
            h.wait()
    return {"quiet": quiet, "busy": busy, "quiet_s": round(quiet_s), "busy_s": round(busy_s)}


# ---------------- reading it ----------------

def report(arms, busy=None):
    """PASS or FAIL per item. The bars were set before the run (2026-12-27)."""
    out, notes = [], []

    def line(item, bad, text):
        out.append(f"{item:14s} {'NOT RUN' if bad is None else 'FAIL' if bad else 'PASS':8s} {text}")
    think = [r for r in arms.get("think", []) if not r.get("error")]
    fast = [r for r in arms.get("fast", []) if not r.get("error")]
    if think:
        first = [r for r in think if "accept" in r["looks"]]
        once = sum(r["accepted"] and r["looks"].count("accept") < 2 and r["second_look"] not in ("unknown", "unfounded") for r in first)
        unasked = sum(r["second_look"] is None for r in first)
        line("J-10 twice", bool(once or unasked) if first else None,
             f"{len(first)} accepts on a retry, {unasked} not asked again, {once} passed on one accept")
    greedy = sum(r["second_look"] is not None for r in fast)
    if fast:
        line("J-10 fast", bool(greedy), f"the fast judge was asked to repeat itself {greedy} times (must be 0)")
    again = [r for r in think + fast if r["calls_when_handed_in_again"] is not None]
    if think or fast:
        slipped = sum(bool(r["calls_when_handed_in_again"] or r["accepted_when_handed_in_again"]) for r in again)
        line("J-10 same", bool(slipped) if again else None,
             f"{len(again)} rejected REPORTs handed in again, {slipped} reached the judge or passed")
    if think:
        wrong = [r for r in think if r["expect"] == "reject" and r["second_look"]]
        right = [r for r in think if r["expect"] == "accept" and r["second_look"]]
        stopped, lost = (sum(r["second_look"] == "reject" for r in g) for g in (wrong, right))
        line("J-10 worth it", (stopped == 0 or stopped < lost) if wrong and right else None,
             f"the second look stopped {stopped} of {len(wrong)} wrong answers the first let through, "
             f"and lost {lost} of {len(right)} right ones (must stop at least one, and not lose more than it stops)")
    rejects = [(arm_name, r) for arm_name, rows_ in (("think", think), ("fast", fast))
               for r in rows_ if not r["accepted"] and not r["no_verdict"]]
    if rejects:
        thin = [r for _, r in rejects if r["bare"] or not r["note"] or "did not say why" in r["note"]]
        line("J-15", len(thin) * 10 > len(rejects),
             f"{len(thin)} of {len(rejects)} retry notes give no reason (at most 1 in 10; 34 of 154 before)")
        notes = ["", "retry notes, to be read by a person"] + [
            f"  {arm_name:<5} {r['id']}: {r['note']}" for arm_name, r in rejects]
    if busy:
        bad = busy["quiet"] != busy["busy"] or busy["quiet"] != [True, False, True, True]
        line("J-11", bad, f"quiet {busy['quiet']} in {busy['quiet_s']}s, every processor busy {busy['busy']} in {busy['busy_s']}s")
    line("J-14", None, "a sentence was removed from a text: nothing to run")
    failed = sum(bool(r.get("error")) for rows in arms.values() for r in rows)
    if failed:
        out.append(f"ERRORS: {failed} cases did not run")
    times = [f"{WHAT[a]}: {len(rows)} cases, {sum(r['seconds'] for r in rows) / 60:.0f} min" for a, rows in arms.items() if rows]
    return "\n".join(["===== the fixes =====", *out, *times, *notes])


# ---------------- the notebook ----------------

_SETUP = fire_drill.CELLS[1][1].replace(
    "assert 'def before_after' in open('cache_logger/fire_drill.py', encoding='utf-8').read(), 'commit and push first'",
    "assert os.path.exists('cache_logger/retry_check.py'), 'commit and push first'")

CELLS = [
    """# 1 of 4. Do J-10, J-11 and J-15 hold on the real model? (J-14 was a sentence in a text: nothing to run.)
# Before: push the repo, GPU T4 x2, Internet ON, attach the adapter-v2 dataset, keep this notebook PRIVATE.
# Then: Run All. About 2 hours. Download /kaggle/working/retry_check.zip at the end.
""" + _SETUP + "\n\n" + fire_drill.CELLS[2][1],
    """# 2 of 4. The cases and the model
import glob, json, shutil
CASES = json.loads(r'''__CASES__''')
OUT = '/kaggle/working/retry_check'
os.makedirs(OUT, exist_ok=True)
os.environ.update(HIVE_SERVING='v2', HIVE_LATENT='off', HIVE_JUDGE_THINK='0')   # before anything reads them
ADAPTER = 'v2.1-lora-full-lr0.0002-s0/best'
hits = sorted(h for h in glob.glob(f'/kaggle/input/**/{ADAPTER}/adapter_model.safetensors', recursive=True)
              if '/adapters_pack/' not in h)
assert hits, f'attach the adapter-v2 dataset (needs {ADAPTER})'
import main, judge_desk, fire_drill, fix_check, retry_check
model, tokeniser = main.load_model(os.path.dirname(hits[0]))
_, AT_START = fix_check.leftovers()
RUN = fire_drill.describe_run(model)
SEED = 24
ARMS, BUSY = {}, None
BUSY_FILE = os.path.join(OUT, 'busy.json')
if os.path.exists(BUSY_FILE):
    _saved_busy = json.loads(open(BUSY_FILE, encoding='utf-8').read())
    if _saved_busy.get('run') == RUN:
        BUSY = _saved_busy.get('result')
for _arm in ('fast', 'think'):
    _p = os.path.join(OUT, f'retry_{_arm}.jsonl')
    if os.path.exists(_p):
        _rows = fire_drill.read_jsonl(_p)
        if _rows and all(r.get('run') == RUN and r.get('seed', SEED) == SEED for r in _rows):
            ARMS[_arm] = _rows

def save():
    text = retry_check.report(ARMS, BUSY) + '\\n\\n' + '\\n'.join(fix_check.leftovers(AT_START)[0])
    with open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    shutil.make_archive('/kaggle/working/retry_check', 'zip', OUT)
    return text
print(len(CASES), 'cases', RUN)
if ARMS or BUSY:
    print('resumed:', {k: len(v) for k, v in ARMS.items()}, 'busy:', bool(BUSY))""",
    """# 3 of 4. The run. If it stops, run this cell again: finished cases are kept.
RERUN_BUSY = False
if BUSY is None or RERUN_BUSY:
    BUSY = retry_check.busy_check()                 # J-11, about 2 min
    with open(BUSY_FILE, 'w', encoding='utf-8') as f:
        json.dump({'run': RUN, 'result': BUSY}, f, ensure_ascii=False)
    save()
print('J-11', BUSY)
for arm, mode in (('fast', 'full'), ('think', 'think')):      # about 6 min, then about 1.5 hours
    ARMS[arm] = retry_check.run_all(
        arm, judge_desk.judge_for(mode, model, tokeniser), CASES, OUT, RUN, seed=SEED,
        on_save=lambda rows, a=arm: (ARMS.__setitem__(a, rows), save()), save_every=5)
    save()""",
    """# 4 of 4. The result
print(save())
print('\\ndownload /kaggle/working/retry_check.zip, then stop the session')""",
]


def make(args):
    cases = pick(fire_drill.all_cases(), fire_drill.read_jsonl(LAST_RUN))
    payload = json.dumps(cases, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    nb = {"cells": [{"id": f"cell-{k}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": src.replace("__CASES__", payload).splitlines(keepends=True)}
                    for k, src in enumerate(CELLS)],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"{len(cases)} cases {kinds} -> {NOTEBOOK}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make"])
    make(ap.parse_args())
