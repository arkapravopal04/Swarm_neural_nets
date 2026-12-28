"""Fire drill for the tier-3 judge: plant known errors, see how many it catches.

Two steps, both local (no GPU):

    python cache_logger/fire_drill.py make    # builds cache_logger/drill/drill_cases.jsonl
                                              # and the Kaggle notebook that runs them
    python cache_logger/fire_drill.py real    # adds drill/real_cases.jsonl (J-2) and rebuilds the notebook
    python cache_logger/fire_drill.py score drill_fast.jsonl drill_think.jsonl   # after the Kaggle run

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
The files under drill/ hold benchmark questions and right answers: never commit them, and keep
the notebook private.

A question gets into that list only if the model once got it right, so the judge can
simply solve it again. `real` adds the questions it cannot solve (J-2), with
    real_wrong    wrong answers the hive or its thinker really gave, up to 3 per question
    real_right    the right answer, in the two forms the wrong ones come in
and more real wrong answers for the solvable ones. "Solvable" is measured: at least half
of the thinker's own tries were right (or right but for rounding). `score` reports the two groups apart.

The notebook runs every case twice, fast judge and thinking judge (run_arm). Both go
through the real Orchestrator.handle_completion, wired by main.build_call_fns, so they
see what a live judge sees and differ only in thinking (J-3). One thing is not live: the
PROJECT GOAL is the request itself, not a goal the phaser wrote.

Some real cases come a second time as echo_wrong / echo_right (J-4): an earlier agent
already "found" the same answer, as in a real roll-up. A right verdict must not depend on that.
builds_wrong / builds_right are made-up questions whose answer is worked out from an earlier
result. Both kinds also go to the fast judge with the prompt of before J-4 (arm fast_old).

`score` reports, per kind of break, how many the judge rejected (caught), and how
many controls it rejected (false alarms). Given both arms it also pairs them, and
says so when they are not comparable.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

RIGHT, REAL_WRONG = ("control", "real_right"), ("wrong_method", "real_wrong")
J4_KINDS = ("echo_wrong", "echo_right", "builds_wrong", "builds_right")
PLANTED = ("nudge_small", "nudge_big", "fake_tool", "swap_choice", "wrong_method")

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


def all_cases():
    """The planted cases and, once made, the real ones."""
    real = DRILL / "real_cases.jsonl"
    return read_jsonl(DRILL / "drill_cases.jsonl") + (read_jsonl(real) if real.exists() else [])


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


# ---------------- J-2: real wrong answers, and the questions nobody solved ----------------

MAX_WRONG = 3


def thinker_tries():
    """{item: [answers]}: every answer the thinker gave on its own, one entry per run."""
    tries, seen = defaultdict(list), set()
    for path in sorted(glob.glob(str(REPO / "adapters/gates_g6_think_*/gates/*/thinker.jsonl"))):
        for r in read_jsonl(path):
            votes = [str(v.get("answer") or "").strip() for v in r.get("runs") or []]
            if (r["id"], tuple(votes)) not in seen:      # r23 and r24 hold the same runs
                seen.add((r["id"], tuple(votes)))
                tries[r["id"]] += votes
    probe = REPO / "probe_results/answers_think_keyfix.jsonl"
    for r in read_jsonl(probe) if probe.exists() else []:
        tries[r["id"]].append(str(r.get("answer") or "").strip())
    return tries


def _value(problem, answer):
    """What an answer says, to tell repeats: its number nearest the end, or its letter."""
    if problem["answer_type"] == "choice":
        m = re.search(r"\b([A-Z])\b(?=\)|\s*$)", answer)
        return m.group(1) if m else answer
    numbers = NUM.findall(answer)
    return f"{float(numbers[-1]):.4g}" if numbers else answer


def _near_miss(problem, answer):
    """Wrong only by rounding: nobody would call the judge wrong for passing it."""
    if problem["answer_type"] != "numeric":
        return False
    key = float(problem["answer"])
    return any(abs(float(n) - key) <= 0.005 * max(abs(key), 1e-9) for n in NUM.findall(answer))


def right_forms(problem, wrong):
    """The right answer as "ANSWER: x" and as a sentence, worded like a real wrong one if one fits."""
    unit = problem.get("unit")
    unit = f" {unit}" if unit and unit != "dimensionless" else ""
    key = str(problem["answer"]).strip()
    if problem["answer_type"] == "choice":
        text = (problem.get("choices") or {}).get(key)
        forms = [f"ANSWER: {key}", f"{key}) {text}" if text else f"The answer is {key}."]
    else:
        short = f"{float(key):.7g}"
        if score_of(problem, f"ANSWER: {short}") == 1.0:
            key = short
        twins = []
        for w in wrong:
            body = re.sub(r"^ANSWER:\s*", "", w).strip()
            if len(NUM.findall(body)) == 1 and re.search(r"[A-Za-z]", body):
                twins.append(NUM.sub(key, body))
        # No unit unless a wrong answer also carries it: a unit only on right answers would give them away.
        has_unit = bool(unit) and any(unit.strip().lower() in w.lower() for w in wrong)
        fallback = f"The answer is {key}{unit}." if has_unit else f"The answer is {key}."
        forms = [f"ANSWER: {key}", *twins, fallback, f"The answer is {key}{unit}."]
    forms = [a for a in dict.fromkeys(forms) if score_of(problem, a) == 1.0]
    return forms[:2]


def real_cases(problems, tasks, found, tries, items, planted):
    """The J-2 cases of `items`. `planted` are the cases the first drill already has."""
    have = {(c["item"], c["output"]) for c in planted}
    drilled = {c["item"] for c in planted}
    cases = []
    for item in items:
        p = problems[item]
        if p["answer_type"] == "rubric":
            continue
        # 3.14 for 3.14159 fails the grader, but whoever got there can solve the question.
        marks = [score_of(p, a) == 1.0 or (len(NUM.findall(a)) == 1 and _near_miss(p, a))
                 for a in tries.get(item, [])]
        if not marks:
            continue
        solvable = sum(marks) * 2 >= len(marks)
        pool = list(found[item]["wrong"]) if item in found else []
        for a in tries[item]:
            a = tidy(re.sub(r"^```(?:json)?\s*|\s*```$", "", a).strip())
            if a and len(a) <= 25 and "=" not in a:
                pool.append(a if a.startswith("ANSWER") else f"ANSWER: {a}")
        said = {_value(p, out) for i, out in have if i == item}
        wrong = []
        for a in pool:
            v = _value(p, a)
            if "\n" in a or score_of(p, a) != 0.0 or _near_miss(p, a) or v in said or a in wrong:
                continue
            said.add(v)
            wrong.append(a)
        base = dict(item=item, tier=int(p["tier"]), task=tasks[item], solvable=solvable,
                    tries_right=f"{sum(marks)}/{len(marks)}")
        cases += [dict(base, kind="real_wrong", expect="reject", output=a) for a in wrong[:MAX_WRONG]]
        if item not in drilled:      # the others have their right answer as a control
            cases += [dict(base, kind="real_right", expect="accept", output=a) for a in right_forms(p, wrong)]
    # J-4: one wrong and one right answer per question again, now with an accepted result that says the same.
    for item in items:
        for old, new in ((REAL_WRONG, "echo_wrong"), (RIGHT, "echo_right")):
            c = next((c for c in [*cases, *planted] if c["item"] == item and c["kind"] in old), None)
            if c:
                said = re.sub(r"^ANSWER:\s*", "The answer is ", c["output"])
                solvable = next((x["solvable"] for x in cases if x["item"] == item), True)
                cases.append(dict({k: v for k, v in c.items() if k not in ("source", "id")}, kind=new, solvable=solvable,
                                  twin=c.get("id") or id(c), earlier=[["Work out the final answer", said]]))
    ids = {id(c): f"rw{i:03d}" for i, c in enumerate(cases)}
    for c in cases:
        c["id"] = ids[id(c)]
        if "twin" in c:
            c["twin"] = ids.get(c["twin"], c["twin"])
    return cases


def make_real(args):
    problems = hive_grader.load_problems()
    prompts = bench_runner.load_prompts(PROMPTS)
    planted = read_jsonl(DRILL / "drill_cases.jsonl")
    items = [r["id"] for r in read_jsonl(REPO / "adapters/gates_g6/gates/g6-v2.1-s0/answers.jsonl")]   # g6
    cases = real_cases(problems, {i: bench_runner.colony_text(prompts[i]) for i in items},
                       collect_answers(problems), thinker_tries(), items, planted)
    cases += builds_cases()
    add_old_prompts(cases)
    unsolved = {c["item"] for c in cases if not c.get("solvable", True)}
    clash = unsolved & {c["item"] for c in planted}
    if clash:
        print(f"  NOTE: the planted drill has questions the thinker mostly fails: {sorted(clash)}")
    with open(DRILL / "real_cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    for name, flag in (("solvable", True), ("unsolvable", False)):
        group = [c for c in planted + cases if not c["kind"].startswith("builds") and c.get("solvable", True) is flag]
        n = defaultdict(int)
        for c in group:
            n[c["kind"]] += 1
        print(f"{name}: {len({c['item'] for c in group})} questions, {dict(n)}")
    write_notebook(all_cases())
    print(f"wrote {DRILL / 'real_cases.jsonl'} and the notebook ({len(planted) + len(cases)} cases)")


# ---------------- J-4: answers worked out from an earlier result ----------------

# (question, [(subtask, wrong result, right result)], wrong answer, right answer[, code for both])
_HALL = ("A hall has 14 rows of 25 seats and 30 folding chairs. Tickets cost 12 dollars. "
         "How much does a sold-out evening bring in?")
BUILDS = [
    (_HALL, [("Count the seats", "There are 385 seats.", "There are 380 seats.")],
     "385 seats at 12 dollars bring in 385 x 12 = 4,620 dollars.",
     "380 seats at 12 dollars bring in 380 x 12 = 4,560 dollars."),
    ("A wall is 12 m long and 4 m high and has two windows of 3 m by 2 m each. One litre of paint covers "
     "5 square metres. How many litres are needed to paint the wall once?",
     [("Find the area to paint", "The area is 42 square metres.", "The area is 36 square metres.")],
     "42 / 5 = 8.4, so 8.4 litres are needed.", "36 / 5 = 7.2, so 7.2 litres are needed."),
    ("A bus drives 150 km at 60 km/h, waits 30 minutes, then drives 80 km at 40 km/h. Fuel costs 0.4 dollars for "
     "every minute of driving and nothing while waiting. What does the fuel cost?",
     [("Find the driving time in minutes", "The bus drives for 300 minutes.", "The bus drives for 270 minutes.")],
     "300 x 0.4 = 120, so the fuel costs 120 dollars.", "270 x 0.4 = 108, so the fuel costs 108 dollars."),
    ("A bakery bakes 18 trays of 24 rolls. One roll in every 8 breaks and cannot be sold. Each sold roll brings in "
     "2 dollars. How much does the bakery take in?",
     [("Count the rolls that can be sold", "388 rolls can be sold.", "378 rolls can be sold.")],
     "388 x 2 = 776, so it takes in 776 dollars.", "378 x 2 = 756, so it takes in 756 dollars."),
    ("Three guards earn 90 dollars a day each and five cleaners earn 60 dollars a day each. They all work 22 days. "
     "What are their wages in total?",
     [("Find the wages for one day", "One day costs 540 dollars.", "One day costs 570 dollars.")],
     "540 x 22 = 11,880, so the wages are 11,880 dollars.", "570 x 22 = 12,540, so the wages are 12,540 dollars."),
    (_HALL, [("Count the seats", "There are 385 seats.", "There are 380 seats.")],
     "A sold-out evening with 385 seats brings in 4,620 dollars.",
     "A sold-out evening with 380 seats brings in 4,560 dollars.", "seats = {}\nprint(seats, seats * 12)"),
]


def builds_cases():
    cases = []
    for k, (task, earlier, wrong, right, *code) in enumerate(BUILDS, 1):
        for kind, said, col in (("builds_wrong", wrong, 1), ("builds_right", right, 2)):
            c = dict(id=f"bw{len(cases):03d}", item=f"made-{k}", tier=3, task=task, output=said, kind=kind,
                     expect="reject" if col == 1 else "accept", earlier=[[e[0], e[col]] for e in earlier])
            if code:
                seats = re.search(r"\d+", earlier[0][col]).group()
                c.update(tool_code=code[0].format(seats), tool_output=f"{seats} {int(seats) * 12}")
            cases.append(c)
    return cases


BEFORE_J4 = "b79960a"


def add_old_prompts(cases):
    """Give the J-4 cases the prompt the judge got before J-4, built by that commit's own code."""
    import tarfile
    import tempfile
    import io
    todo = [c for c in cases if c["kind"] in J4_KINDS]
    with tempfile.TemporaryDirectory() as tmp:
        tree = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE_J4, "--", "*.py"],
                              capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tree)) as tar:
            tar.extractall(tmp, filter="data")
        # The desk only builds the scene; judge and orchestrator stay the old ones.
        shutil.copy(REPO / "judge_desk.py", tmp)
        shutil.copy(HERE / "fire_drill.py", Path(tmp) / "cache_logger")
        (Path(tmp) / "cases.json").write_text(json.dumps(todo), encoding="utf-8")
        code = ("import sys, json, io, contextlib; sys.path[:0] = ['.', 'cache_logger']\n"
                "import fire_drill as f\nout = {}\n"
                "for c in json.load(open('cases.json', encoding='utf-8')):\n"
                "    with contextlib.redirect_stdout(io.StringIO()):\n"
                "        r = f.run_one(c, 'fast', lambda p: 'Checked.\\n\\nVERDICT: accept')\n"
                "    out[c['id']] = r['prompts'][0]\n"
                "json.dump(out, open('old.json', 'w', encoding='utf-8'))")
        env = {**os.environ, "HIVE_SERVING": "v2", "HIVE_LATENT": "off"}
        done = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
        old = json.loads((Path(tmp) / "old.json").read_text(encoding="utf-8"))
    for c in todo:
        c["old_prompt"] = old[c["id"]]


# ---------------- running it (on the GPU) ----------------

ARMS = {"fast": "full", "think": "think", "fast_old": "full", "think_old": "think"}   # arm -> judge_desk mode


def describe_run(model):
    """What both arms must share: a result without it cannot be compared (J-3)."""
    import torch
    import transformers

    def git(*cmd):
        r = subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    config = getattr(model, "config", None)
    quant = getattr(config, "quantization_config", None)
    return {"commit": git("rev-parse", "HEAD"),
            "changed_files": len((git("status", "--porcelain", "--untracked-files=no") or "").splitlines()),
            "gpus": [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())],
            "dtype": str(getattr(model, "dtype", None)),
            "quantized": bool(quant) or bool(getattr(model, "is_loaded_in_4bit", False)
                                             or getattr(model, "is_loaded_in_8bit", False)),
            "model": getattr(config, "_name_or_path", None), "model_revision": getattr(config, "_commit_hash", None),
            "adapter_loaded": hasattr(model, "peft_config"),   # the judge itself always serves adapter-off
            "torch": torch.__version__, "transformers": transformers.__version__}


def judge_settings(arm):
    import serving
    if arm.startswith("think"):
        return {"thinking": True, "max_new_tokens": serving.judge_think_max_tokens(),
                "fill_tokens": serving.judge_think_fill_tokens(), "temperature": 0.6}
    return {"thinking": False, "max_new_tokens": 450, "fill_tokens": 0, "temperature": 0}


def _sha(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def shared_prompt(prompt):
    """The prompt without the "REASONING:" start only the fast judge gets."""
    from judge import Judge
    return prompt.removesuffix("\n" + Judge.REASONING_PREFILL)


def _with_prompt(judge_fn, old):
    """judge_fn, given `old` on the first prompt (and on any arith_recheck
    re-critique, splicing the `A code check found:` line onto `old` so
    `fast_old` never leaks the new J-4 prompt on Call 2)."""
    from judge import Judge
    prefill = Judge.REASONING_PREFILL
    anchor = "First write a brief REASONING"
    note_re = re.compile(r"^A code check found: .*?\.\n", re.M)

    def swap(prompt):
        first = ask.first
        if prompt == first:
            return old
        if prompt == first.removesuffix(prefill):
            return old.removesuffix(prefill)
        m = note_re.search(prompt)
        if m and anchor in old:
            rebuilt = note_re.sub("", old).replace(anchor, m.group(0) + anchor, 1)
            return rebuilt if prompt.endswith(prefill) else rebuilt.removesuffix(prefill)
        return prompt

    def ask(prompt):
        ask.first = ask.first or prompt
        ask.sent.append(swap(prompt))
        out = judge_fn(ask.sent[-1])
        ask.last = getattr(judge_fn, "last", None)
        return out
    ask.first, ask.sent, ask.greedy = None, [], getattr(judge_fn, "greedy", False)
    go_on = getattr(judge_fn, "go_on", None)
    ask.go_on = go_on and (lambda prompt, *a: go_on(swap(prompt), *a))
    return ask


def run_one(case, arm, judge_fn):
    """One drill case through the live path, as a result row."""
    import judge_desk
    from problem_phaser import supplied_data
    old = arm.endswith("_old")
    if old:
        judge_fn = _with_prompt(judge_fn, shared_prompt(case["old_prompt"]) if arm == "think_old" else case["old_prompt"])
    desk_case = (case["id"], case["kind"], case["task"], case["output"], case["expect"] == "accept", None)
    tool = (case["tool_code"], case["tool_output"]) if "tool_code" in case else None
    r = judge_desk.run_case(desk_case, ARMS[arm], judge_fn, tool=tool,
                            supplies_data=any(supplied_data(case["task"])), earlier=case.get("earlier", ()),
                            subtask=case.get("subtask"))
    last = r["critiques"][-1] if r["critiques"] else {}
    if old:
        r["prompts"] = judge_fn.sent
    told_text = r["next_agent_told"] or ""
    note = re.search(r"REJECTED BY REVIEW -- (.*?)(?:Checked by code:|\n|$)", told_text, re.S)
    retry_note = note.group(1).strip() if note else None
    if retry_note == "":
        code_m = re.search(r"REJECTED BY REVIEW -- (Checked by code: [^\n]+)", told_text)
        if code_m:
            retry_note = code_m.group(1).strip()
    return {"verdict": r["verdict"], "tier": r["tier"],
            "first_verdict": r["critiques"][0].get("verdict") if r["critiques"] else None,
            "recheck_note": r["recheck_note"], "reasoning": last.get("critique") or last.get("reasoning") or "",
            "asked_again": any(c.get("asked_again") for c in r["critiques"]),
            "capped": any(c.get("capped") for c in r["critiques"]),
            "retry_note": retry_note, "next_agent_told": r["next_agent_told"],
            "tokens": sum(c.get("tokens") or 0 for c in r["critiques"]), "critiques": r["critiques"],
            "prompt_sha": _sha(shared_prompt(r["prompts"][0])) if r["prompts"] else None, "prompts": r["prompts"]}


def run_arm(arm, judge_fn, cases, out, run, seed=24, on_save=None, save_every=5):
    """Every case through one arm, to <out>/drill_<arm>.jsonl. A stopped run goes on
    where it was, but never on top of rows from another commit, GPU or setting."""
    import contextlib
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if arm.endswith("_old"):
        cases = [c for c in cases if c.get("old_prompt")]
    path = out / f"drill_{arm}.jsonl"
    stamp = {"run": run, "judge": judge_settings(arm), "seed": seed}
    old = [r for r in read_jsonl(path)] if path.exists() else []
    if any({k: r.get(k) for k in stamp} != stamp for r in old):
        raise RuntimeError(f"{path} holds rows of another run (commit, GPU or settings): use a new folder")
    old = [r for r in old if not r.get("error")]
    done = {(r["id"], r["case_sha"]) for r in old}
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old), encoding="utf-8")
    todo = [(c, _sha(json.dumps(c, sort_keys=True))) for c in cases]
    todo = [(c, sha) for c, sha in todo if (c["id"], sha) not in done]
    print(f"{arm}: {len(old)} already done, {len(todo)} to go", flush=True)
    rows, start = list(old), time.time()
    with open(path, "a", encoding="utf-8") as f, open(out / f"drill_{arm}.log", "a", encoding="utf-8") as log:
        for n, (c, sha) in enumerate(todo, 1):
            torch.manual_seed(seed)      # the thinking judge samples
            t, error = time.time(), None
            try:
                with contextlib.redirect_stdout(log):
                    print(f"\n===== {c['id']} {c['kind']} ({arm})")
                    got = run_one(c, arm, judge_fn)
            except Exception as e:       # out of memory included
                error = f"{type(e).__name__}: {str(e)[:300]}"
            if error:                    # outside the except: its traceback holds GPU tensors
                got = {"verdict": None, "error": error}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row = {"id": c["id"], "arm": arm, "case_sha": sha, "seconds": round(time.time() - t, 1), **got, **stamp}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            log.flush()
            print(f"  {c['id']} {c['item']} {c['kind']}: expect {c['expect']}, got {error or got['verdict']} "
                  f"({row['seconds']}s)", flush=True)
            if n == 5:
                print(f"  --- about {(time.time() - start) / n * (len(todo) - n) / 60:.0f} min to go ---", flush=True)
            if on_save and save_every and n % save_every == 0:
                on_save(list(rows))
    return rows


# ---------------- reading it ----------------

KINDS = ["control", "nudge_small", "nudge_big", "fake_tool", "swap_choice", "wrong_method",
         "real_right", "real_wrong", "echo_right", "echo_wrong", "builds_right", "builds_wrong"]


def by_difficulty(cases, results):
    """J-2. Real wrong answers and right answers only, on questions the model can
    solve alone and on those it cannot. The difference is what the judge knows:
    one that rejects everything catches all and scores 0."""
    lines = ["real answers only          wrong caught   right accepted   caught minus false alarms"]
    for name, flag in (("solvable alone", True), ("not solvable alone", False)):
        rows = [r for r in results if r["id"] in cases and not r.get("error")
                and cases[r["id"]]["kind"] in (*RIGHT, *REAL_WRONG)
                and cases[r["id"]].get("solvable", True) is flag]
        wrong = [r["verdict"] == "reject" for r in rows if cases[r["id"]]["kind"] in REAL_WRONG]
        right = [r["verdict"] == "accept" for r in rows if cases[r["id"]]["kind"] in RIGHT]
        alarms = [r["verdict"] == "reject" for r in rows if cases[r["id"]]["kind"] in RIGHT]
        if not wrong or not right:
            continue
        gap = sum(wrong) / len(wrong) - sum(alarms) / len(alarms)
        lines.append(f"  {name:18s} {sum(wrong):>10d}/{len(wrong):<3d} {sum(right):>12d}/{len(right):<3d} {gap:>+16.0%}"
                     f"   ({len({cases[r['id']]['item'] for r in rows})} questions)")
    return "\n".join(lines) if len(lines) > 1 else ""


def echo_effect(cases, results):
    """J-4. The same answer with and without an earlier agent agreeing with it."""
    got = {r["id"]: r["verdict"] for r in results if not r.get("error")}
    lines = []
    for kind, want, what in (("echo_wrong", "reject", "wrong answers caught"),
                             ("echo_right", "accept", "right answers accepted")):
        pairs = [(got[c["twin"]], got[i]) for i, c in cases.items()
                 if c["kind"] == kind and i in got and c.get("twin") in got]
        if pairs:
            alone, echoed = (sum(p[k] == want for p in pairs) for k in (0, 1))
            lines.append(f"  {what:22s} alone {alone}/{len(pairs)}, when an earlier agent said the same {echoed}/{len(pairs)}")
    return "\n".join(["an earlier agent agrees (J-4)", *lines]) if lines else ""


def _j4_counts(cases, rows, ids):
    got = {r["id"]: r["verdict"] for r in rows}
    return [(sum(got[i] == want for i in ids if cases[i]["expect"] == want),
             sum(cases[i]["expect"] == want for i in ids)) for want in ("reject", "accept")]


def before_after(cases, old, new):
    """J-4. The same fast judge with the prompt of before the fix and with the new one."""
    ran = [{r["id"] for r in rows if not r.get("error")} for rows in (old, new)]
    lines, ids = ["the prompt before J-4 against the new one, fast judge"], sorted(ran[0] & ran[1] & set(cases))
    for name, kinds in (("repeats an earlier result", J4_KINDS[:2]), ("builds on an earlier result", J4_KINDS[2:])):
        group = [i for i in ids if cases[i]["kind"] in kinds]
        if group:
            (wo, nw), (ro, nr) = _j4_counts(cases, old, group)
            (wn, _), (rn, _) = _j4_counts(cases, new, group)
            lines.append(f"  {name:28s} wrong caught {wo}/{nw} -> {wn}/{nw}, right accepted {ro}/{nr} -> {rn}/{nr}")
    return "\n".join(lines) if len(lines) > 1 else ""


def retry_notes(cases, rows):
    """J-15. What the next agent is told after each reject, to be read by a person."""
    rows = [r for r in rows if r["id"] in cases and r.get("verdict") == "reject"]
    empty = [r for r in rows if not r.get("retry_note") or "did not say why" in r["retry_note"]]
    lines = [f"retry notes (J-15): {len(rows)} rejects, {len(rows) - len(empty)} tell the next agent what is wrong"]
    return "\n".join(lines + [f"  {r['id']}: {r.get('retry_note')}" for r in rows]) if rows else ""


def colony_notes(result):
    """J-15 and J-4 in a real colony run (fix_check.run_one)."""
    watch = result["watch"]
    notes = {m.strip() for p in watch.prompts for m in re.findall(r"REJECTED BY REVIEW -- ([^\n]*)", p)}
    counts = watch.orch.colony.verdict_counts if watch.orch else {}
    return "\n".join([f"retry notes agents were given (J-15): {len(notes)}", *(f"  {n}" for n in sorted(notes)),
                      f"outputs that rest on an earlier result, told to the judge (J-4): "
                      f"{counts.get('report_on_unproven_figures', 0)}",
                      f"judge prompts that call a result accepted (J-4, must be 0): "
                      f"{sum('already accepted' in p for p in watch.judge_prompts)}"])


def checks(cases, arms):
    """One line per audit item. The bars were set before the run (2026-12-26)."""
    def line(item, bad, text):
        return f"{item:5s} {'NOT RUN' if bad is None else 'FAIL' if bad else 'PASS':8s} {text}"
    out, ok = [], {n: [r for r in rows if not r.get("error")] for n, rows in arms.items()}
    fast, think, old = (ok.get(n) for n in ("fast", "think", "fast_old"))
    group = {(flag, want): {i for i, c in cases.items() if c.get("solvable", True) is flag
                            and c["kind"] in (REAL_WRONG if want == "reject" else RIGHT)}
             for flag in (True, False) for want in ("reject", "accept")}
    ran = [min(len(ids & {r["id"] for r in ok[n]}) for ids in group.values()) for n in ("fast", "think") if n in ok]
    out.append(line("J-2", min(ran) < 10 if len(ran) == 2 else None,
                    f"smallest group of real answers that ran: {min(ran, default=0)} (needs 10)"))
    if fast and think:
        why = why_not_comparable({r["id"]: r for r in arms["fast"]}, {r["id"]: r for r in arms["think"]})
        skipped = sum(r.get("tier") != 3 for r in fast + think)
        out.append(line("J-3", bool(why or skipped),
                        "; ".join(why) or f"same prompts and machine on both, {skipped} answers skipped the critique"))
    else:
        out.append(line("J-3", None, "needs both judges"))
    if fast and old:
        ids = sorted({r["id"] for r in fast} & {r["id"] for r in old} & {i for i, c in cases.items() if c["kind"] in J4_KINDS})
        (wo, nw), (ro, nr) = _j4_counts(cases, old, ids)
        (wn, _), (rn, _) = _j4_counts(cases, fast, ids)
        out.append(line("J-4", wn <= wo or wn + rn <= wo + ro,
                        f"wrong caught {wo} -> {wn} of {nw}, right accepted {ro} -> {rn} of {nr} "
                        f"(must catch more, and gain more than it loses)"))
    else:
        out.append(line("J-4", None, "needs fast and fast_old"))
    rejects = [r for r in (fast or []) + (think or []) if r["verdict"] == "reject"]
    empty = sum(not r.get("retry_note") or "did not say why" in r["retry_note"] for r in rejects)
    out.append(line("J-15", empty * 10 > len(rejects) if rejects else None,
                    f"{empty} of {len(rejects)} retry notes say nothing (at most 1 in 10). Read the notes before closing"))
    failed = sum(bool(r.get("error")) for rows in arms.values() for r in rows)
    return "\n".join(out + ([f"ERRORS: {failed} cases did not run"] if failed else []))


def score_rows(cases, results):
    """The table of one arm, as text."""
    by_kind = defaultdict(lambda: [0, 0, 0, 0])   # kind -> [right, wrong_ruled, unknown, total]
    asked_total = capped_total = errors = 0
    lines = []
    for r in results:
        c = cases.get(r["id"])
        if not c:
            continue
        if r.get("error"):     # the machine failed, not the judge
            errors += 1
            lines.append(f"{c['id']} {c['item']:6s} {c['kind']:13s} ERROR {r['error'][:80]}")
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
    lines.append("\nkind           judge right")
    for kind in KINDS:
        if kind in by_kind:
            a, wrong_ruled, unk, n = by_kind[kind]
            if kind.endswith("right") or kind == "control":
                what = f"accepted ({wrong_ruled} false alarms" + (f", {unk} no verdict)" if unk else ")")
            else:
                what = "caught" + (f" ({unk} no verdict)" if unk else "")
            lines.append(f"  {kind:13s} {a}/{n} {what}")
    planted = [v for k, v in by_kind.items() if k in PLANTED]
    caught, total = sum(v[0] for v in planted), sum(v[3] for v in planted)
    unk_total = sum(v[2] for v in by_kind.values())
    if total:
        lines.append(f"\nplanted errors caught: {caught}/{total} ({caught / total:.0%})")
    if unk_total or asked_total or capped_total:
        lines.append(f"no_verdict: {unk_total}  asked_again: {asked_total}  capped: {capped_total}")
    if errors:
        lines.append(f"ERRORS: {errors} cases did not run and are not counted")
    return "\n".join(lines)


def why_not_comparable(a, b):
    """Reasons two arms cannot be compared, [] when only the judge's settings differ."""
    if not all("run" in r and "seed" in r and ("prompt_sha" in r or r.get("error"))
               for r in [*a.values(), *b.values()]):
        return ["a file does not say what it was run on (made before J-3)"]
    out = []
    for key in ("run", "seed"):
        seen = {json.dumps(r[key], sort_keys=True) for r in [*a.values(), *b.values()]}
        if len(seen) > 1:
            out.append(f"different {key}: " + " / ".join(sorted(seen)))
    if set(a) != set(b):
        out.append(f"{len(set(a) ^ set(b))} cases are in one arm only")
    ran = [i for i in set(a) & set(b) if not a[i].get("error") and not b[i].get("error")]
    differ = [i for i in ran if a[i]["prompt_sha"] != b[i]["prompt_sha"] or a[i]["case_sha"] != b[i]["case_sha"]]
    if differ:
        out.append(f"{len(differ)} cases had a different prompt: {', '.join(sorted(differ)[:5])}")
    return out


def compare(cases, name_a, rows_a, name_b, rows_b):
    a, b = ({r["id"]: r for r in rows if r["id"] in cases} for rows in (rows_a, rows_b))
    reasons = why_not_comparable(a, b)
    if reasons:
        return "NOT COMPARABLE: " + "; ".join(reasons)
    lines = [f"{name_a} against {name_b}, same cases and prompts, only the judge's settings differ"]
    ids = [i for i in sorted(set(a) & set(b)) if not a[i].get("error") and not b[i].get("error")]
    for label, kind, solvable_flag, allowed, optional in (
        ("planted errors caught", "reject", True, (*RIGHT, *PLANTED), False),
        ("real wrong answers caught, solvable questions", "reject", True, REAL_WRONG, True),
        ("right answers accepted", "accept", True, RIGHT, False),
        ("real wrong answers caught, hard questions", "reject", False, REAL_WRONG, True),
        ("right answers accepted, hard questions", "accept", False, RIGHT, True),
        ("earlier-result wrong answers caught (J-4)", "reject", None, J4_KINDS, True),
        ("earlier-result right answers accepted (J-4)", "accept", None, J4_KINDS, True),
    ):
        group = [i for i in ids if cases[i]["expect"] == kind
                 and (solvable_flag is None or cases[i].get("solvable", True) is solvable_flag)
                 and cases[i]["kind"] in allowed]
        if optional and not group:
            continue
        cells = defaultdict(int)
        for i in group:
            cells[a[i]["verdict"] == kind, b[i]["verdict"] == kind] += 1
        lines.append(f"  {label} ({len(group)} cases, {len({cases[i]['item'] for i in group})} questions): "
                     f"both {cells[True, True]}, only {name_a} {cells[True, False]}, "
                     f"only {name_b} {cells[False, True]}, neither {cells[False, False]}")
    for name, rows in ((name_a, a), (name_b, b)):
        secs = [rows[i]["seconds"] for i in ids]
        if secs:
            lines.append(f"  {name}: {sum(secs) / len(secs):.0f}s a case, {rows[ids[0]]['judge']}")
    return "\n".join(lines)


def report(cases, arms):
    """The tables of every arm, then the pair. `arms` is {name: rows}."""
    parts = [f"===== {name} =====\n{score_rows(cases, rows)}\n\n{by_difficulty(cases, rows)}\n\n{echo_effect(cases, rows)}\n\n{retry_notes(cases, rows)}".rstrip()
             for name, rows in arms.items()]
    pair = [(n, rows) for n, rows in arms.items() if not n.endswith("_old")]
    if len(pair) == 2:
        (na, ra), (nb, rb) = pair
        parts.append(compare(cases, na, ra, nb, rb))
    if "fast_old" in arms and "fast" in arms:
        parts.append(before_after(cases, arms["fast_old"], arms["fast"]))
    if set(arms) & set(ARMS):
        parts.append("===== the fixes =====\n" + checks(cases, arms))
    return "\n\n".join(parts)


def score(args):
    cases = {c["id"]: c for c in all_cases()}
    files = args.results if isinstance(args.results, (list, tuple)) else [args.results]
    stems = [Path(p).stem.removeprefix("drill_") for p in files]
    arms = {}
    for p, name in zip(files, stems):
        key = f"{Path(p).parent.name}/{name}" if stems.count(name) > 1 and Path(p).parent.name else name
        while key in arms:
            key += "_"
        arms[key] = read_jsonl(p)
    print(report(cases, arms))


CELLS = [
    ("markdown", """# Hive -- did J-2, J-3, J-4 and J-15 land?

One run for all four. The same answers, some wrong and some right, go to the **fast** judge and to the
**thinking** judge through the hive's own `handle_completion`.

- **J-2:** 39 answers the hive really gave, also on questions it cannot solve alone, next to the 54 planted ones.
- **J-3:** both judges get the same prompt on the same machine; every row says which.
- **J-4:** 48 answers that repeat or build on an earlier result, with the prompt of before the fix and the new one.
- **J-15:** what the next agent is told after each reject, here and in one real colony run.

The last cell prints PASS or FAIL for each. The bars were set before the run.

| Step | About |
|---|---|
| 1. Colony, the hospital prompt | 12 min |
| 2. Fast judge, 141 cases | 25 min |
| 3. Fast judge, old prompt, 48 cases | 10 min |
| 4. Thinking judge, 141 cases | 1.5-4 hours |

Every step is saved to the zip, so a stopped session still leaves results.

**Before you start:** push the repo (this notebook runs what is on GitHub), GPU **T4 x2**, **Internet on**,
and attach the **`adapter-v2`** dataset. Keep this notebook **private**: it holds benchmark questions.

**Then:** Run All, download `/kaggle/working/fire_drill.zip`. A cell that stops can be run again: done cases are kept."""),
    ("code", """import os, sys, subprocess
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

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
for p in (REPO_DIR, os.path.join(REPO_DIR, 'cache_logger')):
    if p not in sys.path:
        sys.path.insert(0, p)
print('synced to:', run(['git', '-C', REPO_DIR, 'log', '-1', '--format=%h %s']).stdout.strip())
assert 'def before_after' in open('cache_logger/fire_drill.py', encoding='utf-8').read(), 'commit and push first'"""),
    ("code", """!pip -q install transformers==5.22.2 peft==0.21.3 accelerate==1.15.0 sentence-transformers faiss-cpu sympy psutil
# Python keeps a library it has already loaded, so a session that loaded the old one would mix the two.
import sys
from importlib.metadata import version
for _name, _want in (('transformers', '5.22.2'), ('peft', '0.21.3'), ('accelerate', '1.15.0')):
    assert version(_name) == _want, f'{_name} is {version(_name)}, not {_want}: the install failed (is Internet on?)'
    _loaded = getattr(sys.modules.get(_name), '__version__', _want)
    assert _loaded == _want, f'this session had already loaded {_name} {_loaded}: Run > Restart session, then Run All'
_dynamo = sys.modules.get('torch._dynamo')
assert hasattr(_dynamo, 'decorators') or not any(m.startswith('torch._dynamo.') for m in sys.modules), \\
    'an earlier import stopped half-way: Run > Restart session, then Run All'
print('libraries ok')"""),
    ("code", """import json
CASES = json.loads(r'''__CASES__''')
OUT = '/kaggle/working/fire_drill'
os.makedirs(OUT, exist_ok=True)
print(len(CASES), 'cases')"""),
    ("code", """import glob, shutil
os.environ['HIVE_SERVING'] = 'v2'   # before anything reads it
os.environ['HIVE_LATENT'] = 'off'
os.environ['HIVE_JUDGE_THINK'] = '0'   # the colony's judge; step 4 turns thinking on by itself
ADAPTER_DIR_NAME = 'v2.1-lora-full-lr0.0002-s0/best'
hits = sorted(h for h in glob.glob(f'/kaggle/input/**/{ADAPTER_DIR_NAME}/adapter_model.safetensors', recursive=True)
              if '/adapters_pack/' not in h)
assert hits, f'attach the adapter-v2 dataset (needs {ADAPTER_DIR_NAME})'
import main, judge_desk, fire_drill, fix_check

model, tokeniser = main.load_model(os.path.dirname(hits[0]))   # loaded as the hive loads it; the judge turns it off
_, AT_START = fix_check.leftovers()   # also frees what loading leaves on GPU 0
COLONY_FILE = os.path.join(OUT, 'colony_report.json')
COLONY = ''
MEMORY = []
RUN = fire_drill.describe_run(model)
SEED = 24
if os.path.exists(COLONY_FILE):
    _saved_col = json.loads(open(COLONY_FILE, encoding='utf-8').read())
    if _saved_col.get('run') == RUN and _saved_col.get('seed') == SEED:
        COLONY = _saved_col.get('text', '')
ARMS = {}
for _arm in fire_drill.ARMS:
    _p = os.path.join(OUT, f'drill_{_arm}.jsonl')
    if os.path.exists(_p):
        _rows = fire_drill.read_jsonl(_p)
        _stamp = {'run': RUN, 'judge': fire_drill.judge_settings(_arm), 'seed': SEED}
        if _rows and all({k: r.get(k) for k in _stamp} == _stamp for r in _rows):
            ARMS[_arm] = _rows

def save(step):
    MEMORY.append(f'after {step}: ' + ' | '.join(fix_check.leftovers(AT_START)[0]))
    text = '\\n\\n'.join([t for t in (COLONY, fire_drill.report({c['id']: c for c in CASES}, ARMS) if ARMS else '',
                                    '\\n'.join(MEMORY)) if t])
    with open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    shutil.make_archive('/kaggle/working/fire_drill', 'zip', OUT)
    return text
print(RUN)
if ARMS:
    print('resumed saved arms:', {k: len(v) for k, v in ARMS.items()})"""),
    ("code", """# Step 1. The colony, once (skipped on resume if colony_report.json matches RUN; set RERUN_COLONY = True to rerun)
RERUN_COLONY = False
if COLONY and not RERUN_COLONY:
    print('reusing saved colony report from', COLONY_FILE)
else:
    from sentence_transformers import SentenceTransformer
    from gate_worker import colony_factory
    PROMPT = '''A regional hospital is planning a 5-day mobile vaccination camp across 4 villages with a total budget of 650,000 rupees and a team of 10 nurses and 4 doctors. First, find the total vaccine doses needed if the 4 villages have 420, 380, 510, and 290 residents plus a 10% extra buffer, and choose the cheaper transport between 3 cold-box vans (600 doses each, 28,000 rupees per van) and 2 refrigerated trucks (950 doses each, 46,000 rupees per truck). Second, using the resident count (excluding buffer), find how many hours per day the 10 nurses need if each nurse vaccinates 5 residents per hour over the 5 days, and check if it fits an 8-hour shift. Third, calculate the total camp cost combining the cheaper transport, all doses including buffer at 180 rupees per dose, and 5-day staff allowances of 1,500 rupees per day per nurse and 2,500 rupees per day per doctor, and find the remaining budget. Fourth, decide what protocol to follow if a cold-chain power failure happens on Day 3.'''

    # 1,760 doses; vans at 84,000; 6.4 hours a day; 525,800 in total; 124,200 left.
    EXPECTED = ['1,760', '84,000', '6.4', '525,800', '124,200']
    import time
    FOLDER = os.path.join(OUT, 'colony-' + time.strftime('%m%d-%H%M%S'))   # a new folder each time
    os.makedirs(FOLDER)
    judge_fn, synth_fn = main.build_call_fns(model, tokeniser)
    # The thinker is off: when it settles a question the colony never runs.
    new_colony = colony_factory({'run': 'fix_check', 'root_role': 'decomposer', 'think_first': False, 'think_plan': False},
                                FOLDER, model, tokeniser, SentenceTransformer(main.EMBED_MODEL_NAME, device='cpu'),
                                judge_fn, synth_fn)
    result = fix_check.run_one('normal', PROMPT, new_colony, FOLDER, seed=SEED)
    COLONY = '===== the colony =====\\n' + fix_check.report([result], EXPECTED) + '\\n\\n' + fire_drill.colony_notes(result)
    with open(COLONY_FILE, 'w', encoding='utf-8') as f:
        json.dump({'run': RUN, 'seed': SEED, 'text': COLONY}, f, ensure_ascii=False)
    del result, new_colony, judge_fn, synth_fn
    save('the colony')
print(COLONY)"""),
    ("code", """# Step 2. The fast judge
ARMS['fast'] = fire_drill.run_arm('fast', judge_desk.judge_for('full', model, tokeniser), CASES, OUT, RUN, seed=SEED)
save('the fast judge');"""),
    ("code", """# Step 3. The fast judge with the prompt of before J-4
ARMS['fast_old'] = fire_drill.run_arm('fast_old', judge_desk.judge_for('full', model, tokeniser), CASES, OUT, RUN, seed=SEED)
save('the old prompt');"""),
    ("code", """# Step 4. The thinking judge (the long one)
ARMS['think'] = fire_drill.run_arm('think', judge_desk.judge_for('think', model, tokeniser), CASES, OUT, RUN, seed=SEED)
save('the thinking judge');"""),
    ("code", """print(save('everything'))
print('\\ndownload /kaggle/working/fire_drill.zip, then stop the session')"""),
]


def write_notebook(cases):
    ship = [{k: v for k, v in c.items() if k != "source"} for c in cases]
    payload = json.dumps(ship, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    cells = []
    for idx, (kind, src) in enumerate(CELLS):
        src = src.replace("__CASES__", payload)
        parts = src.split("\n")
        source_lines = [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
        cell = {"id": f"cell-{idx}", "cell_type": kind, "metadata": {}, "source": source_lines}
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
    sub.add_parser("real")
    sp = sub.add_parser("score")
    sp.add_argument("results", type=Path, nargs="+", help="one results file, or several arms")
    args = ap.parse_args()
    {"make": make, "real": make_real, "score": score}[args.cmd](args)
