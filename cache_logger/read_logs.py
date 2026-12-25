"""Read finished hive run logs and check the tier-3 judge against the grader.

Feed it one or more run folders (each holds answers.jsonl and logs/<item>.log,
the layout colony_gates writes). For every tier-3 verdict it records what the
judge said, and for final answers whether the grader says the text the judge
read was right. Rates count QUESTIONS, not verdicts: a question rejected on four
tries in a row is one catch.

    python cache_logger/read_logs.py adapters/gates_g6/gates/g6-v2.1-s0 --mode text

Writes, under cache_logger/out/ (or --out):
    <run>/verdicts.jsonl   one row per tier-3 verdict
    <run>/questions.jsonl  one row per question that reached a final check
    <run>/suspects.md      judge said yes to a wrong answer, or no to a right one
    history.csv            one row per run, replaced when a run is read again

Rule-based only: no LLM anywhere, so the same logs always give the same numbers.

Limits:
- Subtasks have no answer key. Their rows say truth="none"; final_wrong marks
  subtasks whose item's final answer was graded wrong (suspect, not proof).
  matches_key marks a subtask text that happens to grade right against the
  item's key: a lead for hand-labelling, since a subtask may ask something else.
- Catch rate and false-alarm rate count only questions with a known truth, which
  today means the root's final check.
- The shipped answer is written after the judge. rewrite_broke counts questions
  where the judge accepted a right text and a wrong answer was shipped.
- launder=True means a number in the answer was typed as a literal into that
  agent's own run_code. A hint for hand-labelling, not a verdict.
"""
import argparse
import ast
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import hive_grader  # noqa: E402

ACCEPT = re.compile(r"^SUBTASK COMPLETE: (agent_\w+)/(\w+) -- .* -- verdict=promote \((?:VERDICT: accept|REASONING:)")
REJECT = re.compile(r"^Judge EXECUTE on (agent_\w+)/(\w+): (?:VERDICT: reject|REASONING:)")
NO_VERDICT = re.compile(r"^Judge NO VERDICT on (agent_\w+)/(\w+): ")   # J-6: neither yes nor no
REPORT = re.compile(r"agent=(agent_\w+) role=\w+ action='REPORT' payload=(.*)$")
JUDGED = re.compile(r"^\s*\[judge-bypass-check\] .*? result=(.*)$")   # the REPORT as trimmed for the judge
CODE = re.compile(r"agent=(agent_\w+) role=\w+ action='TOOL' payload=(\{.*'tool_name': 'run_code'.*\})$")
NUMBER = re.compile(r"-?\d+\.\d+|-?\d{2,}")

HISTORY_COLS = ["run", "mode", "read_on", "items", "verdicts", "accepts", "rejects", "no_verdict",
                "accept_rate", "final_checks", "final_wrong", "caught",
                "catch_rate", "final_right", "false_alarms", "false_alarm_rate",
                "rescued", "rewrite_broke", "rewrite_fixed",
                "grader_pass_rate", "launder_flags",
                "t3_caught", "t3_false_alarms", "t4_caught", "t4_false_alarms",
                "t5_caught", "t5_false_alarms"]


def unquote(text):
    try:
        return str(ast.literal_eval(text.strip()))
    except (ValueError, SyntaxError):
        return text.strip().strip("'\"")


def code_numbers(payload):
    try:
        code = ast.literal_eval(payload)["args"]["code_string"]
    except (ValueError, SyntaxError, KeyError, TypeError):
        code = payload
    return set(NUMBER.findall(code))


def judge_reason(lines, i):
    """The judge's words: rest of the verdict line plus its continuation lines."""
    line = lines[i]
    text = line.split("REASONING:", 1)[-1] if "REASONING:" in line else line.split("VERDICT:", 1)[-1]
    for nxt in lines[i + 1:i + 8]:
        if text.rstrip().endswith(")") or nxt.startswith(("  [", "SUBTASK", "Judge ", "Agent ", "Executing", "[")):
            break
        text += " " + nxt.strip()
    return re.sub(r"\s+", " ", text).strip().rstrip(")")


def read_item_log(path):
    """Tier-3 verdicts in one item log, each with the answer the judge saw."""
    last_report, typed = {}, {}
    judged = None
    rows = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        m = REPORT.search(line)
        if m:
            last_report[m.group(1)] = unquote(m.group(2))
            judged = None   # a check that never reached a verdict must not lend its text on
            continue
        m = JUDGED.match(line)
        if m:
            judged = unquote(m.group(1))
            continue
        m = CODE.search(line)
        if m:
            typed.setdefault(m.group(1), set()).update(code_numbers(m.group(2)))
            continue
        m = ACCEPT.match(line) or REJECT.match(line) or NO_VERDICT.match(line)
        if m:
            agent, task = m.groups()
            answer = last_report.get(agent, "") if judged is None else judged
            judged = None
            nums = set(NUMBER.findall(answer))
            rows.append(dict(agent=agent, task=task,
                             level="final" if task.startswith("root_task") else "subtask",
                             verdict="unknown" if NO_VERDICT.match(line) else
                             "accept" if line.startswith("SUBTASK") else "reject",
                             answer=answer,
                             reason=judge_reason(lines, i),
                             launder=bool(nums & typed.get(agent, set()))))
    return rows


def grade_run(run_dir):
    """{item id: score or None}, using the same grader as the gates."""
    problems = hive_grader.load_problems()
    with open(run_dir / "answers.jsonl", encoding="utf-8") as f:
        answers = [json.loads(l) for l in f if l.strip()]
    answers = [a for a in answers if a.get("id") in problems]
    latest = {a["id"]: a for a in answers}
    items = hive_grader.grade_all(problems, list(latest.values()), strict=False,
                                  only_answered_splits=True, quiet=True)
    return {i["id"]: i["score"] for i in items if i["id"] in latest}, problems


def run_name(run_dir):
    """Folder name, prefixed with the parent run when the layout is <run>/gates/<arm>."""
    if run_dir.parent.name == "gates":
        return f"{run_dir.parent.parent.name}__{run_dir.name}"
    return run_dir.name


def truth_of(score):
    if score is None:
        return "none"
    if score >= 1.0:
        return "right"
    if score == 0.0:
        return "wrong"
    return "partial"


def grade_text(problem, text):
    """The grader's word on one text, as truth_of gives it."""
    if not problem or not str(text).strip():
        return "none"
    return truth_of(hive_grader.grade_detail(problem, text)["score"])


def by_question(rows):
    """One row per question that reached a final check: its verdicts in order,
    whether each text the judge read was right, and what was shipped."""
    out = {}
    for r in rows:
        if r["level"] == "final":
            q = out.setdefault(r["item"], dict(run=r["run"], item=r["item"], tier=r["tier"],
                                               shipped=r["shipped"], verdicts=[], truths=[]))
            q["verdicts"].append(r["verdict"])
            q["truths"].append(r["truth"])
    for q in out.values():
        pairs = list(zip(q["verdicts"], q["truths"]))
        accepted = [t for v, t in pairs if v == "accept"]
        q.update(first=q["verdicts"][0], last=q["verdicts"][-1],
                 wrong_seen="wrong" in q["truths"], caught=("reject", "wrong") in pairs,
                 right_seen="right" in q["truths"], false_alarm=("reject", "right") in pairs,
                 rescued=any(p == ("reject", "wrong") and ("accept", "right") in pairs[i + 1:]
                             for i, p in enumerate(pairs)),
                 rewrite_broke=accepted[-1:] == ["right"] and q["shipped"] == "wrong",
                 rewrite_fixed=accepted[-1:] == ["wrong"] and q["shipped"] == "right")
    return list(out.values())


def rate(a, b):
    return round(a / b, 3) if b else ""


def read_run(run_dir, mode, out_root):
    scores, problems = grade_run(run_dir)
    rows = []
    for log in sorted((run_dir / "logs").glob("*.log")):
        item = log.stem
        score = scores.get(item)
        for r in read_item_log(log):
            shipped, problem = truth_of(score), problems.get(item, {})
            graded = grade_text(problem, r["answer"])
            final = r["level"] == "final"
            r.update(run=run_name(run_dir), mode=mode, item=item,
                     tier=problem.get("tier"), shipped=shipped,
                     truth=graded if final else "none",
                     matches_key=not final and graded == "right",
                     final_wrong=not final and shipped == "wrong")
            rows.append(r)

    out = out_root / run_name(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    questions = by_question(rows)
    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    wrong = [q for q in questions if q["wrong_seen"]]
    right = [q for q in questions if q["right_seen"]]
    caught = [q for q in wrong if q["caught"]]
    alarms = [q for q in right if q["false_alarm"]]
    accepts = sum(r["verdict"] == "accept" for r in rows)
    rejects = sum(r["verdict"] == "reject" for r in rows)
    graded = [s for s in scores.values() if s is not None]
    summary = dict(run=run_name(run_dir), mode=mode, read_on=date.today().isoformat(),
                   items=len(scores), verdicts=accepts + rejects, accepts=accepts,
                   rejects=rejects, no_verdict=len(rows) - accepts - rejects,
                   accept_rate=rate(accepts, accepts + rejects),
                   final_checks=len(questions), final_wrong=len(wrong), caught=len(caught),
                   catch_rate=rate(len(caught), len(wrong)), final_right=len(right),
                   false_alarms=len(alarms), false_alarm_rate=rate(len(alarms), len(right)),
                   rescued=sum(q["rescued"] for q in questions),
                   rewrite_broke=sum(q["rewrite_broke"] for q in questions),
                   rewrite_fixed=sum(q["rewrite_fixed"] for q in questions),
                   grader_pass_rate=rate(sum(s >= 1.0 for s in graded), len(graded)),
                   launder_flags=sum(r["launder"] for r in rows))
    for t in (3, 4, 5):   # "caught/wrong" and "false alarms/right", per tier
        tw = [q for q in wrong if q["tier"] == t]
        tr = [q for q in right if q["tier"] == t]
        summary[f"t{t}_caught"] = f"{sum(q['caught'] for q in tw)}/{len(tw)}"
        summary[f"t{t}_false_alarms"] = f"{sum(q['false_alarm'] for q in tr)}/{len(tr)}"

    missed = [r for r in rows if r["truth"] == "wrong" and r["verdict"] == "accept"]
    refused = [r for r in rows if r["truth"] == "right" and r["verdict"] == "reject"]
    suspect_subs = [r for r in rows if r["final_wrong"] and r["verdict"] == "accept"]
    with open(out / "suspects.md", "w", encoding="utf-8") as f:
        f.write(f"# Suspects: {run_name(run_dir)} ({mode})\n\n"
                "Fill in `label:` by hand (e.g. ignored own working, tool-laundered, "
                "unchecked claim, judge right after all).\n")
        for title, group in [("Judge said YES to a wrong final answer", missed),
                             ("Judge said NO to a right final answer", refused),
                             ("Subtask accepted, but the item's final answer was wrong", suspect_subs)]:
            f.write(f"\n## {title} ({len(group)})\n")
            for r in group:
                flag = "  [number typed into run_code]" if r["launder"] else ""
                f.write(f"\n- {r['item']} {r['task']}{flag}\n  answer: {r['answer'][:300]}\n  label:\n")
    return summary


def update_history(path, summary):
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run"] != summary["run"]]
    rows.append(summary)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLS)
        w.writeheader()
        w.writerows(rows)


def show(v):
    return "n/a" if v == "" else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders (answers.jsonl + logs/)")
    ap.add_argument("--mode", default="text", help="latent or text (default text)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        if not (run / "answers.jsonl").exists() or not (run / "logs").is_dir():
            print(f"skip {run}: needs answers.jsonl and logs/")
            continue
        s = read_run(run, args.mode, args.out)
        update_history(args.out / "history.csv", s)
        print(f"{s['run']}: T3 caught {s['t3_caught']}, T4 caught {s['t4_caught']}; "
              f"{s['verdicts']} verdicts ({s['no_verdict']} checks gave none), accept rate {s['accept_rate']}, "
              f"catch rate {show(s['catch_rate'])} ({s['caught']}/{s['final_wrong']}), "
              f"false alarms {show(s['false_alarm_rate'])} ({s['false_alarms']}/{s['final_right']}), "
              f"rescued {s['rescued']}, right answers broken by the rewrite {s['rewrite_broke']}, "
              f"grader pass {s['grader_pass_rate']}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
