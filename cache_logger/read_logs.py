"""Read finished hive run logs and check the tier-3 judge against the grader.

Feed it one or more run folders (each holds answers.jsonl and logs/<item>.log,
the layout colony_gates writes). For every tier-3 verdict it records what the
judge said, and for final answers whether the grader says the answer was right.

    python cache_logger/read_logs.py adapters/gates_g6/gates/g6-v2.1-s0 --mode text

Writes, under cache_logger/out/ (or --out):
    <run>/verdicts.jsonl   one row per tier-3 verdict
    <run>/suspects.md      judge said yes to a wrong answer, or no to a right one
    history.csv            one row per run, replaced when a run is read again

Rule-based only: no LLM anywhere, so the same logs always give the same numbers.

Limits:
- Subtasks have no answer key. Their rows say truth="none"; final_wrong marks
  subtasks whose item's final answer was graded wrong (suspect, not proof).
- Catch rate and false-alarm rate count only rows with a known truth, which
  today means the root's final check.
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
REPORT = re.compile(r"agent=(agent_\w+) role=\w+ action='REPORT' payload=(.*)$")
CODE = re.compile(r"agent=(agent_\w+) role=\w+ action='TOOL' payload=(\{.*'tool_name': 'run_code'.*\})$")
NUMBER = re.compile(r"-?\d+\.\d+|-?\d{2,}")

HISTORY_COLS = ["run", "mode", "read_on", "items", "verdicts", "accepts", "rejects",
                "accept_rate", "final_checks", "final_wrong", "caught",
                "catch_rate", "final_right", "false_alarms", "false_alarm_rate",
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
    rows = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        m = REPORT.search(line)
        if m:
            last_report[m.group(1)] = unquote(m.group(2))
            continue
        m = CODE.search(line)
        if m:
            typed.setdefault(m.group(1), set()).update(code_numbers(m.group(2)))
            continue
        m = ACCEPT.match(line) or REJECT.match(line)
        if m:
            agent, task = m.groups()
            answer = last_report.get(agent, "")
            nums = set(NUMBER.findall(answer))
            rows.append(dict(agent=agent, task=task,
                             level="final" if task.startswith("root_task") else "subtask",
                             verdict="accept" if line.startswith("SUBTASK") else "reject",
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


def rate(a, b):
    return round(a / b, 3) if b else ""


def read_run(run_dir, mode, out_root):
    scores, problems = grade_run(run_dir)
    rows = []
    for log in sorted((run_dir / "logs").glob("*.log")):
        item = log.stem
        score = scores.get(item)
        for r in read_item_log(log):
            final_truth = truth_of(score)
            r.update(run=run_name(run_dir), mode=mode, item=item,
                     tier=problems.get(item, {}).get("tier"),
                     truth=final_truth if r["level"] == "final" else "none",
                     final_wrong=r["level"] == "subtask" and final_truth == "wrong")
            rows.append(r)

    out = out_root / run_name(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    finals = [r for r in rows if r["truth"] in ("right", "wrong")]
    wrong = [r for r in finals if r["truth"] == "wrong"]
    right = [r for r in finals if r["truth"] == "right"]
    caught = [r for r in wrong if r["verdict"] == "reject"]
    alarms = [r for r in right if r["verdict"] == "reject"]
    accepts = sum(r["verdict"] == "accept" for r in rows)
    graded = [s for s in scores.values() if s is not None]
    summary = dict(run=run_name(run_dir), mode=mode, read_on=date.today().isoformat(),
                   items=len(scores), verdicts=len(rows), accepts=accepts,
                   rejects=len(rows) - accepts, accept_rate=rate(accepts, len(rows)),
                   final_checks=len(finals), final_wrong=len(wrong), caught=len(caught),
                   catch_rate=rate(len(caught), len(wrong)), final_right=len(right),
                   false_alarms=len(alarms), false_alarm_rate=rate(len(alarms), len(right)),
                   grader_pass_rate=rate(sum(s >= 1.0 for s in graded), len(graded)),
                   launder_flags=sum(r["launder"] for r in rows))
    for t in (3, 4, 5):   # "caught/wrong" and "false alarms/right", per tier
        tw = [r for r in wrong if r["tier"] == t]
        tr = [r for r in right if r["tier"] == t]
        summary[f"t{t}_caught"] = f"{sum(r['verdict'] == 'reject' for r in tw)}/{len(tw)}"
        summary[f"t{t}_false_alarms"] = f"{sum(r['verdict'] == 'reject' for r in tr)}/{len(tr)}"

    missed = [r for r in wrong if r["verdict"] == "accept"]
    suspect_subs = [r for r in rows if r["final_wrong"] and r["verdict"] == "accept"]
    with open(out / "suspects.md", "w", encoding="utf-8") as f:
        f.write(f"# Suspects: {run_name(run_dir)} ({mode})\n\n"
                "Fill in `label:` by hand (e.g. ignored own working, tool-laundered, "
                "unchecked claim, judge right after all).\n")
        for title, group in [("Judge said YES to a wrong final answer", missed),
                             ("Judge said NO to a right final answer", alarms),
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
              f"{s['verdicts']} verdicts, accept rate {s['accept_rate']}, "
              f"catch rate {show(s['catch_rate'])} ({s['caught']}/{s['final_wrong']}), "
              f"false alarms {show(s['false_alarm_rate'])} ({s['false_alarms']}/{s['final_right']}), "
              f"grader pass {s['grader_pass_rate']}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
