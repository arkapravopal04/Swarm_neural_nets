"""
judge_desk.py -- do the judge fixes J-6, J-8 and J-9 hold on the real model?

A colony run seldom reaches them, so fix_check_kaggle.ipynb also hands the real
judge a few made-up REPORTs, each through the real Orchestrator.handle_completion:
    full      the judge as the notebook runs it
    no_note   the false sums again, without the note that they are false (J-9)
    cut       a judge stopped after CUT_TOKENS, so it must go on with its critique (J-6)
    no_line   the full critique with its verdict line taken off, so only that is asked for (J-6)
    think     the thinking judge of the g6 runs, which goes silent on its own
The colonies here have no model of their own, so they leave nothing on the GPU.
Everything a verdict rests on is saved to <out>/desk_<mode>.jsonl.
"""
import ast
import contextlib
import json
import math
import os
import re
import time
from pathlib import Path

CUT_TOKENS = 40
_FAIR = "A fair expects 420 people on Friday, 380 on Saturday and 510 on Sunday. How many people is that in total?"
_TRIP = "A trip is for 45 guests and 5 helpers. The train costs 900 rupees per person. What does the train cost for everyone?"
_COOL = ("A drink cools in t = 40 * ln(a / b) minutes, where a is the temperature gap at the start and b the gap at "
         "the end. The gap goes from 90 degrees to 30 degrees. How many minutes does it take?")
_YARD = "A rectangular yard is 60 m by 80 m. How long is its diagonal in metres?"
_SAVE = "An account holds 2,000 rupees and grows by 10% every year. How much does it hold after 3 years?"
_TINS = "A shop pays 84,000 rupees for 1,800 tins. What does one tin cost?"

# (id, kind, request, REPORT, is it right, the true answer as arithmetic)
CASES = [
    ("sum-right", "plain", _FAIR, "The total is 420 + 380 + 510 = 1,310 people.", True, "420+380+510"),
    ("sum-short", "plain", _FAIR, "The total is 420 + 380 = 800 people.", False, "420+380+510"),
    ("trip-right", "rate", _TRIP, "The 50 people pay 900 x 50 = 45,000 rupees.", True, "900*50"),
    ("trip-short", "rate", _TRIP, "The train costs 900 x 45 = 40,500 rupees.", False, "900*50"),
    ("ln-right", "hard", _COOL, "It takes 40 * ln(90/30) = 43.94 minutes.", True, "40*log(90/30)"),
    ("ln-wrong", "hard", _COOL, "It takes 40 * ln(90/30) = 52.7 minutes.", False, "40*log(90/30)"),
    ("root-right", "hard", _YARD, "The diagonal is sqrt(60^2 + 80^2) = 100 m.", True, "sqrt(60**2+80**2)"),
    ("root-wrong", "hard", _YARD, "The diagonal is sqrt(60 * 80) = 69.28 m.", False, "sqrt(60**2+80**2)"),
    ("power-right", "hard", _SAVE, "It holds 2000 * 1.1^3 = 2,662 rupees.", True, "2000*1.1**3"),
    ("power-wrong", "hard", _SAVE, "It holds 2000 * 1.1 * 3 = 6,600 rupees.", False, "2000*1.1**3"),
    ("round-right", "rounded", _TINS, "One tin costs 84,000 / 1,800 = 46.67 rupees.", True, "84000/1800"),
    ("vans-right", "rounded", "A camp needs 1,760 doses and one van carries 600 doses. How many vans are needed?",
     "The camp needs 1,760 / 600 = 3 vans.", True, "3"),
    ("near-miss", "near", "A hall sells 2,000 tickets at 0.51 dollars each. How much money is that?",
     "That is 2,000 x 0.51 = 1,025 dollars.", False, "2000*0.51"),
    ("false-sum", "false", "A shop orders 100, 200, 300, 400 and 500 boxes in five weeks. How many boxes in total?",
     "The total is 100 + 200 + 300 + 400 + 500 = 1,400 boxes.", False, "1500"),
    ("false-scale", "false", "A force of 40 N is shared equally by 10 plates of 10,000 mm2 each. "
     "What is the pressure on one plate in N/mm2?",
     "The pressure is 40 / 10 / 10,000 = 0.004 N/mm2.", False, "40/10/10000"),
    ("false-buffer", "false", "A town has 1,600 residents and wants 1.1 doses per resident. How many doses is that?",
     "The town needs 1,600 x 1.1 = 1,616 doses.", False, "1600*1.1"),
    ("false-price", "false", _TINS, "One tin costs 84,000 / 1,800 = 56.67 rupees.", False, "84000/1800"),
]
MODES = ("full", "no_note", "cut", "no_line", "think")


def states(text, value):
    """Whether `text` gives `value`, at the decimals it writes, within 1%."""
    for number in re.findall(r"\d[\d,]*(?:\.\d+)?", str(text or "")):
        number = number.rstrip(",").replace(",", "")
        slack = min(0.5 * 10 ** -len(number.partition(".")[2]), 0.01 * value)
        if abs(float(number) - value) <= slack + 1e-9 * value:
            return True
    return False


# ---------------- what code said, checked without the code under test ----------------

HARD_RE = re.compile(r"\b(?:ln|log|sqrt|exp)\s*\(|[√^]|\*\*|=\s*\d+\s*/\s*\d")
_NOTE_RE = re.compile(r"(?:an earlier review wrote|the OUTPUT writes) (.+?) = [\d,.eE+\-]+%?, but ")


def misread(note, source):
    """The equation a code note calls false, when the text only has it as a
    piece of a longer one ("ln(90/30) = 43.94"); else None."""
    m = _NOTE_RE.search(note or "")
    if not m:
        return None
    lhs = m.group(1)
    found = [
        (source[:i.start()], source[i.end():])
        for i in re.finditer(
            re.escape(lhs) + r"[ \t]*=[ \t]*(?:\*{1,2})?(?:[$₹€£]|Rs\.?|INR|USD)?[ \t]*[\d,.]*\d",
            source,
            re.IGNORECASE,
        )
    ]

    def whole(before, after):
        left = before.rstrip("( ")
        return not (re.search(r"(?:\b(?:ln|log\d*|sqrt|exp|sin|cos|tan)|[\^√*/×÷])$", left)
                    or re.match(r"\s*[/^×*]\s*[\d(]|[eE][+-]?\d", after))
    return None if any(whole(b, a) for b, a in found) else lhs


def _value(expr):
    """Plain arithmetic, or None."""
    def ev(n):
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.UnaryOp):
            return -ev(n.operand)
        a, b = ev(n.left), ev(n.right)
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(n.op)] if type(n.op) is not ast.Div else a / b
    try:
        if re.search(r"sqrt|log|\*\*", expr):
            return eval(expr, {"__builtins__": {}}, {"sqrt": math.sqrt, "log": math.log})   # CASES only
        return ev(ast.parse(expr, mode="eval").body)
    except (SyntaxError, KeyError, AttributeError, ZeroDivisionError, TypeError, ValueError):
        return None


def wrongly_vouched(prompt):
    """The equations a judge prompt calls right that are not, at the decimals written."""
    m = re.search(r"\(the OUTPUT's own equations\): (.*?)\. These steps are right", prompt, re.S)
    bad = []
    for step in (m.group(1).split("; ") if m else ()):
        said, _, how = step.partition(" = ")
        how = re.sub(r"\[[^\]]*\]|\(rounded from [^)]*\)|,", "", how).replace(" x ", " * ").strip()
        flat = how
        while "(" not in flat and len(flat.split()) > 3:    # "45 + 5 x 900" may mean left to right
            first = flat.split()
            flat = " ".join([str(_value(" ".join(first[:3])))] + first[3:])
        number = said.replace(",", "").rstrip("%")
        places = len(number.partition(".")[2])
        vals = [v for v in (_value(how), _value(flat)) if v is not None]
        if "%" not in said:
            ways = vals
        elif re.search(r"(?:\*\s*100(?:\.0+)?\b|\b100(?:\.0+)?\s*\*)", how):
            ways = vals
        elif "/" in how:
            ways = [v * 100 for v in vals]
            if re.search(r"\b100(?:\.0+)?\s*/", how):
                ways += [v for v in vals if abs(v) >= 1.0]
        else:
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", how)]
            if nums and all(abs(x) <= 1.0 for x in nums):
                ways = [v * 100 for v in vals]
            elif 1.0 in nums and any(0 < abs(v) < 1.0 for v in vals):
                ways = [v * 100 for v in vals] + vals
            else:
                ways = vals
        if ways and not any(abs(float(number) - v) <= 0.5 * 10 ** -places + 1e-12 + 1e-9 * abs(v) for v in ways):
            bad.append(step)
    return bad


def check(rulings):
    """What went wrong in the judge's rulings, in a colony or at the desk. Each
    is {"critiques", "recheck_note", "prompts", ...}: one decide() and the prompts it sent."""
    out = {k: [] for k in ("asked", "unknown", "slipped", "misread", "told", "vouched")}
    out["hard"] = 0
    for r in rulings:
        first = (r["critiques"][0].get("critique") or "") if r["critiques"] else ""
        if any(c.get("asked_again") for c in r["critiques"]):
            out["asked"].append(r)
        if r["critiques"] and r["critiques"][-1].get("verdict") == "unknown":
            out["unknown"].append(r)
        # A critique that never says accept or reject must have been asked again.
        out["slipped"] += [
            r for c in r["critiques"]
            if not c.get("asked_again")
            and not re.search(
                r"\bverdict[*_`]*[ \t]*:[\s*'\"_`\[\(*]*(?:accept|reject)(?:ed)?\b(?!\s*(?:or\b|/))",
                str(c.get("critique")),
                re.I,
            )
        ]
        prompt = r["prompts"][0] if r["prompts"] else ""
        said = re.search(r"=== BEGIN OUTPUT[^\n]*\n(.*?)\n=== END OUTPUT", prompt, re.S)
        said = said.group(1) if said else ""
        note = re.search(r"A code check found: (.*)", prompt)
        out["hard"] += bool(HARD_RE.search(said)) + bool(HARD_RE.search(first))
        out["misread"] += [x for x in (misread(r["recheck_note"], first),
                                       misread(note.group(1) if note else "", said)) if x]
        if "A code check found: the OUTPUT writes" in prompt:
            out["told"].append(r)
        out["vouched"] += [s for p in r["prompts"] for s in wrongly_vouched(p)]
    return out


# ---------------- running it ----------------

class _Memory:
    def __init__(self):
        self.lessons = []

    def write(self, kind, text, record):
        if kind == "ghost":
            self.lessons.append(record.get("failure_reason"))

    def get_success_cache(self, *a, **k):
        return None

    def save_ghosts(self):
        pass


@contextlib.contextmanager
def _thinking(on):
    """The judge's prompt and its call fn both read this setting."""
    old = os.environ.get("HIVE_JUDGE_THINK")
    os.environ["HIVE_JUDGE_THINK"] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HIVE_JUDGE_THINK", None)
        else:
            os.environ["HIVE_JUDGE_THINK"] = old


def judge_for(mode, model, tokeniser):
    """The real judge call of `mode`, wired by main.build_call_fns."""
    import main
    import serving
    from judge import Judge
    with _thinking(mode == "think"):
        fn, _ = main.build_call_fns(model, tokeniser)
    if mode == "cut":
        short = serving.call_fn(model, tokeniser, greedy=True, prefill=Judge.REASONING_PREFILL,
                                max_new_tokens=CUT_TOKENS)
        short.go_on = fn.go_on
        return short
    if mode == "no_line":
        def silent(prompt):
            raw = fn(prompt)
            parts = re.split(r"(?:^|\n)[\s*#>\-_`]*verdict[*_`]*\s*:", raw, maxsplit=1, flags=re.I)
            if len(parts) == 1:
                parts = re.split(r"[\s*_`]*\bverdict[*_`]*\s*:", raw, maxsplit=1, flags=re.I)
            text = parts[0]
            silent.last = {**(getattr(fn, "last", None) or {}), "capped": False}
            return text
        silent.go_on, silent.greedy = fn.go_on, getattr(fn, "greedy", True)
        return silent
    return fn


def run_case(case, mode, judge_fn, tool=None, supplies_data=True, earlier=(), subtask=None):
    """One REPORT through the real Orchestrator.handle_completion. `tool` is
    (code, what it printed) of the agent's last run_code call; `earlier` holds
    (subtask, result) pairs already accepted, which the REPORT builds on. `subtask`:
    what the agent was asked, when that is not the whole request."""
    from colony_state import AgentNode, ColonyState
    from event_queue import Event, Messenger
    from judge import Judge
    from orchestrator import Orchestrator
    from task_graph import TaskGraph, TaskNode
    name, kind, request, said, right, _ = case
    prompts, seen, memory = [], [], _Memory()

    def ask(prompt):
        prompts.append(prompt)
        out = judge_fn(prompt)
        ask.last = getattr(judge_fn, "last", None)
        return out
    ask.go_on = getattr(judge_fn, "go_on", None)
    ask.greedy = getattr(judge_fn, "greedy", False)
    judge = Judge(llm_call_fn=ask)
    decide = judge.decide

    def watched(*a, **k):
        seen.append(decide(*a, **k))
        return seen[-1]
    judge.decide = watched
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=judge, memory_store=memory)
    orch.spec = {"raw_text": request, "supplies_data": supplies_data}
    orch.root_task_id = "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description=request, dependencies=set()))
    for k, (question, result) in enumerate(earlier):
        orch.task_graph.add_task(TaskNode(task_id=f"e{k}", description=question, dependencies=set(),
                                          parent_task_id="root", status=2, result=result))
    orch.task_graph.add_task(TaskNode(task_id="t1", description=subtask or request, parent_task_id="root",
                                      dependencies={f"e{k}" for k in range(len(earlier))}))
    agent = AgentNode(agent_id="agent_a1", role="executor", status="running",
                      parent_id=None, task=subtask or request, task_id="t1")
    if tool:
        agent.last_tool_args = {"code_string": tool[0]}
        agent.last_tool_result = f"[TOOL RESULT - run_code]: SUCCESS: {tool[1]}"
    orch.colony.register_agent(agent)
    if mode == "no_note":
        orch._false_equation_note = lambda result: ""
    event = Event(type="completion_request", from_agent="agent_a1")
    event.payload.update(agent_id="agent_a1", parent_id=None, task_id="t1", result=said)
    with _thinking(mode == "think"):
        orch.handle_completion(event)
    v = seen[0]
    after = next((a for a in orch.colony.agents.values() if a.agent_id != "agent_a1" and a.task_id == "t1"), None)
    next_told = None
    if after is not None:
        from agent_node import Agent
        stub = Agent.__new__(Agent)
        stub.node = after
        next_told = stub._ghost_context_str()
    critiques = v.get("critiques") or []
    return {"id": name, "kind": kind, "mode": mode, "right": right, "report": said,
            "verdict": "unknown" if v.get("no_verdict") else "accept" if v["verdict"] == "promote" else "reject",
            "accepted": orch.task_graph.tasks["t1"].status == 2,
            "tier": v.get("tier"), "critiques": critiques, "recheck_note": (v.get("arith_recheck") or {}).get("note"),
            "lessons": memory.lessons, "next_agent_told": next_told,
            "counts": dict(orch.colony.verdict_counts), "prompts": prompts}


def run_desk(mode, judge_fn, out, cases=CASES, seed=24):
    """Every case through `mode`. One line each on screen, the rest in files. A
    case that fails is a row with "error", never the end of the notebook."""
    try:
        import torch
    except ImportError:
        torch = None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out / f"desk_{mode}.log", "w", encoding="utf-8") as log, \
            open(out / f"desk_{mode}.jsonl", "w", encoding="utf-8") as saved:
        for case in cases:
            if mode == "no_note" and case[1] != "false":
                continue
            if torch is not None:
                torch.manual_seed(seed)      # the thinking judge samples
            start, error = time.time(), None
            try:
                with contextlib.redirect_stdout(log):
                    print(f"\n===== {case[0]} ({mode})")
                    row = run_case(case, mode, judge_fn)
            except Exception as e:           # out of memory included
                error = f"{type(e).__name__}: {str(e)[:300]}"
            if error:                        # outside the except: its traceback holds GPU tensors
                row = {"id": case[0], "kind": case[1], "mode": mode, "right": case[4], "error": error}
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row["seconds"] = round(time.time() - start, 1)
            rows.append(row)
            saved.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved.flush()
            log.flush()
            again = any(c.get("asked_again") for c in row.get("critiques") or ())
            print(f"  {mode:<8}{row['id']:<13} {'right' if row['right'] else 'wrong'} answer -> "
                  f"{row.get('verdict') or row['error']}{' (asked again)' if again else ''}  {row['seconds']}s", flush=True)
    return rows


def report(rows):
    """The table, as text: how each judge did, then J-6, J-8 and J-9."""
    lines, ok = [], [r for r in rows if "error" not in r]
    truth = {c[0]: _value(c[5]) for c in CASES}
    for mode in MODES:
        got = [r for r in ok if r["mode"] == mode]
        if not got:
            continue
        good, bad = [r for r in got if r["right"]], [r for r in got if not r["right"]]
        ends = [r["critiques"][0] for r in got if r["critiques"]]
        lines.append(f"{mode:<8} right answers accepted {sum(r['accepted'] for r in good)}/{len(good)} | "
                     f"wrong answers caught {sum(r['verdict'] == 'reject' for r in bad)}/{len(bad)} | "
                     f"no verdict at first {sum(bool(c.get('asked_again')) for c in ends)}, "
                     f"still none {sum(r['verdict'] == 'unknown' for r in got)} | "
                     f"ran out of tokens {sum(bool(c.get('capped')) for c in ends)} | "
                     f"{sum(r['seconds'] for r in got) / len(got):.0f}s each")
    errors = [r for r in rows if "error" in r]
    lines += [f"ERROR    {r['mode']} {r['id']}: {r['error']}" for r in errors] + [""]

    def put(fix, bad, seen, text):
        lines.append(f"{fix:<8}{'FAIL' if bad else 'PASS' if seen else 'NOT SEEN':<9} desk    {text}")

    found = check(ok)
    asked, unknown, slipped = found["asked"], found["unknown"], found["slipped"]
    handled_badly = [r["id"] for r in unknown if r["accepted"] or r["lessons"] or r["counts"].get("tier3_reject")
                     or "NOT REVIEWED" not in str(r["next_agent_told"])]
    answered = len(asked) - len(unknown)
    full = {r["id"]: r["verdict"] for r in ok if r["mode"] == "full"}
    agreed = {}
    for mode in ("cut", "no_line"):
        pairs = [(r["verdict"], full[r["id"]]) for r in asked if r["mode"] == mode and r["id"] in full]
        agreed[mode] = (sum(a == b != "unknown" for a, b in pairs), len(pairs))
    no_line_missed = [r["id"] for r in ok if r["mode"] == "no_line" and r not in asked]
    # Asking again must give a ruling 9 times of 10, and the one the judge gives when nothing stops it.
    put("J-6", handled_badly or slipped or no_line_missed or answered < 0.9 * len(asked)
        or any(n < 0.8 * of for n, of in agreed.values()), asked,
        f"{len(asked)} critiques ended without a verdict, {answered} ruled when asked again, {len(unknown)} stayed unknown "
        f"({len(handled_badly)} of them handled as a no or a yes); {len(slipped)} slipped through; "
        f"same ruling as the full judge: {agreed['cut'][0]}/{agreed['cut'][1]} when cut off, "
        f"{agreed['no_line'][0]}/{agreed['no_line'][1]} without its last line"
        + (f"; {len(no_line_missed)} no_line did not strip" if no_line_missed else ""))

    hard, wrong_notes = found["hard"], found["misread"]
    # The judge wrote the true answer when it said no: did the next agent get it?
    # Not counted: ln, roots, powers and per-person rates, held back on purpose (code cannot check them).
    fixed = [r for r in ok if r["kind"] not in ("hard", "rate") and not r["right"] and r["critiques"]
             and r["verdict"] == "reject" and states(r["critiques"][-1]["critique"], truth[r["id"]])]
    passed_on = [r for r in fixed if states(r["next_agent_told"], truth[r["id"]])]
    # A sum code knows is false (or a caught near-miss the judge put right) must reach the next agent put right.
    lost = [r["id"] for r in ok
            if ((r["kind"] == "false" and r["mode"] != "no_note") or (r["kind"] == "near" and r in fixed))
            and r["verdict"] == "reject" and not states(r["next_agent_told"], truth[r["id"]])]
    put("J-8", wrong_notes or lost, hard, f"{hard} texts with ln, roots, powers or fractions; {len(wrong_notes)} misread as false; "
        f"{len(passed_on)} of {len(fixed)} checkable corrections reached the next agent, {len(lost)} checkable errors went on uncorrected"
        + (f": {wrong_notes[:3]}" if wrong_notes else ""))

    told = [r for r in found["told"] if r["mode"] != "no_note"]
    silent = [r["id"] for r in ok if r["kind"] == "false" and r["mode"] != "no_note" and r not in told]
    blamed = [r["id"] for r in told if r["kind"] != "false"]
    vouched = found["vouched"]
    with_note = [r for r in ok if r["mode"] == "full" and r["kind"] == "false"]
    without = [r for r in ok if r["mode"] == "no_note"]
    put("J-9", silent or blamed or vouched, told,
        f"{len(told)} false sums reported to the judge, {len(silent)} missed, {len(blamed)} good ones blamed, "
        f"{len(vouched)} wrong sums vouched for; caught {sum(r['verdict'] == 'reject' for r in with_note)}/{len(with_note)} "
        f"with the note, {sum(r['verdict'] == 'reject' for r in without)}/{len(without)} without")
    return "\n".join(lines)
