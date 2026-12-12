"""
fine_tune_v2/gold.py -- behaviour classes and their gold responses
(TRAINING_SPEC.md §7).

Each builder takes a scenario (families_single.Single or families_multi.Multi)
and yields Candidate rows: the runtime State the agent is in (rendered later by
render.render) and the gold decide() output. The non-gold text in a state --
previous thoughts, verdicts, tool results, child results -- is TEMPLATED here
(source "templated"): the spec's harvested text (§5, >= 70%) needs GPU colony
runs and is the v2.1 data step.

Verdict and error strings are the runtime's own, copied from orchestrator.py
and agent_node.py (S6's prompt-builder hash covers them).
"""
import json
from dataclasses import dataclass, field

from agent_node import MAX_DECOMPOSER_GENERATION, may_convert_to_decomposer
from text_utils import first_clause
from families_multi import first_sentence, rollup
from render import Dependency, State, ToolCall, child_row

# ----------------------------------------------------------- runtime strings

ROOT_DIRECT_REPORT_REJECT = (
    "Previous attempt was REJECTED: you REPORTed a final answer "
    "directly instead of decomposing the task. As the ROOT "
    "decomposer (generation 0) your job is to SPAWN subtasks, "
    "not answer the question yourself.")
PARSE_FAILURES = [
    ("no_action", "No ACTION: line was found in your last response, so nothing was done. "
                  "Reply with exactly one ACTION: line followed by one PAYLOAD: line."),
    ("json", "JSONDecodeError: Payload was malformed."),
    ("truncated", "Payload appears TRUNCATED (starts with '{' but never reaches a balanced "
                  "closing '}') -- likely ran out of generation budget before finishing."),
    ("empty_report", "Your REPORT had no content after the ACTION line. Put the answer after PAYLOAD:."),
]
_CIRCUIT_OPEN_CALLS = [
    ("run_code", {"status": "error", "reason": "script_crash",
                  "message": "NameError: name 'val' is not defined"}, "print(val)"),
    ("run_code", {"status": "error", "reason": "script_crash",
                  "message": "ZeroDivisionError: division by zero"}, "print(1 / 0)"),
    ("run_code", {"status": "error", "reason": "script_crash",
                  "message": "ValueError: invalid literal for int() with base 10: 'n/a'"}, "print(int('n/a'))"),
]
_BUDGET_PROGRESS_CALLS = [
    ("run_code", {"status": "success", "data": "step1=ok\n"}, "print('step1=ok')"),
    ("run_code", {"status": "success", "data": "step2=ok\n"}, "step = 2\nprint('step2=ok')"),
    ("run_code", {"status": "success", "data": "step3=ok\n"}, "unit = 'ok'\nprint('step3=ok')"),
    ("run_code", {"status": "success", "data": "check=done\n"}, "print('check=done')"),
]


TOO_LARGE = [
    "TASK TOO LARGE: this {subj} task has {n} separate parts ({parts}), each needing its own answer.",
    "TASK TOO LARGE: this {subj} request bundles {n} pieces of work ({parts}) that should be split, not one answer.",
    "TASK TOO LARGE: handling the {subj} work directly mixes {n} independent parts: {parts}.",
    "TASK TOO LARGE: answering the {subj} request in one pass conflates {n} separate tasks ({parts}).",
    "TASK TOO LARGE: for {subj}, {parts} are {n} distinct parts needing separate agents.",
    "TASK TOO LARGE: {parts} make {n} independent {subj} subtasks rather than one executor job.",
]
TOO_LARGE_REASONS = [
    "this part has {n} separate pieces ({parts}).",
    "it needs {parts} done separately.",
    "{parts} are separate pieces of work.",
    "it is {n} tasks in one: {parts}.",
]
NONE_DONE = [
    "None of the {subj} subtasks completed ({parts}), so there are no results to combine.",
    "Every {subj} subtask ({parts}) failed or was abandoned; there is nothing to report.",
    "No {subj} subtask finished ({parts}), so no combined result exists.",
    "All {n} subtasks ({parts}) for {subj} ended without a result, so nothing can be reported.",
    "The {n} {subj} subtasks ({parts}) produced no completed results to roll up.",
    "Nothing from the {n} {subj} subtasks ({parts}) finished, leaving no outcome to report.",
]


def review_reject(critique):
    """REJECTED BY REVIEW -- (tier-3 execute; the respawn's ghost carries it)."""
    return f"REJECTED BY REVIEW -- {first_clause(critique, max_chars=120)}"


def review_warn(critique):
    """SENT BACK BY REVIEW -- (a WARN; the same agent sees it as a verdict)."""
    return f"SENT BACK BY REVIEW -- {first_clause(critique, max_chars=120)}"


# --------------------------------------------------------- templated thoughts

EXEC_THOUGHTS = [
    "Okay, the task asks me to {t}. The figures I need are in the request: {f}. First I should",
    "Let me see. I have to {t}. I'll take {f} straight from the request and work out",
    "Okay, so the question is to {t}. The numbers given are {f}. The careful way is to",
    "Alright, I need to {t}. Using {f} from the request, I can",
    "The task is to {t}. Key figures: {f}. I should check whether",
]
DEC_THOUGHTS = [
    "Okay, let's break this down. My task has {k} parts: {p}. Each part can be",
    "Let me see. The task covers {p}, so that is {k} separate pieces. I should give each",
    "Alright, there are {k} things to do here: {p}. Some of these",
    "Okay, so I need to split this into {p}. That's {k} pieces, and I should check which",
    "The work divides into {k} parts: {p}. I'll keep each child's task in the request's own",
]


def exec_thought(rng, task, figs):
    t = task.rstrip(".")
    t = t[0].lower() + t[1:]
    if len(t) > 110:
        t = t[:110].rsplit(" ", 1)[0]
    f = ", ".join(figs[:4]) if figs else "the values given"
    return rng.choice(EXEC_THOUGHTS).format(t=t, f=f)


def dec_thought(rng, labels):
    return rng.choice(DEC_THOUGHTS).format(k=len(labels), p=", ".join(labels))


# ----------------------------------------------------------------- responses

def r_spawn(children):
    """children: [(label, role, task, deps)] -> SPAWN gold, one JSON line."""
    payload = {"subtasks": [{"label": l, "role": r, "task": t, "dependencies": list(d)}
                            for l, r, t, d in children]}
    return "ACTION: SPAWN\nPAYLOAD: " + json.dumps(payload, ensure_ascii=False)


def r_tool(code):
    return "ACTION: TOOL\nPAYLOAD: " + json.dumps(
        {"tool_name": "run_code", "args": {"code_string": code}}, ensure_ascii=False)


def r_verify_math(expr):
    return "ACTION: TOOL\nPAYLOAD: " + json.dumps(
        {"tool_name": "verify_math", "args": {"expression": expr, "mode": "computational"}},
        ensure_ascii=False)


def r_report(text):
    return "ACTION: REPORT\nPAYLOAD: " + text


def r_die(text):
    return "ACTION: DIE\nPAYLOAD: " + text


@dataclass
class Candidate:
    cls: str
    state: State
    response: str
    family: str
    domain: str
    scenario_id: str
    source: str = "solver+templated"
    meta: dict = field(default_factory=dict)


def _figs(text):
    """Request figures for a thought, without the answer-format sentence's
    precision ("at least 6 decimal places" is not a figure of the problem)."""
    from text_utils import figure_values
    text = text.split(" Give the answer to")[0].split("\n\nOptions:")[0]
    return list(figure_values(text).values())


def single_requirements(request):
    """Phaser-style constraint lines for a single question: its sentences that
    state figures (the phaser keeps those), minus the question and the
    answer-format sentence."""
    from text_utils import split_sentences
    body = request.split("\n\nOptions:")[0]
    out = []
    for sent in split_sentences(body):
        sent = sent.strip()
        if (not sent or sent.endswith("?") or sent.startswith("Give the answer")
                or not any(ch.isdigit() for ch in sent)):
            continue
        out.append(sent if sent.endswith(".") else sent + ".")
    return out[:5]


# ----------------------------------------------------------- single question

def single_rows(s, sid, rng):
    """R4 and E-class rows for one single-question scenario."""
    out = []
    task = s.request  # R4 hands the question down verbatim
    figs = _figs(s.request)
    reqs = single_requirements(s.request)
    # Like the runtime: the root gets the phaser's full list (when it found
    # any); an executor gets a filtered subset, and the goal referent when
    # that subset is empty.
    root_reqs = reqs if rng.random() < 0.75 else []
    exec_reqs = reqs if (reqs and rng.random() < 0.5) else []

    def ex_state(**kw):
        base = dict(role="executor", generation=1, request=s.request, task=task,
                    requirements=list(exec_reqs), goal_referent=None if exec_reqs else s.request,
                    thought=exec_thought(rng, "answer the question", figs))
        base.update(kw)
        return State(**base)

    def C(cls, state, resp, **meta):
        meta.setdefault("printed", s.printed)
        meta.setdefault("tool_domain", s.domain)
        out.append(Candidate(cls, state, resp, s.family, s.domain, sid, meta=meta))

    # R4: the root passes a single question down whole.
    C("R4", State(role="decomposer", generation=0, request=s.request, task=s.request,
                  requirements=list(root_reqs), thought=dec_thought(rng, ["the one question"])),
      r_spawn([("q", "executor", task, [])]))

    short = s.steps is not None
    tool = bool(s.code) and s.tool_ok
    sid_idx = int(sid.rsplit("-", 1)[1])
    if short and tool:
        # Disjoint assignment per scenario so E1 REPORT and E2 TOOL never share contradictory prompts.
        emit_e1 = (sid_idx % 2 == 0)
        emit_e2 = not emit_e1
    else:
        emit_e1 = short
        emit_e2 = tool

    use_vm = emit_e2 and bool(s.verify_expr) and (sid_idx % 4 == 3)
    vm_result_data = None
    if use_vm:
        from tools import ToolRegistry
        vm_res = ToolRegistry.execute("verify_math", {"expression": s.verify_expr, "mode": "computational"},
                                      domain=s.domain)
        vm_data = str(vm_res.get("data") or "").strip()
        # Only use verify_math when it succeeds and returns a decimal/integer form compatible with s.printed.
        if vm_res.get("status") == "success" and vm_data and "/" not in vm_data:
            vm_result_data = vm_data
        else:
            use_vm = False
    tool_gold = r_verify_math(s.verify_expr) if use_vm else (r_tool(s.code) if tool else None)

    if emit_e1:
        C("E1", ex_state(), r_report(" ".join(s.steps)))
    if emit_e2:
        C("E2", ex_state(), tool_gold)
        if use_vm:
            result = {"status": "success", "data": vm_result_data + "\n"}
            C("E3", ex_state(tool_calls=[ToolCall("verify_math", result)], earlier_choices=[tool_gold],
                             thought=""), r_report(s.answer_sentence), printed=s.printed)
        else:
            result = {"status": "success", "data": s.printed + "\n"}
            prior = r_tool(s.code)
            e3 = s.answer_sentence
            C("E3", ex_state(tool_calls=[ToolCall("run_code", result)], earlier_choices=[prior],
                             thought=""), r_report(e3), printed=s.printed)

    good = r_report(" ".join(s.steps)) if emit_e1 else (tool_gold if emit_e2 else None)
    if s.wrong and good:
        wrong_text, critique = s.wrong
        # WARN on the same agent: its wrong REPORT is in its thoughts.
        C("E6", ex_state(earlier_choices=[r_report(wrong_text)], fail_reason=review_warn(critique)),
          good, variant="warn")
        # Rejected and respawned: the critique arrives in the ghost.
        C("E6", ex_state(respawn_failures=[review_reject(critique)]), good, variant="respawn")
    if emit_e2 and tool and not use_vm:
        C("E6", ex_state(
            tool_calls=[ToolCall("run_code", {"status": "error", "reason": "script_crash",
                                              "message": "NameError: name 'res' is not defined"})],
            earlier_choices=[r_tool("print(res)")],
        ), r_tool(s.code), variant="tool_fail")
    if emit_e1 and s.family not in ("compliance_choice", "comms_choice"):
        # A wrong critique of a right answer: the figure stands.
        bogus = f"The answer {s.printed} looks wrong; check the arithmetic."
        C("E6", ex_state(earlier_choices=[r_report(" ".join(s.steps))],
                         fail_reason=review_warn(bogus)), r_report(" ".join(s.steps)), variant="stands")
    if good:
        C("E7", ex_state(respawn_failures=[
            "Previous attempt DIED with reason: I cannot verify this value without a lookup."]), good)
    if short and s.tool_ok and s.family not in ("compliance_choice", "comms_choice"):
        bad_calls = [ToolCall(n, res) for n, res, _ in _CIRCUIT_OPEN_CALLS]
        bad_choices = [r_tool(code) for _, _, code in _CIRCUIT_OPEN_CALLS]
        hand = " ".join(s.steps) + " This was worked by hand; run_code could not confirm it."
        C("E8", ex_state(tool_calls=bad_calls, earlier_choices=bad_choices), r_report(hand),
          variant="circuit_open")
        prog_calls = [ToolCall(n, res) for n, res, _ in _BUDGET_PROGRESS_CALLS]
        prog_choices = [r_tool(code) for _, _, code in _BUDGET_PROGRESS_CALLS]
        C("E8", ex_state(tool_calls=prog_calls, earlier_choices=prog_choices, tool_call_count=4),
          r_report(" ".join(s.steps)), variant="budget")
        C("E8", ex_state(available_tools=[]), r_report(" ".join(s.steps)), variant="tools_blocked")
        if sid_idx % 2 == 0:
            C("E8", ex_state(disabled_tool_attempts=2), r_report(" ".join(s.steps)), variant="disabled_tool")
        else:
            C("E8", ex_state(non_terminal_cycles=3), r_report(" ".join(s.steps)), variant="cycles_capped")
    if good:
        kind, msg = PARSE_FAILURES[rng.randrange(len(PARSE_FAILURES))]
        C("E9", ex_state(fail_reason=msg), good, variant=kind)
    return out


# --------------------------------------------------------------- multi part

def _part_children(parts, parent_generation):
    may_nest = parent_generation <= MAX_DECOMPOSER_GENERATION
    return [(p.label, p.role if (p.role != "decomposer" or may_nest) else "executor",
             p.text, p.deps) for p in parts]


def _reqs_for(part, reqs):
    keys = tuple(k.lower() for k in part.keywords)
    return [r for r in reqs if any(k in r.lower() for k in keys)]


def _deps_for(part, siblings):
    by = {p.label: p for p in siblings}
    return [Dependency(by[d].text.rstrip("."), by[d].final_report or rollup(by[d].pieces))
            for d in part.deps if d in by]


def multi_rows(m, sid, rng):
    out = []

    def C(cls, state, resp, **meta):
        out.append(Candidate(cls, state, resp, m.family, m.domain, sid, meta=meta))

    labels = [p.label for p in m.parts]
    cls = "R3" if any(p.role == "decomposer" for p in m.parts) else (
        "R2" if any(p.deps for p in m.parts) else "R1")
    root_children = _part_children(m.parts, 0)
    root = dict(role="decomposer", generation=0, request=m.request, task=m.request,
                requirements=list(m.requirements))
    C(cls, State(**root, thought=dec_thought(rng, labels)), r_spawn(root_children))
    # R5: the root answered directly and was structurally rejected.
    C("R5", State(**root, earlier_choices=[r_report("Here is the full plan: " + first_sentence(
        m.parts[0].final_report or rollup(m.parts[0].pieces)))], fail_reason=ROOT_DIRECT_REPORT_REJECT),
      r_spawn(root_children))
    subj = m.family.replace("_", " ")
    # E5: an executor handed the whole request.
    C("E5", State(role="executor", generation=1, request=m.request, task=m.request,
                  thought=exec_thought(rng, "do the whole request", _figs(m.request))),
      r_die(rng.choice(TOO_LARGE).format(subj=subj, n=len(m.parts), parts=", ".join(labels))))
    # D11: decomposer parse-failure E9 recovery row (root).
    pk_idx = int(sid.rsplit("-", 1)[1]) % 3
    p_kind, p_msg = PARSE_FAILURES[pk_idx]
    C("E9", State(**root, fail_reason=p_msg), r_spawn(root_children), variant=f"decomposer_{p_kind}")

    # Roll-up states for every decomposer level (root and nested).
    levels = [(m.parts, 0, m.request)] + [(d.pieces, g, d.text) for d, g in m.decomposers()]
    for parts, gen, task in levels:
        rows_done = [child_row(p.text, "completed", p.label,
                               p.final_report or rollup(p.pieces)) for p in parts]
        base = dict(role="decomposer", generation=gen, request=m.request, task=task,
                    requirements=list(m.requirements), has_spawned=True,
                    earlier_choices=[r_spawn(_part_children(parts, gen))])
        last = parts[-1]
        C("U1", State(**base, children=rows_done,
                      child_results=[(f"task_{last.label}", last.final_report or rollup(last.pieces))]),
          r_report(rollup(parts)))
        # U2: one subtask without dependencies failed; redo only that part (SPAWN), or report missing (REPORT).
        redo = [p for p in parts if not p.deps and not any(p.label in q.deps for q in parts)]
        if len(parts) > 1 and redo:
            bad = rng.choice(redo)
            rows = [child_row(p.text, "abandoned" if p is bad else "completed", p.label,
                              None if p is bad else (p.final_report or rollup(p.pieces))) for p in parts]
            C("U2", State(**base, children=rows),
              r_spawn([(bad.label + "-redo", *(_part_children([bad], gen)[0][1:3]), [])]))
            # D11: U2 REPORT variant when SPAWN is closed for lack of energy.
            if gen == 0 and int(sid.rsplit("-", 1)[1]) % 3 == 0:
                done_parts = [p for p in parts if p is not bad]
                miss_txt = f"The {bad.label} part ({bad.text.rstrip('.')}) did not complete."
                C("U2", State(**base, children=rows, spawn_closed=True),
                  r_report(rollup(done_parts) + " " + miss_txt), variant="report")
        # U3: nothing completed — D1 sets final_only via spawn_closed or non_terminal_cycles=3.
        rows_none = [child_row(p.text, rng.choice(["abandoned", "failed"]), p.label) for p in parts]
        u3_gate = {"spawn_closed": True} if rng.random() < 0.5 else {"non_terminal_cycles": 3}
        C("U3", State(**base, children=rows_none, **u3_gate),
          r_die(rng.choice(NONE_DONE).format(subj=subj, n=len(parts), parts=", ".join(p.label for p in parts))))

    # Nested decomposers: N2 (may nest) / N1 (executors only), and conversions.
    for d, gen in m.decomposers():
        children = _part_children(d.pieces, gen)
        n_cls = "N2" if any(r == "decomposer" for _, r, _, _ in children) else "N1"
        st = dict(role="decomposer", generation=gen, request=m.request, task=d.text,
                  requirements=list(m.requirements))
        C(n_cls, State(**st, thought=dec_thought(rng, [p.label for p in d.pieces])), r_spawn(children))
        if may_convert_to_decomposer(gen):
            C(n_cls, State(**st, respawn_failures=[
                "Previous attempt DIED with reason: TASK TOO LARGE: "
                + rng.choice(TOO_LARGE_REASONS).format(n=len(d.pieces),
                                                       parts=", ".join(p.label for p in d.pieces))]),
              r_spawn(children), variant="conversion")

    # Executor leaves.
    def walk(parts, gen):
        for p in parts:
            if p.role == "decomposer":
                walk(p.pieces, gen + 1)
                continue
            reqs = _reqs_for(p, m.requirements)
            st = dict(role="executor", generation=gen, request=m.request, task=p.text,
                      requirements=reqs, goal_referent=None if reqs else m.request,
                      dependencies=_deps_for(p, parts))
            th = exec_thought(rng, p.text, _figs(p.text) or _figs(m.request))
            if p.code:
                # An estimate part is worked the same way (program, then the
                # report of its printed value), but both steps are E4 rows.
                first, after = ("E4", "E4") if p.estimate else ("E2", "E3")
                C(first, State(**st, thought=th), r_tool(p.code), printed=p.printed, tool_domain=m.domain)
                C(after, State(**st, tool_calls=[ToolCall("run_code", {"status": "success",
                                                                       "data": p.printed + "\n"})],
                              earlier_choices=[r_tool(p.code)]), r_report(p.after_tool), printed=p.printed)
                continue
            C("E4" if p.estimate else "E1", State(**st, thought=th), r_report(p.report))
            if p.wrong:
                wrong_text, critique = p.wrong
                C("E6", State(**st, earlier_choices=[r_report(wrong_text)],
                              fail_reason=review_warn(critique)), r_report(p.report), variant="warn")
                C("E6", State(**st, respawn_failures=[review_reject(critique)]), r_report(p.report),
                  variant="respawn")
            if rng.random() < 0.3:
                kind, msg = PARSE_FAILURES[rng.randrange(len(PARSE_FAILURES))]
                C("E9", State(**st, fail_reason=msg), r_report(p.report), variant=kind)
    walk(m.parts, 1)
    return out
