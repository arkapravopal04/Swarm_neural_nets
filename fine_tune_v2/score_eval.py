"""
fine_tune_v2/score_eval.py -- score generated decide() outputs the way the
runtime would read them (TRAINING_SPEC.md §9), and test the §10 gates G1-G3.

Generation runs on a GPU (generate_eval.py); scoring runs here on a CPU, so
the scorer can be tested and fixed without spending GPU time.

    # score one generation file against its rows
    python fine_tune_v2/score_eval.py score --rows fine_tune_v2/data/dev.jsonl --gens gens.jsonl --out scored.jsonl
    # gates: arm files (one per seed) against base files
    python fine_tune_v2/score_eval.py gates --base base_s0.jsonl base_s1.jsonl --arm lora_s0.jsonl lora_s1.jsonl
    # self-test: the gold responses scored as if a model had written them
    python fine_tune_v2/score_eval.py selftest --rows fine_tune_v2/data/dev.jsonl

How a row is read (every check uses the runtime's own code where one exists):
- The generated text is streamed token by token through the real
  Agent.decide() (its _ActionPayloadStop cut, its parser, its degenerate
  re-sample check) -- what the colony would have acted on.
- valid: decide() returned SPAWN / TOOL / REPORT / DIE on the first draw
  (THINK is its parse-failure fallback), and a TOOL / SPAWN payload is
  well-formed (exact tool-argument keys; SPAWN graph below).
- action_ok: the action is in the class's acceptable set. E1/E2 and the
  rows built from them (E6, E7, E9) accept REPORT or TOOL when the value is
  right (spec §9); U2 accepts SPAWN or REPORT (spec §7.1).
- answer_correct (E-class answer rows): the key is the solver's answer,
  regenerated from the row's scenario id (build.py seeds every scenario by
  id): a single question's printed value or option letter, a multi-part
  leaf's printed value (else the first figure of its gold REPORT the prompt
  does not give; prose-only parts have no key). A REPORT is right when the key
  is one of its answer figures (first or last of its first sentence, or its
  last) or, for a choice, the letter it picks; a TOOL program, run in the
  runtime's sandbox, must print it last. E4 rests on an estimate: it needs a
  labelled estimate and arithmetic that holds.
- U1 roll-ups carry each child's result; a U2 REPORT names the missing part.
- stopped: <|im_end|> / <|endoftext|>, or decide()'s structural stop -- not
  its 200-token REPORT cap.
- invented: V2 (the runtime's figure classification and chain passes) on a
  REPORT against the prompt's content; E4 allows labelled estimates.
- SPAWN: labels unique, dependencies resolve and are acyclic, roles allowed at
  this depth, every gold part matched by its own child (task wording),
  decomposer children where the gold has them (nesting_correct).
- row_correct = valid and action_ok and not invented and (answer_correct for
  answer rows) and the SPAWN checks for SPAWN rows.
"""
import argparse
import ast
import collections
import contextlib
from fractions import Fraction
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import families_multi as FM  # noqa: E402
import families_single as FS  # noqa: E402
import text_utils as tu  # noqa: E402
from agent_node import (EMPTY_DECISION_PLACEHOLDER, Agent, _ActionPayloadStop,  # noqa: E402
                        may_spawn_decomposers)
from build import load_tokenizer as load_tok  # noqa: E402
from colony_state import AgentNode  # noqa: E402
from event_queue import Messenger  # noqa: E402
from render import PRODUCTION_ROLES, PRODUCTION_TOOLS  # noqa: E402
from validate import _GoldModel, _eval_arith_ast, v2_figures_text, v3_arithmetic  # noqa: E402

ACTIONS = {"SPAWN", "TOOL", "REPORT", "DIE"}
TOOL_KEYS = {"run_code": {"code_string"}, "verify_math": {"expression", "mode"}}
# Classes whose gold is the executor's answer (REPORT) or its program (TOOL).
ANSWER_CLASSES = {"E1", "E2", "E3", "E4", "E6", "E7", "E8", "E9"}
# Either form is acceptable when the value is right (spec §9).
REPORT_OR_TOOL = {"E1", "E2", "E6", "E7", "E9"}
TOL = 1e-6


def _payload(text):
    return text.split("PAYLOAD:", 1)[1].strip() if "PAYLOAD:" in text else ""


def _gold_action(text):
    return text.split("\n", 1)[0].split(":", 1)[1].strip()


def _same(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(b))


# ------------------------------------------------------------------ runtime read

def runtime_read(row, text, tok):
    """(action, payload, calls, cut) as Agent.decide() reads `text`."""
    node = AgentNode(agent_id="agent_eval", role=row["role"], status="running",
                     parent_id=None if row["generation"] == 0 else "agent_parent",
                     task="", task_id="task_eval", generation=row["generation"], request_text="")
    agent = Agent(tokeniser=tok, model=None, message=Messenger(), node=node)
    gm = _GoldModel(tok, text)
    agent.model = gm
    agent._build_prompt = lambda *a, **k: row["prompt"]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            action, payload = agent.decide(PRODUCTION_ROLES, list(PRODUCTION_TOOLS), [])
        except Exception as e:  # a crash in the runtime's reader is an invalid output
            return "CRASH", f"{type(e).__name__}: {e}", gm.calls, False
    n_text = len(tok(text, add_special_tokens=False)["input_ids"])
    consumed = getattr(gm, "consumed", n_text)
    # decide()'s structural stop (balanced payload, blank line) counts as
    # stopping; its 200-token REPORT cap does not.
    cut = consumed < n_text and (action != "REPORT" or consumed < _ActionPayloadStop.REPORT_MAX_NEW_TOKENS)
    return action, payload, gm.calls, cut


# ------------------------------------------------------------------ checks

_SANDBOX_CACHE = {}


def run_program(code, domain):
    key = ("run_code", code, domain)
    if key not in _SANDBOX_CACHE:
        from tools import ToolRegistry
        with contextlib.redirect_stdout(io.StringIO()):
            r = ToolRegistry.execute("run_code", {"code_string": code}, domain=domain)
        out = str(r.get("data") or "").replace("\r\n", "\n").strip()
        _SANDBOX_CACHE[key] = (r.get("status") == "success", out)
    return _SANDBOX_CACHE[key]


def run_tool(payload, domain):
    """D6: execute run_code or verify_math in the runtime sandbox."""
    if not isinstance(payload, dict):
        return False, ""
    tname = payload.get("tool_name")
    args = payload.get("args") or {}
    if tname == "run_code":
        return run_program(args.get("code_string", ""), domain)
    if tname == "verify_math":
        expr = args.get("expression", "")
        mode = args.get("mode", "")
        key = ("verify_math", expr, mode, domain)
        if key not in _SANDBOX_CACHE:
            from tools import ToolRegistry
            with contextlib.redirect_stdout(io.StringIO()):
                r = ToolRegistry.execute("verify_math", {"expression": expr, "mode": mode}, domain=domain)
            out = str(r.get("data") or "").replace("\r\n", "\n").strip()
            _SANDBOX_CACHE[key] = (r.get("status") == "success", out)
        return _SANDBOX_CACHE[key]
    return False, ""


def tool_ok(payload):
    if not isinstance(payload, dict):
        return False
    name, args = payload.get("tool_name"), payload.get("args")
    if not (name in TOOL_KEYS and isinstance(args, dict) and set(args) == TOOL_KEYS[name]):
        return False
    return name != "verify_math" or args.get("mode") == "computational"


def _match_parts(gold, subs):
    """D3: optimal 1-to-1 matching maximizing asymmetric gold-word recall
    (keeping 1-2 digit numbers) and requiring recall >= 0.4 on every pair.
    Returns {gold_idx: sub_idx} or None if no valid bijection exists."""
    n = len(gold)
    if not n or n != len(subs):
        return None
    g_words = [_words(g["task"], keep_digits=True) for g in gold]
    s_words = [_words(s["task"], keep_digits=True) for s in subs]
    weights = [[None] * n for _ in range(n)]
    for i in range(n):
        gw = g_words[i]
        for j in range(n):
            sw = s_words[j]
            inter = len(gw & sw)
            recall = inter / max(1, len(gw))
            if recall >= 0.4:
                jaccard = inter / max(1, len(gw | sw))
                weights[i][j] = (round(recall, 9), round(jaccard, 9))
    if n <= 10:
        # Exact max-weight bipartite matching over bitmasks of used sub indices.
        dp = {0: ((0.0, 0.0), ())}
        for i in range(n):
            ndp = {}
            for mask, ((r_sum, j_sum), assign) in dp.items():
                for j in range(n):
                    if (mask >> j) & 1 or weights[i][j] is None:
                        continue
                    nmask = mask | (1 << j)
                    score = (r_sum + weights[i][j][0], j_sum + weights[i][j][1])
                    prev = ndp.get(nmask)
                    if prev is None or score > prev[0]:
                        ndp[nmask] = (score, assign + (j,))
            dp = ndp
            if not dp:
                return None
        full = (1 << n) - 1
        if full not in dp:
            return None
        return {i: j for i, j in enumerate(dp[full][1])}
    # Fallback greedy for unusually large n > 10.
    pairs = sorted((weights[i][j], i, j) for i in range(n) for j in range(n) if weights[i][j] is not None)
    pairs.reverse()
    matches, used_s = {}, set()
    for _, i, j in pairs:
        if i not in matches and j not in used_s:
            matches[i] = j
            used_s.add(j)
    return matches if len(matches) == n else None


def spawn_check(payload, gold_payload, generation):
    """(graph_valid, coverage_ok, nesting_ok, deps_ok, reason)."""
    subs = payload.get("subtasks") if isinstance(payload, dict) else None
    if not isinstance(subs, list) or not subs:
        return False, False, False, False, "no subtasks list"
    labels = []
    for s in subs:
        if not isinstance(s, dict) or not {"label", "role", "task", "dependencies"} <= set(s):
            return False, False, False, False, "subtask missing a field"
        if (not isinstance(s["label"], str) or not isinstance(s["dependencies"], list)
                or not all(isinstance(d, str) for d in s["dependencies"]) or not str(s["task"]).strip()):
            return False, False, False, False, "bad label, task or dependencies"
        labels.append(s["label"])
    if len(set(labels)) != len(labels):
        return False, False, False, False, "duplicate labels"
    allowed = {"executor", "decomposer"} if may_spawn_decomposers(generation) else {"executor"}
    if any(s["role"] not in allowed for s in subs):
        return False, False, False, False, "role not allowed at this depth"
    deps = {s["label"]: list(s["dependencies"]) for s in subs}
    if any(d not in deps for ds in deps.values() for d in ds):
        return False, False, False, False, "dependency names no label in the batch"
    state = {}

    def cyclic(n):
        if state.get(n) == 1:
            return True
        if state.get(n) == 2:
            return False
        state[n] = 1
        bad = any(cyclic(d) for d in deps[n])
        state[n] = 2
        return bad
    if any(cyclic(n) for n in deps):
        return False, False, False, False, "dependency cycle"
    gold = gold_payload.get("subtasks", [])
    if not gold:
        return True, False, False, False, None
    matches = _match_parts(gold, subs)
    coverage = matches is not None
    nesting = bool(coverage and all(subs[matches[i]]["role"] == gold[i]["role"] for i in range(len(gold))))
    deps_ok = False
    if matches is not None:
        gold_to_pred = {gold[i]["label"]: subs[matches[i]]["label"] for i in range(len(gold))}
        edges_ok = all(
            set(subs[matches[i]]["dependencies"]) == {gold_to_pred[d] for d in gold[i].get("dependencies", [])}
            for i in range(len(gold))
        )
        fifo_ok = True
        if len(subs) > 3:
            pos = {s["label"]: idx for idx, s in enumerate(subs)}
            fifo_ok = all(pos[d] < idx for idx, s in enumerate(subs) for d in s["dependencies"])
        deps_ok = edges_ok and fifo_ok
    return True, coverage, nesting, deps_ok, None


_SCENARIOS = {}


def scenario(row):
    """The row's scenario, regenerated from its id exactly as build.py made it
    (build.scenarios seeds each with "<seed>-<family>-<index>")."""
    sid = row["scenario_id"]
    if sid not in _SCENARIOS:
        name, idx = sid.rsplit("-", 1)
        fn = FS.FAMILIES.get(name) or FM.FAMILIES[name]
        sc = fn(random.Random(f"v2-{name}-{int(idx)}"), int(idx))
        if sc.request not in row["prompt"]:
            raise SystemExit(f"scenario {sid} does not regenerate the row's request")
        _SCENARIOS[sid] = sc
    return _SCENARIOS[sid]


def answer_key(row):
    """("value", x) | ("values", [x, ...]) | ("label", "B") | (None, None).
    Uses explicit solver keys on Single and Multi.Part (D7); prose-only parts have no key."""
    sc = scenario(row)
    if isinstance(sc, FS.Single):
        vals = _ordered_figure_values(sc.printed)
        if isinstance(sc.answer, str) and not vals:
            return "label", sc.answer.strip()
        return ("value", vals[-1]) if vals else (None, None)
    m = re.search(r"Your Task: (.*)", row["prompt"])
    task = (m.group(1) if m else "").strip().rstrip(".")
    found = []

    def walk(ps):
        for p in ps:
            if p.text.strip().rstrip(".") == task:
                found.append(p)
            walk(p.pieces)
    walk(sc.parts)
    if not found:
        return None, None
    part = found[0]
    if part.printed:
        vals = _ordered_figure_values(part.printed)
        return ("value", vals[-1]) if vals else (None, None)
    if part.answer_value is not None:
        if part.answer_kind == "label":
            return "label", str(part.answer_value)
        if isinstance(part.answer_value, (list, tuple)):
            return "values", [float(v) for v in part.answer_value]
        if part.answer_kind == "values":
            return "values", [float(part.answer_value)]
        return "value", float(part.answer_value)
    return None, None


def _ordered_figure_values(text):
    """D2: all numeric values in `text` in textual order without first-seen
    deduplication, so a repeated final value stays at the end."""
    if not text:
        return []
    unglued = tu.unglue_currency(str(text))
    skip = set(tu._enumerator_spans(unglued))
    hits = []
    for rx, use_skip in ((tu._FIGURE_RE, True), (tu._UNIT_FIGURE_RE, False)):
        for m in rx.finditer(unglued):
            if use_skip and m.span() in skip:
                continue
            val = tu._figure_value(m.group(0))
            if val is not None:
                hits.append((m.start(), val))
    for m in tu._NUMBER_WORD_RE.finditer(str(text)):
        if m.group(1):
            val = float(tu._NUMBER_WORDS[m.group(1).lower()] + tu._UNITS_1_9[m.group(2).lower()])
        else:
            val = float(tu._NUMBER_WORDS[m.group(3).lower()])
        hits.append((m.start(), val))
    hits.sort(key=lambda item: item[0])
    return [v for _, v in hits]


_STOP = {"the", "a", "an", "is", "are", "to", "of", "and", "so", "it", "this", "that", "for", "with", "be",
         "choose", "pick", "select", "use", "go", "answer", "option", "because", "since", "as", "in", "on"}
_CHOICE_PHRASE_RE = re.compile(r"\b(?:answer|option|choice|choose|pick|select)\w*\s*(?:is\s*|:\s*)?\(?([A-E])\b")
_CHOICE_OPEN_RE = re.compile(r"(?:^|[.!?]\s+)\(?([A-E])\)?(?=[.:,)]|\s+(?:is|-)\b|\s*$)")
_NEG_PREFIX_RE = re.compile(r"(?:\bnot|\bneither|\bnor|\bexclude|\beliminate|\breject|\brule out|\bdiscard)\s+(?:option\s+|choice\s+)?$", re.I)
_NEG_SUFFIX_RE = re.compile(r"^\s*(?:\)?\s*(?:is\s+(?:wrong|incorrect|invalid|ruled out)|fails|exceeds|over|leaves out|never))", re.I)


def chosen_label(text):
    """D8: the last non-negated option letter a REPORT explicitly chooses."""
    clean = re.sub(r"[*_`]", "", str(text or "")).strip()
    phrases = []
    for m in _CHOICE_PHRASE_RE.finditer(clean):
        before = clean[max(0, m.start(1) - 30):m.start(1)]
        after = clean[m.end(1):m.end(1) + 40]
        if _NEG_PREFIX_RE.search(before) or _NEG_SUFFIX_RE.search(after):
            continue
        phrases.append(m.group(1))
    if phrases:
        return phrases[-1]
    opens = []
    for m in _CHOICE_OPEN_RE.finditer(clean):
        after = clean[m.end(1):m.end(1) + 40]
        if _NEG_SUFFIX_RE.search(after):
            continue
        opens.append(m.group(1))
    return opens[-1] if opens else None


def answer_figures(text):
    """D2: the first and last figure of the first sentence, plus the text's
    last figure in true textual order (preserving repeated final values)."""
    sents = tu.split_sentences(text) or [text]
    first = _ordered_figure_values(sents[0])
    every = _ordered_figure_values(text)
    return first[:1] + first[-1:] + every[-1:]


def answer_ok(text, kind, key):
    if kind == "label":
        return chosen_label(text) == key
    keys = key if kind == "values" else [key]
    return any(_same(v, k) for v in answer_figures(text) for k in keys)


def printed_ok(out, kind, key):
    """A program's or verify_math's answer is the last value it prints."""
    if not out.strip():
        return False
    last_line = out.strip().splitlines()[-1].strip()
    if kind == "label":
        return last_line == key
    keys = key if kind == "values" else [key]
    try:
        val = float(Fraction(last_line))
        if any(_same(val, k) for k in keys):
            return True
    except Exception:
        pass
    vals = _ordered_figure_values(out)
    return bool(vals) and any(_same(vals[-1], k) for k in keys)


def _ast_numbers(code):
    """Extract numeric literals from parsed Python code (ignoring comments/strings)."""
    nums = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return nums

    def walk(node):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
                nums.append(-float(node.operand.value))
                return
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            nums.append(float(node.value))
            return
        for child in ast.iter_child_nodes(node):
            walk(child)
    walk(tree)
    return nums


def estimate_first_step_ok(row, action, payload, arith_error):
    """An E4 row before any tool: uses AST parsing (no eval/regex comment bugs)
    and supports both run_code and verify_math."""
    gold_code = json.loads(_payload(row["response"]))["args"].get("code_string", "")
    gold_lines = gold_code.splitlines()
    given = {}
    show_args = []
    try:
        gold_tree = ast.parse(gold_code)
        for stmt in gold_tree.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, (int, float))):
                if "# estimated" in gold_lines[stmt.lineno - 1]:
                    continue
                given[stmt.targets[0].id] = float(stmt.value.value)
            elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                  and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "show"):
                show_args = stmt.value.args
    except SyntaxError:
        pass
    options = [list(given.values())]
    for arg in show_args:
        for node in ast.walk(arg):
            if isinstance(node, ast.BinOp):
                names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
                if names and all(n in given for n in names):
                    try:
                        combined = _eval_arith_ast(node, given)
                        options.append([combined] + [v for k, v in given.items() if k not in names])
                    except Exception:
                        pass

    def has_inputs(found):
        return any(all(any(_same(u, v) for u in found) for v in opt) for opt in options)

    if action == "TOOL":
        tname = payload.get("tool_name") if isinstance(payload, dict) else None
        args = payload.get("args", {}) if isinstance(payload, dict) else {}
        ok, out = run_tool(payload, row["domain"])
        if tname == "run_code":
            used = _ast_numbers(args.get("code_string", ""))
        elif tname == "verify_math":
            used = _ast_numbers(args.get("expression", ""))
        else:
            return False
        printed = _ordered_figure_values(out)
        if not printed and ok and out.strip():
            try:
                printed = [float(Fraction(out.strip().splitlines()[-1].strip()))]
            except Exception:
                pass
        inputs = {v for opt in options for v in opt}
        return (ok and bool(printed) and not any(_same(printed[-1], v) for v in inputs)
                and has_inputs(used))
    text = str(payload)
    return bool(tu.hedged_figure_values(text)) and not arith_error and has_inputs(_ordered_figure_values(text))


def _words(text, keep_digits=False):
    out = set()
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if w in _STOP:
            continue
        if keep_digits and w.isdigit():
            out.add(w)
        elif len(w) > 2:
            out.add(w)
    return out


def rollup_ok(text, gold_text, request_text=None):
    """U1: the roll-up carries each child's derived result -- every gold
    sentence with figures has at least one non-echoed child figure present."""
    have = _ordered_figure_values(text)
    req_vals = _ordered_figure_values(request_text) if request_text else []
    for sent in tu.split_sentences(gold_text):
        vals = _ordered_figure_values(sent)
        if not vals:
            continue
        derived = [v for v in vals if not any(_same(v, rv) for rv in req_vals)]
        target = derived if derived else vals
        if not any(_same(h, v) for h in have for v in target):
            return False
    return True


def names_missing(text, gold_payload, missing_tasks=()):
    """U2 REPORT: it names the part still missing."""
    want = set()
    for sub in gold_payload.get("subtasks", []):
        want |= _words(sub["task"])
    for t in missing_tasks:
        want |= _words(t)
    return bool(want & _words(text))


def prompt_sources(prompt):
    """D8: extract only valid V2 sources from the rendered prompt, excluding
    [VERDICT FROM REVIEWER], [EARLIER ATTEMPTS ... FAILED], failed tool
    errors, and non-result lines in [YOUR PREVIOUS THOUGHTS]."""
    head = prompt.split("\nAvailable actions:")[0]
    head = re.sub(r"\[VERDICT FROM REVIEWER.*?\[END VERDICT\]\n?", "", head, flags=re.S)
    head = re.sub(r"\[EARLIER ATTEMPTS AT THIS TASK FAILED.*?(?=\n(?:\[VERDICT|Result of your most recent TOOL|\[YOUR PREVIOUS THOUGHTS|YOUR SUBTASKS|\[THINKING|\[NOTHING|\[YOUR SUBTASKS ARE DONE|\[NO ENERGY|$))",
                  "", head, flags=re.S)
    m_thoughts = re.search(r"\[YOUR PREVIOUS THOUGHTS[^\n]*\n(.*?)\[END OF PREVIOUS THOUGHTS\]", head, flags=re.S)
    kept_results = []
    if m_thoughts:
        for line in m_thoughts.group(1).splitlines():
            if line.startswith("[CHILD RESULT - "):
                kept_results.append(line)
            elif line.startswith("[TOOL RESULT - ") and ": SUCCESS:" in line:
                kept_results.append(line)
        head = head[:m_thoughts.start()] + head[m_thoughts.end():]
    m_last = re.search(r"Result of your most recent TOOL call:\n([^\n]*(?:\n(?!(?:\[|Available|YOUR )).*)*)", head)
    if m_last and ": SUCCESS:" not in m_last.group(1):
        head = head[:m_last.start()] + head[m_last.end():]
    if kept_results:
        head = head.rstrip() + "\n" + "\n".join(kept_results)
    return head


# ------------------------------------------------------------------ one row

def score_row(row, gen, tok):
    text = gen["text"].strip()
    cls, gold = row["class"], row["response"]
    g_action = _gold_action(gold)
    action, payload, calls, cut = runtime_read(row, text, tok)
    rec = {"id": row["id"], "class": cls, "family": row["family"], "role": row["role"],
           "generation": row["generation"], "action": action, "gold_action": g_action,
           "calls": calls, "stopped_eos": bool(gen.get("eos")), "cut": cut,
           "stopped": bool(gen.get("eos")) or cut, "n_new": gen.get("n_new"),
           "answer_correct": None, "invented": False, "arith_error": False,
           "graph_valid": None, "coverage_ok": None, "nesting_ok": None, "deps_ok": None,
           "content_ok": None, "why": None}

    valid = action in ACTIONS and calls == 1
    if action == "TOOL":
        valid = valid and tool_ok(payload)
    if action == "SPAWN":
        gold_subs = json.loads(_payload(gold)) if g_action == "SPAWN" else {"subtasks": []}
        gv, cov, nest, deps_ok, why = spawn_check(payload, gold_subs, row["generation"])
        if g_action != "SPAWN":
            cov = nest = deps_ok = None
        rec.update(graph_valid=gv, coverage_ok=cov, nesting_ok=nest, deps_ok=deps_ok)
        valid = valid and gv
        if why:
            rec["why"] = why
    if action == "REPORT" and str(payload).strip() in ("", EMPTY_DECISION_PLACEHOLDER):
        valid = False
    rec["valid"] = valid

    acceptable = {g_action}
    sc_obj = None
    if cls in REPORT_OR_TOOL or cls in ("E4", "U2") or row.get("domain") == "Legal & Compliance Analysis":
        sc_obj = scenario(row)
    tool_blocked_domain = (
        row.get("domain") == "Legal & Compliance Analysis"
        or (isinstance(sc_obj, FS.Single) and not sc_obj.tool_ok)
        or "- TOOL" not in row["prompt"]
    )
    if ((cls in REPORT_OR_TOOL and g_action in ("REPORT", "TOOL")) or (cls == "E4" and g_action == "TOOL")):
        acceptable = {"REPORT"} if tool_blocked_domain and g_action == "REPORT" else {"REPORT", "TOOL"}
    if cls == "U2":
        acceptable = {"SPAWN", "REPORT"} if g_action == "SPAWN" else {"REPORT"}
    rec["action_ok"] = action in acceptable

    if action == "REPORT" and valid:
        why = v2_figures_text(prompt_sources(row["prompt"]), str(payload), estimate_ok=(cls == "E4"))
        rec["invented"] = why is not None
        rec["arith_error"] = v3_arithmetic(str(payload)) is not None
        if why and not rec["why"]:
            rec["why"] = why

    is_answer_row = cls in ANSWER_CLASSES and g_action in ("REPORT", "TOOL")
    if is_answer_row:
        kind, key = answer_key(row)
        if not (rec["action_ok"] and valid):
            rec["answer_correct"] = False
        elif cls == "E4" and g_action == "TOOL":
            rec["answer_correct"] = estimate_first_step_ok(row, action, payload, rec["arith_error"])
        elif cls == "E4":
            # After the program ran: report its printed total, as an estimate.
            rec["answer_correct"] = (kind is not None and answer_ok(str(payload), kind, key)
                                     and bool(tu.hedged_figure_values(str(payload))))
        elif kind is not None or action == "TOOL":
            if action == "REPORT":
                rec["answer_correct"] = answer_ok(str(payload), kind, key)
            else:
                ok, out = run_tool(payload, row["domain"])
                rec["answer_correct"] = ok and (kind is None or printed_ok(out, kind, key))
    if cls == "U1" and action == "REPORT" and valid:
        req_text = getattr(scenario(row), "request", None)
        rec["content_ok"] = rollup_ok(str(payload), _payload(gold), request_text=req_text)
    if cls == "U2" and action == "REPORT" and valid:
        if g_action == "SPAWN":
            rec["content_ok"] = names_missing(str(payload), json.loads(_payload(gold)))
        else:
            missing_lines = re.findall(
                r'^-\s*(?:[^"\n]+\s+)?"([^"\n]+)"[^\n]*:\s*(?:abandoned|failed)\b',
                row["prompt"], re.M,
            )
            rec["content_ok"] = names_missing(str(payload), {}, missing_tasks=missing_lines)

    ok = valid and rec["action_ok"] and not rec["invented"] and not rec["arith_error"] and rec["content_ok"] is not False
    if is_answer_row and rec["answer_correct"] is not None:
        ok = ok and rec["answer_correct"]
    if cls == "E5" and action == "DIE":
        ok = ok and str(payload).strip().upper().startswith("TASK TOO LARGE")
    if action == "SPAWN" and g_action == "SPAWN":
        ok = ok and bool(rec["coverage_ok"]) and bool(rec["nesting_ok"]) and bool(rec["deps_ok"])
    rec["row_correct"] = bool(ok)
    return rec


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_file(rows_path, gens_path, out_path, tok=None):
    tok = tok or load_tok()
    rows = {r["id"]: r for r in read_jsonl(rows_path)}
    gens = read_jsonl(gens_path)
    missing = [g["id"] for g in gens if g["id"] not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} generations have no row (first: {missing[0]})")
    if len(gens) != len(rows):
        print(f"warning: {len(gens)} generations for {len(rows)} rows", file=sys.stderr)
    recs = [score_row(rows[g["id"]], g, tok) for g in gens]
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs


# ------------------------------------------------------------------ summaries

METRICS = ("row_correct", "valid", "action_ok", "answer_correct", "invented", "arith_error",
           "stopped", "stopped_eos", "coverage_ok", "nesting_ok", "deps_ok")


def summarise(recs):
    def rate(rs, k):
        vals = [r[k] for r in rs if r.get(k) is not None]
        return (sum(bool(v) for v in vals) / len(vals), len(vals)) if vals else (None, 0)
    out = {"pooled": {k: rate(recs, k) for k in METRICS}, "n": len(recs)}
    by = collections.defaultdict(list)
    for r in recs:
        by[r["class"]].append(r)
    out["by_class"] = {c: {k: rate(rs, k) for k in ("row_correct", "valid", "action_ok",
                                                     "answer_correct", "invented")}
                       for c, rs in sorted(by.items())}
    ex = [r for r in recs if r["role"] == "executor"]
    out["executor_stopped"] = rate(ex, "stopped")
    # G2's rate: among the valid REPORTs, so an arm that reports more often is
    # not charged for it.
    out["invented_report"] = rate([r for r in recs if r["action"] == "REPORT" and r["valid"]], "invented")
    return out


def _fmt_rate(val):
    return "n/a" if val is None else f"{val:.3f}"


def print_summary(name, s):
    p = s["pooled"]
    print(f"== {name}  ({s['n']} rows)")
    print("   " + "  ".join(f"{k} {v[0]:.3f}" for k, v in p.items() if v[0] is not None))
    es_rate, es_n = s["executor_stopped"]
    print(f"   executor stopped {_fmt_rate(es_rate)} (n={es_n})")
    for c, m in s["by_class"].items():
        print(f"   {c:3s} " + "  ".join(f"{k} {v[0]:.2f}" for k, v in m.items() if v[0] is not None)
              + f"  (n={m['row_correct'][1]})")


def _by_seed(files):
    """{row id: [row_correct per file]} and {row id: family}."""
    vals, fam = collections.defaultdict(dict), {}
    for k, path in enumerate(files):
        for r in read_jsonl(path):
            vals[r["id"]][k] = float(bool(r["row_correct"]))
            fam[r["id"]] = r["family"]
    return vals, fam


def cluster_bootstrap(base, arm, ids, fam, n_base, n_arm, reps=4000, seed=0):
    """(mean, lo, hi) of arm - base row_correct. Each replicate resamples
    families (a family's rows move together) and, independently, the seeds of
    each side -- families crossed with seeds (spec §9)."""
    by = collections.defaultdict(list)
    for i in ids:
        by[fam[i]].append(i)
    fams = sorted(by)
    rng = random.Random(seed)

    def mean_diff(rows, kb, ka):
        d = [sum(arm[i][k] for k in ka) / len(ka) - sum(base[i][k] for k in kb) / len(kb) for i in rows]
        return sum(d) / len(d)
    point = mean_diff(ids, range(n_base), range(n_arm))
    stats = []
    for _ in range(reps):
        rows = [i for f in (rng.choice(fams) for _ in fams) for i in by[f]]
        kb = [rng.randrange(n_base) for _ in range(n_base)]
        ka = [rng.randrange(n_arm) for _ in range(n_arm)]
        stats.append(mean_diff(rows, kb, ka))
    stats.sort()
    return point, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def gates(base_files, arm_files):
    base, fam = _by_seed(base_files)
    arm, fam2 = _by_seed(arm_files)
    fam.update(fam2)
    ids = sorted(i for i in set(base) & set(arm)
                 if len(base[i]) == len(base_files) and len(arm[i]) == len(arm_files))
    if not ids:
        raise ValueError(f"no overlapping row ids with complete seeds (base {len(base)}, arm {len(arm)})")
    if len(ids) != len(base) or len(ids) != len(arm):
        print(f"warning: paired on {len(ids)} rows (base {len(base)}, arm {len(arm)})")
    point, lo, hi = cluster_bootstrap(base, arm, ids, fam, len(base_files), len(arm_files))
    base_s = summarise([r for p in base_files for r in read_jsonl(p)])
    arm_s = summarise([r for p in arm_files for r in read_jsonl(p)])
    per_seed = [summarise(read_jsonl(p))["pooled"]["row_correct"][0] for p in arm_files]
    base_rc_pooled = base_s["pooled"]["row_correct"][0]
    g1 = (lo > 0 and base_rc_pooled is not None
          and all(s is not None and s >= base_rc_pooled for s in per_seed))
    arm_inv = arm_s["invented_report"][0]
    base_inv = base_s["invented_report"][0]
    g2 = arm_inv is not None and base_inv is not None and arm_inv <= base_inv
    arm_es = arm_s["executor_stopped"][0]
    g3 = arm_es is not None and arm_es >= 0.95
    print_summary("base", base_s)
    print_summary("arm", arm_s)
    n_fam = len(set(fam[i] for i in ids))
    print(f"\nrow_correct arm - base: {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}] "
          f"(bootstrap over {n_fam} families x seeds; with few families the interval is coarse)")
    print(f"per-seed arm row_correct: {', '.join(_fmt_rate(s) for s in per_seed)} vs base {_fmt_rate(base_rc_pooled)}")
    print(f"G1 beats base (lower bound > 0, no seed below base): {'PASS' if g1 else 'FAIL'}")
    print(f"G2 invented among valid REPORTs {_fmt_rate(arm_inv)} "
          f"<= base {_fmt_rate(base_inv)}: {'PASS' if g2 else 'FAIL'}")
    print(f"G3 executor stopped {_fmt_rate(arm_es)} >= 0.95: {'PASS' if g3 else 'FAIL'}")
    return {"G1": g1, "G2": g2, "G3": g3, "diff": (point, lo, hi)}


def selftest(rows_path, limit=None):
    """Gold responses as generations: every row must score row_correct."""
    tok = load_tok()
    rows = read_jsonl(rows_path)[:limit]
    bad = []
    recs = []
    for r in rows:
        rec = score_row(r, {"id": r["id"], "text": r["response"], "eos": True, "n_new": None}, tok)
        recs.append(rec)
        if not rec["row_correct"]:
            bad.append(rec)
    print_summary("gold", summarise(recs))
    for b in bad[:20]:
        print("FAIL", b["id"], {k: b[k] for k in ("action", "valid", "action_ok", "answer_correct",
                                                   "invented", "coverage_ok", "nesting_ok", "why")})
    return recs, bad


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--rows", required=True)
    s.add_argument("--gens", required=True)
    s.add_argument("--out", required=True)
    g = sub.add_parser("gates")
    g.add_argument("--base", nargs="+", required=True)
    g.add_argument("--arm", nargs="+", required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--rows", required=True)
    t.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "score":
        print_summary(os.path.basename(a.gens), summarise(score_file(a.rows, a.gens, a.out)))
    elif a.cmd == "gates":
        gates(a.base, a.arm)
    else:
        _, bad = selftest(a.rows, a.limit)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
