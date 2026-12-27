"""Typed check-slot test: the 4B fills a small JSON form per check type; our
fixed Python/SymPy code runs the maths.

Replaces raw model-written `def check(answer)` with 5 typed check slots:
    sanity_bound     range / sign / integer / allowed-set bound
    best_check       minimize/maximize check on a 1D objective + substitution
    plug_back        equations or parametric model + data points + query
    ledger           sequential state updates + optional accumulator & final-state check
    exhaustive_bool  small Boolean constraint enumeration + option map

    python cache_logger/typed_checks_test.py make            # builds Kaggle notebook
    python cache_logger/typed_checks_test.py make --think    # think-first arm
    python cache_logger/typed_checks_test.py score typed_checks_results.jsonl

The think-first arm gives the 4B its thinking budget before it fills the forms,
but tells it to think about the checks (units, limits, phases, what must add
up), not to solve. `score` flags any item whose thinking reached the answer
anyway: checks written after solving are not independent of the solver.

`score` runs every check form on the hive's wrong answer (should return False)
and on the right answer from the local key (should return True). Keys stay local.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
import queue
import re
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import bench_runner  # noqa: E402
import hive_grader  # noqa: E402
from cache_logger import fire_drill, underpaint_test  # noqa: E402

OUT_NB = HERE / "drill" / "typed_checks_kaggle.ipynb"
OUT_NB_THINK = HERE / "drill" / "typed_checks_think_kaggle.ipynb"
REPORT = HERE / "out" / "typed_checks_report.md"
REPORT_THINK = HERE / "out" / "typed_checks_think_report.md"

# The 11 items the earlier runs were tuned on.
TUNED_WRONG = underpaint_test.WRONG
TUNED_RIGHT_ONLY = underpaint_test.RIGHT_ONLY
# The other 9 g6 items, untouched by any tuning: the honest test. The hive's
# shipped wrong answers from gates_g6_p78_81 (g6 s0, 2026-12-17); T4-01 and
# T4-10 were abandoned with no answer, so only the false-alarm side applies.
FRESH_WRONG = {"T3-10": 0.761904, "T3-11": "B", "T4-02": 0.31622777, "T4-03": 8.0,
               "T4-04": 0.05, "T4-06": 28.57142857, "T4-09": 311.0}
FRESH_RIGHT_ONLY = ["T4-01", "T4-10"]
WRONG = {**TUNED_WRONG, **FRESH_WRONG}
FRESH = set(FRESH_WRONG) | set(FRESH_RIGHT_ONLY)


def items():
    return list(TUNED_WRONG) + TUNED_RIGHT_ONLY + list(FRESH_WRONG) + FRESH_RIGHT_ONLY


TEMPLATE = """You are writing cheap verification checks for a problem BEFORE anyone solves it.
Do NOT solve the problem and do NOT compute or hardcode the final answer.
Output ONLY a JSON array of 1 to 3 check objects (no prose, no comments).

PROBLEM:
{task}

Check types (pick only the 1-3 that genuinely fit; skip any that do not):
- sanity_bound: a range, sign, or type the answer must satisfy. op is ">", ">=", "<", "<=",
  "between" (value [lo, hi]), "is_int" (no value), or "in" (value: list of allowed answers).
  Its numbers must come from the problem text, or be 0 or 1. Never estimate a magnitude.
- best_check: for minimize / maximize problems with 1 free variable after substitution.
  "answer_is" is "value" (the optimal objective value) or "arg" (the variable's value).
- plug_back: equations, or a model fitted to data points, that the answer must satisfy.
  Every unknown in the model must be fitted from the data; the answer is "answer_var".
- ledger: step-by-step state (mass, money, stock) with a running total the answer must equal.
  Every "update" and "add" must be a formula with numbers, never a name for an unknown result.
- exhaustive_bool: small logic problems; every rule is a Boolean expression.

Below are four WORKED EXAMPLES on made-up problems. They show how to turn a problem into
checks. Your problem is different: use only its own expressions, numbers and reasons.

Example problem: "A rectangular pen is fenced on three sides with 40 m of fence; the fourth
side is a wall. What is the largest possible area in m^2?"
[{{"type": "sanity_bound", "op": ">", "value": 0, "why": "an area is positive"}},
 {{"type": "best_check", "sense": "max", "objective": "x*(40 - 2*x)", "var": "x", "range": [0, 20], "answer_is": "value"}}]

Example problem: "A cart holding 80 kg drops 10 kg at stop 1 and 15 kg at stop 2, paying
2 coins per kg dropped, and ends with 55 kg. How many coins are paid in total?"
[{{"type": "ledger", "state": {{"mass": 80}}, "steps": [{{"update": {{"mass": "mass - 10"}}, "add": "2*10"}}, {{"update": {{"mass": "mass - 15"}}, "add": "2*15"}}], "expect_state": {{"mass": 55}}}}]

Example problem: "A spring follows x = F/k. It stretches 2 cm under 4 N and 5 cm under 10 N.
What force (N) stretches it 7 cm?"
[{{"type": "plug_back", "model": "x = F/k", "vars": ["F", "x"], "data": [[4, 2], [10, 5]], "unknowns": ["k"], "query": {{"x": 7}}, "answer_var": "F"}},
 {{"type": "sanity_bound", "op": ">", "value": 10, "why": "7 cm is more than the 5 cm stretch that needed 10 N"}}]

Example problem: "Exactly one of P and Q is true. If P then R. R is false. Which is always
true? A) P  B) Q  C) R"
[{{"type": "exhaustive_bool", "vars": ["P", "Q", "R"], "constraints": ["P + Q == 1", "P implies R", "not R"], "options": {{"A": "P", "B": "Q", "C": "R"}}}}]

Rules:
- Use standard Python math syntax (`*` for every multiplication, `**` for powers, `log` for natural log, `sqrt`, `exp`).
- Never do arithmetic in your head; put the raw problem expressions in the JSON.
- Output ONLY valid JSON (a list `[...]`)."""

# Think-first arm: same forms, examples and rules; only the opening changes.
# The thinking is aimed at the checks, never at the answer.
THINK_GUIDE = """You are writing cheap verification checks for a problem BEFORE anyone solves it.
First think it through, but think about the CHECKS, not the answer. In your thinking:
1. List every given quantity with its unit; note any units the problem mixes.
2. List the limits and constraints the answer must respect.
3. Describe the shape of the solution: its steps, phases or cases, and which limit applies where.
4. Say what must add up, balance or stay consistent, and which check types below fit.
Do NOT work out the final answer, not even roughly, and do not guess its size.
After thinking, output ONLY a JSON array of 1 to 3 check objects (no prose, no comments)."""
_TEMPLATE_HEAD = """You are writing cheap verification checks for a problem BEFORE anyone solves it.
Do NOT solve the problem and do NOT compute or hardcode the final answer.
Output ONLY a JSON array of 1 to 3 check objects (no prose, no comments)."""
assert TEMPLATE.startswith(_TEMPLATE_HEAD)
THINK_TEMPLATE = THINK_GUIDE + TEMPLATE[len(_TEMPLATE_HEAD):]


# ---------------------------------------------------------------------------
# Safe expression evaluation
# ---------------------------------------------------------------------------

_SAFE_FUNCS = {
    "abs": abs, "min": min, "max": max,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "ln": math.log,
    "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "True": True, "False": False}


def _clean_expr(expr, allow_caret_pow=True, brackets_to_parens=False, implicit_mult=None):
    s = str(expr).strip().replace("−", "-").replace("–", "-")
    if brackets_to_parens:
        s = s.replace("[", "(").replace("]", ")")
    if allow_caret_pow:
        s = s.replace("^", "**")
    if implicit_mult is None:
        implicit_mult = allow_caret_pow   # numeric expressions only, never Boolean ones
    if implicit_mult:
        # "4(y-1)" -> "4*(y-1)", ")(" -> ")*(", ")2" -> ")*2". A number glued to a
        # name ("log10(") is left alone: \b needs a non-word character before it.
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*\(", r"\1*(", s)
        s = re.sub(r"\)\s*(?=[(\d])", ")*", s)
    return s


def _clean_bool_expr(expr):
    s = _clean_expr(expr, allow_caret_pow=False)
    s = re.sub(r"\bxor\b", "!=", s, flags=re.I)   # Booleans: xor is "not equal"
    # Support "X implies Y" -> "(not (X)) or (Y)"
    m = re.match(r"^(.*?)\bimplies\b(.*)$", s, re.I)
    if m:
        return f"(not ({m.group(1).strip()})) or ({m.group(2).strip()})"
    return s


def _eval_ast(node, env):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError(f"unsupported constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"unknown name {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.Not):
            return not bool(v)
        raise ValueError(f"unsupported unary op {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        l, r = _eval_ast(node.left, env), _eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.Pow):
            return l ** r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
        raise ValueError(f"unsupported binop {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_ast(v, env)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_ast(v, env)) for v in node.values)
        raise ValueError(f"unsupported boolop {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_ast(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast(comp, env)
            ok = (
                left == right if isinstance(op, ast.Eq) else
                left != right if isinstance(op, ast.NotEq) else
                left < right if isinstance(op, ast.Lt) else
                left <= right if isinstance(op, ast.LtE) else
                left > right if isinstance(op, ast.Gt) else
                left >= right if isinstance(op, ast.GtE) else None
            )
            if ok is None:
                raise ValueError(f"unsupported compare {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a, env) for a in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"unsupported syntax {type(node).__name__}")


def safe_eval(expr, env=None, allow_caret_pow=True):
    tree = ast.parse(_clean_expr(expr, allow_caret_pow=allow_caret_pow), mode="eval")
    return _eval_ast(tree, env or {})


def _free_names(expr):
    tree = ast.parse(_clean_expr(expr), mode="eval")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTS:
            names.add(node.id)
    return names


# ---------------------------------------------------------------------------
# Fixed typed checkers: each returns (True/False/None, detail_str)
#   True  = answer passes this check
#   False = answer fails this check (caught!)
#   None  = check form itself is malformed or unrunnable (broken, never a reject)
# ---------------------------------------------------------------------------

def _as_float(v):
    if isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def check_sanity_bound(spec, answer):
    op = str(spec.get("op") or "").strip().lower()
    if op == "is_int":
        a = _as_float(answer)
        if a is None:
            return None, "numeric bound on a non-numeric answer"
        return abs(a - round(a)) <= 1e-9, f"is_int({a})"
    if op == "in":
        allowed = spec.get("value")
        if not isinstance(allowed, list) or not allowed:
            return None, "missing allowed list"
        return answer in allowed or str(answer) in [str(x) for x in allowed], f"in {allowed}"
    a = _as_float(answer)
    if a is None:   # e.g. "> 0" on a letter: the check does not apply, it is not a reject
        return None, "numeric bound on a non-numeric answer"
    val = spec.get("value")
    if op == "between":
        if not isinstance(val, list) or len(val) != 2:
            return None, "between needs [lo, hi]"
        lo, hi = _as_float(val[0]), _as_float(val[1])
        if lo is None or hi is None or lo > hi:
            return None, "bad bounds"
        return (lo - 1e-9 <= a <= hi + 1e-9), f"{lo} <= {a} <= {hi}"
    b = _as_float(val)
    if b is None:
        return None, "non-numeric bound"
    if op == ">":
        return a > b, f"{a} > {b}"
    if op == ">=":
        return a >= b - 1e-9, f"{a} >= {b}"
    if op == "<":
        return a < b, f"{a} < {b}"
    if op == "<=":
        return a <= b + 1e-9, f"{a} <= {b}"
    return None, f"unknown op {op!r}"


def check_best_check(spec, answer):
    a = _as_float(answer)
    if a is None:
        return None, "numeric check on a non-numeric answer"
    obj = spec.get("objective")
    rng = spec.get("range")
    if not obj or not isinstance(rng, list) or len(rng) != 2:
        return None, "missing objective or range"
    lo, hi = _as_float(rng[0]), _as_float(rng[1])
    if lo is None or hi is None or lo >= hi:
        return None, "bad range"
    sense = str(spec.get("sense") or "min").strip().lower()
    if sense not in ("min", "max"):
        return None, f"bad sense {sense!r}"
    subs = spec.get("substitute") or {}
    if not isinstance(subs, dict):
        return None, "bad substitute"
    var = spec.get("var")
    if not var:
        free = _free_names(obj) - set(subs.keys())
        for sub_e in subs.values():
            free |= (_free_names(sub_e) - set(subs.keys()))
        if len(free) != 1:
            return None, f"cannot infer single free var from {sorted(free)}"
        (var,) = free
    if not subs and _clean_expr(obj) == var:
        return None, "trivial objective (bare variable)"

    def eval_obj(x_val):
        env = {var: x_val}
        for k, sub_e in subs.items():
            env[k] = safe_eval(sub_e, env)
        return float(safe_eval(obj, env))

    answer_is = str(spec.get("answer_is") or "value").strip().lower()
    span = hi - lo
    xs = [lo + span * i / 400.0 for i in range(401)]
    try:
        vals = [eval_obj(x) for x in xs]
    except Exception as e:
        return None, f"eval failed: {e}"
    best_val = min(vals) if sense == "min" else max(vals)
    # Refine around the best grid point (ternary search), so the optimum is
    # exact enough to check the answer from both sides.
    i = vals.index(best_val)
    left, right = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    better = (lambda u, v: u < v) if sense == "min" else (lambda u, v: u > v)
    try:
        for _ in range(100):
            m1, m2 = left + (right - left) / 3, right - (right - left) / 3
            if better(eval_obj(m1), eval_obj(m2)):
                right = m2
            else:
                left = m1
        refined = eval_obj((left + right) / 2)
        if better(refined, best_val):
            best_val = refined
    except Exception:
        pass   # keep the grid value
    tol = 1e-4 * max(1.0, abs(best_val))

    if answer_is == "value":
        # Two-sided: a value past the optimum is impossible, not "even better".
        word = "min" if sense == "min" else "max"
        return (abs(a - best_val) <= tol), f"val {a} vs true {word} {best_val:.6g}"
    if answer_is == "arg":
        if not (lo - 1e-6 <= a <= hi + 1e-6):
            return False, f"arg {a} outside [{lo}, {hi}]"
        try:
            fa = eval_obj(a)
        except Exception as e:
            return None, f"eval at answer failed: {e}"
        # Quadratic optima are flat O(dx^2), so use a tight relative tolerance
        arg_tol = 1e-9 * max(1.0, abs(best_val))
        probes = [a + d for d in (-1e-4 * span, 1e-4 * span, -1e-3 * span, 1e-3 * span, -1e-2 * span, 1e-2 * span)
                  if lo <= a + d <= hi]
        probe_vals = [eval_obj(p) for p in probes] + [best_val]
        if sense == "min":
            better = min(probe_vals)
            return (fa <= better + arg_tol), f"f({a})={fa:.8g} vs best={better:.8g}"
        better = max(probe_vals)
        return (fa >= better - arg_tol), f"f({a})={fa:.8g} vs best={better:.8g}"
    return None, f"bad answer_is {answer_is!r}"


def _parse_eq(eq_str):
    import sympy as sp
    s = _clean_expr(eq_str, brackets_to_parens=True)
    if any(op in s for op in (">=", "<=", ">", "<")):
        raise ValueError("inequality not an equation")
    # Prevent SymPy from treating variable names like I, S, N, E, O, Q as built-ins
    sym_locals = {name: sp.Symbol(name) for name in re.findall(r"\b[A-Za-z_]\w*\b", s)
                  if name not in _SAFE_FUNCS and name not in ("pi",)}
    if "==" in s:
        lhs, rhs = s.split("==", 1)
        return sp.sympify(lhs, locals=sym_locals) - sp.sympify(rhs, locals=sym_locals)
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        return sp.sympify(lhs, locals=sym_locals) - sp.sympify(rhs, locals=sym_locals)
    return sp.sympify(s, locals=sym_locals)


def check_plug_back(spec, answer):
    import sympy as sp
    a = _as_float(answer)
    if a is None:
        return None, "numeric check on a non-numeric answer"
    ans_var = spec.get("answer_var")
    if not ans_var:
        return None, "missing answer_var"
    try:
        if spec.get("model") and spec.get("data"):
            model_eq = _parse_eq(spec["model"])
            unknowns = [sp.Symbol(u) for u in (spec.get("unknowns") or [])]
            var_names = list(spec.get("vars") or [])
            data_eqs = []
            for row in spec["data"]:
                if isinstance(row, dict):
                    sub = {sp.Symbol(k): sp.nsimplify(v) for k, v in row.items()}
                elif isinstance(row, list) and len(row) == len(var_names):
                    sub = {sp.Symbol(k): sp.nsimplify(v) for k, v in zip(var_names, row)}
                else:
                    return None, "bad data row"
                data_eqs.append(model_eq.subs(sub))
            sols = sp.solve(data_eqs, unknowns, dict=True)
            if not sols:
                return None, "could not solve model unknowns"
            # Prefer a real positive solution if one exists
            real_sols = []
            for s in sols:
                try:
                    vals = {k: complex(v.evalf()) for k, v in s.items()}
                    if all(abs(c.imag) < 1e-9 for c in vals.values()):
                        real_sols.append({k: c.real for k, c in vals.items()})
                except Exception:
                    continue
            pos_sols = [s for s in real_sols if all(v > 0 for v in s.values())]
            chosen = pos_sols or real_sols
            if not chosen:
                return None, "no real solution for unknowns"
            query = dict(spec.get("query") or {})
            query[ans_var] = a
            qsub = {sp.Symbol(k): v for k, v in query.items()}
            best_res = None
            for s in chosen:
                full = dict(s)
                full.update(qsub)
                val = complex(model_eq.subs(full).evalf())
                if abs(val.imag) < 1e-6:
                    r = abs(val.real)
                    best_res = r if best_res is None else min(best_res, r)
            if best_res is None:
                return None, "query residual undefined"
            return (best_res <= 1e-3), f"residual={best_res:.3g}"

        if spec.get("equations"):
            eqs = [_parse_eq(e) for e in spec["equations"]]
            ans_sym = sp.Symbol(ans_var)
            all_syms = set().union(*(e.free_symbols for e in eqs))
            if ans_sym not in all_syms:
                return None, f"answer_var {ans_var!r} not in equations"
            other_syms = sorted(all_syms - {ans_sym}, key=lambda s: s.name)
            sub_eqs = [e.subs(ans_sym, a) for e in eqs]
            if not other_syms:
                res = max(abs(float(e.evalf())) for e in sub_eqs)
                return (res <= 1e-3), f"residual={res:.3g}"
            # Solve for other_syms using the full system, then check if ans_var matches
            sols = sp.solve(eqs, [ans_sym] + other_syms, dict=True)
            if not sols:
                return None, "equations unsolvable"
            best_gap = None
            for s in sols:
                if ans_sym not in s:
                    continue
                val = complex(s[ans_sym].evalf())
                if abs(val.imag) < 1e-6:
                    gap = abs(val.real - a)
                    best_gap = gap if best_gap is None else min(best_gap, gap)
            if best_gap is None:
                return None, "no real solution"
            tol = 1e-3 * max(1.0, abs(a))
            return (best_gap <= tol), f"gap={best_gap:.3g}"
        return None, "plug_back needs equations or model+data"
    except Exception as e:
        return None, f"sympy error: {e}"


def check_ledger(spec, answer):
    a = _as_float(answer)
    if a is None:
        return None, "numeric check on a non-numeric answer"
    state = dict(spec.get("state") or {})
    steps = spec.get("steps") or []
    if not isinstance(state, dict) or not isinstance(steps, list) or not steps:
        return None, "missing state or steps"
    try:
        env = {k: float(safe_eval(v, {})) if isinstance(v, str) else float(v)
               for k, v in state.items()}
        total = 0.0
        has_add = False
        for step in steps:
            if not isinstance(step, dict):
                return None, "bad step"
            upd = step.get("update") or {}
            # Snapshot before applying updates in this step so m_before = m works
            snap = dict(env)
            for k, expr in upd.items():
                env[k] = float(safe_eval(expr, snap))
                snap[k] = env[k]
            if "add" in step and step["add"] is not None:
                has_add = True
                total += float(safe_eval(step["add"], env))
        expect = spec.get("expect_state") or {}
        for k, v in expect.items():
            target = float(v)
            if k not in env or abs(env[k] - target) > 1e-3 * max(1.0, abs(target)):
                return None, f"ledger self-check failed: {k}={env.get(k)} != {target}"
        if not has_add:
            return None, "ledger had no 'add' accumulator"
        tol = 1e-2 * max(1.0, abs(total))
        return (abs(a - total) <= tol), f"answer={a} vs ledger={total:.6g}"
    except Exception as e:
        return None, f"ledger error: {e}"


def check_exhaustive_bool(spec, answer):
    vars_ = spec.get("vars")
    constraints = spec.get("constraints")
    options = spec.get("options")
    if (not isinstance(vars_, list) or not vars_ or len(vars_) > 12
            or not isinstance(constraints, list) or not constraints
            or not isinstance(options, dict) or not options):
        return None, "bad exhaustive_bool spec"
    ans = str(answer).strip().upper()
    if ans not in {k.upper(): k for k in options}:
        return False, f"option {ans!r} not in {sorted(options)}"
    opt_expr = {k.upper(): v for k, v in options.items()}[ans]
    try:
        sat = []
        for bits in itertools.product((False, True), repeat=len(vars_)):
            env = dict(zip(vars_, bits))
            if all(bool(safe_eval(_clean_bool_expr(c), env, allow_caret_pow=False)) for c in constraints):
                sat.append(env)
        if not sat:
            return None, "no satisfying assignment (constraints inconsistent)"
        holds = all(bool(safe_eval(_clean_bool_expr(opt_expr), env, allow_caret_pow=False)) for env in sat)
        return holds, f"{len(sat)} sat assignment(s); option {ans} holds={holds}"
    except Exception as e:
        return None, f"bool eval error: {e}"


CHECKERS = {
    "sanity_bound": check_sanity_bound,
    "best_check": check_best_check,
    "plug_back": check_plug_back,
    "ledger": check_ledger,
    "exhaustive_bool": check_exhaustive_bool,
}


def extract_checks(reply):
    """Parse a JSON list of check objects from model reply."""
    text = str(reply or "").strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None, "no JSON array found"
    try:
        data = json.loads(text[start:end + 1])
    except ValueError as e:
        return None, f"bad JSON: {e}"
    if not isinstance(data, list) or not data:
        return None, "empty or non-list JSON"
    return data, None


# J-11. The limit is on the checker's own processor time, so a busy computer
# cannot turn a check that works into one that does not. The wall clock only stops
# one that gets no processor at all. Either way the check gave no result: "timeout",
# which leaves the item unscored, never "broken" and never "missed".
CHECK_CPU_S = 20
CHECK_WALL_S = 600
TIMEOUT = "timeout"


def _child(kind, spec, answer, q):
    q.put(time.process_time())      # loading Python and this file is not the check's time
    try:
        q.put(CHECKERS[kind](spec, answer))
    except Exception as e:   # a checker should never raise; count it as broken
        q.put((None, f"checker raised: {e}"))


def _run_one(kind, spec, answer):
    """One checker in a separate process, so a sympy solve that never ends
    (a hard plug_back system) cannot hang the scorer."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_child, args=(kind, spec, answer, q))
    proc.start()
    start, used, out, base = time.time(), 0.0, None, None
    while out is None and used < CHECK_CPU_S and time.time() - start < CHECK_WALL_S:
        try:
            got = q.get(timeout=0.2)
            if base is None:
                base = got
            else:
                out = got
        except queue.Empty:
            if not proc.is_alive():
                try:                            # it may have answered just before it ended
                    while out is None:
                        got = q.get(timeout=5)
                        base, out = (got, None) if base is None else (base, got)
                except queue.Empty:
                    out = (None, "checker crashed")
                break
            try:
                spent = psutil.Process(proc.pid).cpu_times()
                used = spent.user + spent.system - base if base is not None else 0.0
            except psutil.Error:
                pass                            # it just ended: the next round reads its answer
    if proc.is_alive():
        if out is None:
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        else:
            proc.join(5)
    if out is None:
        q.cancel_join_thread()
    q.close()
    if out is None:
        return TIMEOUT, (f"no result after {CHECK_CPU_S}s of processor time" if used >= CHECK_CPU_S else
                         f"no result in {CHECK_WALL_S}s, only {used:.0f}s of them on the processor")
    return out


_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _bound_from_problem(spec, task_text):
    """A sanity_bound's numbers must appear in the problem (or be 0 or 1): a
    small model guessing a magnitude ("unlikely to exceed 10000") is not a check."""
    op = str(spec.get("op") or "").strip().lower()
    if op in ("is_int", "in"):
        return True
    val = spec.get("value")
    vals = val if isinstance(val, list) else [val]
    given = {float(t.replace(",", "")) for t in _NUM_RE.findall(task_text)} | {0.0, 1.0}
    for v in vals:
        f = _as_float(v)
        if f is None or not any(abs(f - g) <= 1e-9 * max(1.0, abs(g)) for g in given):
            return False
    return True


def run_checks(specs, answer, task_text=None):
    """Run all valid checks in `specs` on `answer`.
    Returns (passed: bool | None | TIMEOUT, per_check_details: list). A check that
    fails settles it; else one that timed out leaves the answer unknown."""
    details = []
    any_ran = timed_out = False
    all_ok = True
    for s in specs:
        if not isinstance(s, dict):
            details.append(("broken", "non-dict check"))
            continue
        kind = str(s.get("type") or "").strip().lower()
        fn = CHECKERS.get(kind)
        if fn is None:
            details.append(("broken", f"unknown type {kind!r}"))
            continue
        if kind == "sanity_bound" and task_text is not None and not _bound_from_problem(s, task_text):
            details.append(("broken", f"sanity_bound: value {s.get('value')!r} not from the problem"))
            continue
        ok, msg = _run_one(kind, s, answer)
        if ok == TIMEOUT:
            timed_out = True
            details.append((TIMEOUT, f"{kind}: {msg}"))
        elif ok is None:
            details.append(("broken", f"{kind}: {msg}"))
        else:
            any_ran = True
            details.append(("pass" if ok else "fail", f"{kind}: {msg}"))
            if not ok:
                all_ok = False
    if timed_out and all_ok:
        return TIMEOUT, details
    return (all_ok if any_ran else None), details


def checker_hash():
    """J-11. What a report depends on besides the replies: this file (the checkers,
    the wrong answers, the rules here) and sympy. Two reports compare only if it matches."""
    import sympy
    code = Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256((code + sympy.__version__).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Notebook generation & local scoring
# ---------------------------------------------------------------------------

_HEAD_MD = """# Hive -- typed check-slot test__TITLE__

__WHAT__ Each of 20 questions (the 11 tuned ones plus 9 fresh). No Python code written by
the model; our fixed local checkers run the maths.

**Before you start:** GPU **T4**, **Internet on**. No input datasets needed.

**Then:** download `/kaggle/working/__NAME__.zip` and on your machine run
`python cache_logger/typed_checks_test.py score __NAME___results.jsonl`. Grading stays local."""

_CASES_CELL = """import json
CASES = json.loads(r'''__CASES__''')
OUT = '/kaggle/working/__NAME__'
os.makedirs(OUT, exist_ok=True)
print(len(CASES), 'prompts')"""

_LOAD_CELL = """os.environ['HIVE_SERVING'] = 'v2'   # before anything reads it
import torch
import main, serving

model, tokeniser = main.load_model('none')   # planning runs adapter-off under v2
"""

_PLAIN_GEN = _LOAD_CELL + """plan_fn = serving.call_fn(model, tokeniser, greedy=True, max_new_tokens=600)

def generate(c):
    return dict(reply=plan_fn(c['prompt']))
print('ready')"""

# The thinker's pattern (thinker.py): thinking on, Qwen3's sampled settings
# (greedy thinking loops), adapter off. A run that hits the budget is closed
# and the form is filled greedily, so every item ends with a reply to score.
_THINK_GEN = _LOAD_CELL + """import zlib
THINK_TOKENS, FILL_TOKENS, CLOSE = 4096, 800, '\\n</think>\\n\\n'
stops = serving.stop_ids(tokeniser)
pad = tokeniser.pad_token_id if tokeniser.pad_token_id is not None else stops[-1]

def _cut(ids):
    return ids[:next((k for k, t in enumerate(ids) if t in stops), len(ids))]

def generate(c):
    torch.manual_seed(zlib.crc32(c['id'].encode()))   # sampled, but repeatable per item
    ids = torch.tensor([serving.render(tokeniser, c['prompt'], thinking=True)],
                       device=serving._model_device(model))
    with torch.no_grad(), serving.adapter_off(model, force=True):
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=THINK_TOKENS, do_sample=True, temperature=0.6,
                             top_p=0.95, top_k=20, eos_token_id=stops, pad_token_id=pad)
        new = out[0, ids.shape[1]:].tolist()
        used = _cut(new)
        capped = len(used) == len(new)   # no stop token: hit the budget
        text = tokeniser.decode(used, skip_special_tokens=False)
        tokens = len(used)
        if capped:   # out of budget: close the thought if still open, then fill the form
            tail_text = CLOSE if '</think>' not in text else ''
            seq = out
            if tail_text:
                tail = tokeniser(tail_text, return_tensors='pt', add_special_tokens=False)['input_ids']
                seq = torch.cat([out, tail.to(out.device)], dim=1)
            more = model.generate(input_ids=seq, attention_mask=torch.ones_like(seq),
                                  max_new_tokens=FILL_TOKENS, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, eos_token_id=stops, pad_token_id=pad)
            m = _cut(more[0, seq.shape[1]:].tolist())
            text += tail_text + tokeniser.decode(m, skip_special_tokens=False)
            tokens += len(m)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for sp in ('<|im_end|>', '<|endoftext|>'):
        text = text.replace(sp, '')
    think, sep, reply = text.partition('</think>')
    if not sep:   # no thinking block at all
        think, reply = '', text
    return dict(reply=reply.strip(), think=think.replace('<think>', '').strip(),
                capped=capped, tokens=tokens)
print('ready')"""

# Resume skips a row only if it was made from the same prompt: an edited
# prompt reruns (run 3 silently reused run 2's replies).
_LOOP_CELL = """import time
path = os.path.join(OUT, '__NAME___results.jsonl')
done = set()
if os.path.exists(path):
    done = {(r['id'], r.get('prompt_sha')) for r in
            (json.loads(l) for l in open(path, encoding='utf-8') if l.strip())}
todo = [c for c in CASES if (c['id'], c['prompt_sha']) not in done]
print(len(CASES) - len(todo), 'already done with this prompt,', len(todo), 'to go')

t0 = time.time()
with open(path, 'a', encoding='utf-8') as f:
    for c in todo:
        t = time.time()
        row = dict(id=c['id'], item=c['item'], prompt_sha=c['prompt_sha'], **generate(c))
        row['seconds'] = round(time.time() - t, 1)
        f.write(json.dumps(row, ensure_ascii=False) + '\\n')
        f.flush()
        print(c['id'], f"({row['seconds']}s, {row.get('tokens', '?')} tokens,"
              f" {len(row['reply'])} reply chars{', CAPPED' if row.get('capped') else ''})")
print('done in', round((time.time() - t0) / 60, 1), 'min')"""

_ZIP_CELL = """import shutil
shutil.make_archive('/kaggle/working/__NAME__', 'zip', OUT)
print('download /kaggle/working/__NAME__.zip')"""

ARMS = {
    False: dict(name="typed_checks", title="", nb=OUT_NB, template=TEMPLATE, gen=_PLAIN_GEN,
                what="Asks the served 4B (v2, adapter-off, greedy, thinking off, 600 tokens) to fill "
                     "1-3 typed JSON check forms for"),
    True: dict(name="typed_checks_think", title=" (think-first arm)", nb=OUT_NB_THINK,
               template=THINK_TEMPLATE, gen=_THINK_GEN,
               what="Asks the served 4B (v2, adapter-off, thinking ON with a 4096-token budget, "
                    "Qwen3 sampling, seeded per item) to think about the checks -- units, limits, "
                    "phases, what must add up -- without solving, then fill 1-3 typed JSON check "
                    "forms for. About 1-3 min per item on a T4."),
}


def _cells(arm):
    return [("markdown", _HEAD_MD.replace("__TITLE__", arm["title"]).replace("__WHAT__", arm["what"])),
            fire_drill.CELLS[1],   # clone / reset to origin/main
            fire_drill.CELLS[2],   # pinned pip install
            ("code", _CASES_CELL), ("code", arm["gen"]), ("code", _LOOP_CELL), ("code", _ZIP_CELL)]


def write_notebook(cases, arm):
    payload = json.dumps(cases, ensure_ascii=False, indent=1).replace("'''", "' ''")
    cells = []
    for idx, (kind, src) in enumerate(_cells(arm)):
        src = src.replace("__CASES__", payload).replace("__NAME__", arm["name"])
        cell = {"id": f"cell-{idx}", "cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    arm["nb"].parent.mkdir(exist_ok=True)
    arm["nb"].write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def make(args):
    arm = ARMS[args.think]
    prompts = bench_runner.load_prompts(fire_drill.PROMPTS)
    cases = []
    for item in items():
        task = bench_runner.colony_text(prompts[item])
        prompt = arm["template"].format(task=task)
        sha = hashlib.sha256((arm["name"] + "\n" + prompt).encode("utf-8")).hexdigest()[:12]
        cases.append(dict(id=item, item=item, prompt_sha=sha, prompt=prompt))
    write_notebook(cases, arm)
    print(f"{len(cases)} prompts -> {arm['nb']}")


_NUM_IN_TEXT = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def solved_in_thinking(think, key):
    """True if the thinking text states the key answer: a number within 0.5%
    of a numeric key, or "answer is X" / a boxed X for a letter key. Then the
    checks were written by something that had already solved the problem."""
    think = str(think or "")
    if not think:
        return False
    if isinstance(key, str):
        k = re.escape(key.strip())
        return bool(re.search(rf"(?:answer|option|choice)\s*(?:is|:)?\s*\(?{k}\b|boxed\{{{k}\}}", think, re.I))
    try:
        kf = float(key)
    except (TypeError, ValueError):
        return False
    tol = 0.005 * max(abs(kf), 1e-9)
    for m in _NUM_IN_TEXT.finditer(think):
        try:
            if abs(float(m.group()) - kf) <= tol:
                return True
        except ValueError:
            pass
    return False


def score(args):
    problems = hive_grader.load_problems()
    raw_rows = fire_drill.read_jsonl(args.results)
    # Keep the latest row per item if a resumed run appended after a prompt_sha change,
    # in canonical item order so the replies hash does not depend on file order.
    order = items()
    rows = sorted({r["item"]: r for r in raw_rows}.values(), key=lambda r: order.index(r["item"]))
    prompts = bench_runner.load_prompts(fire_drill.PROMPTS)
    think_arm = any("think" in r for r in rows)
    report = args.report or (REPORT_THINK if think_arm else REPORT)
    replies = hashlib.sha256(json.dumps([[r["item"], r["reply"]] for r in rows]).encode("utf-8")).hexdigest()[:12]
    stamp = f"checker {checker_hash()}, replies {replies}"
    print(stamp)
    lines = ["# Typed check-slot test" + (" (think-first arm)" if think_arm else ""), "",
             f"{stamp}. Compare only with a report of the same checker.", ""]
    tallies = {g: dict(runs=0, caught=0, clean_caught=0, false_alarm=0, right_n=0, broken=0, wrong_n=0,
                       solved=0, capped=0, invalid=0)
               for g in ("tuned", "fresh")}
    for r in rows:
        item = r["item"]
        p = problems[item]
        t = tallies["fresh" if item in FRESH else "tuned"]
        task_text = bench_runner.colony_text(prompts[item])
        if item in WRONG:
            t["wrong_n"] += 1
        solved = solved_in_thinking(r.get("think"), underpaint_test.key_value(p))
        t["solved"] += solved
        t["capped"] += bool(r.get("capped"))
        specs, err = extract_checks(r["reply"])
        if err:
            t["broken"] += 1
            status = f"BROKEN ({err})"
            r_det, w_det = [], []
        else:
            right_val = underpaint_test.key_value(p)
            r_ok, r_det = run_checks(specs, right_val, task_text)
            w_ok, w_det = (run_checks(specs, WRONG[item], task_text) if item in WRONG else (None, []))
            if TIMEOUT in (r_ok, w_ok):
                t["invalid"] += 1
                t["wrong_n"] -= item in WRONG   # not scored: neither caught nor missed
                status = "INVALID RUN (a check timed out; not scored)"
            elif r_ok is None:
                t["broken"] += 1
                status = f"BROKEN (no runnable check: {r_det})"
            else:
                t["runs"] += 1
                t["right_n"] += 1
                fa = r_ok is False
                t["false_alarm"] += fa
                status = "right answer " + ("REJECTED (false alarm)" if fa else "accepted")
                if item in WRONG:
                    caught = w_ok is False
                    t["caught"] += caught
                    if caught and not fa:
                        t["clean_caught"] += 1
                    status = ("wrong answer CAUGHT" if caught else "wrong answer missed") + "; " + status
        if solved:
            status += "; SOLVED IN THINKING (checks not independent)"
        if r.get("capped"):
            status += "; thinking capped"
        lines += [f"## {item}  ({r.get('seconds')}s, {r.get('tokens', '?')} tokens)", "", f"**{status}**", "",
                  "```json", (json.dumps(specs, indent=2) if specs else str(r["reply"])[:1200]), "```", "",
                  f"- right: {r_det}"]
        if w_det:
            lines.append(f"- wrong: {w_det}")
        if r.get("think"):
            lines += ["", "<details><summary>thinking</summary>", "", "```text", r["think"], "```",
                      "", "</details>"]
        lines.append("")
        print(f"{item:6} {'fresh' if item in FRESH else 'tuned'}  {status}")
    print()
    for g, t in tallies.items():
        if t["wrong_n"] or t["right_n"] or t["broken"] or t["invalid"]:
            line = (f"{g:5}: wrong caught {t['caught']}/{t['wrong_n']} (clean: {t['clean_caught']}/{t['wrong_n']}), "
                  f"false alarms {t['false_alarm']}/{t['right_n']} checks that ran, broken {t['broken']}"
                  + f", invalid {t['invalid']}"
                  + (f", solved in thinking {t['solved']}, capped {t['capped']}" if think_arm else ""))
            print(line)
            lines.append(f"- {line}")
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nfull report: {report}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mp = sub.add_parser("make")
    mp.add_argument("--think", action="store_true", help="think-first arm (thinking on, 4096 tokens)")
    sp = sub.add_parser("score")
    sp.add_argument("results", type=Path)
    sp.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
