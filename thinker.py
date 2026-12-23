"""
thinker.py -- think first, then split (THINK_FIRST.md, P1).

Before the colony runs, the thinker solves the whole request the way the
plain call does (Qwen3 chat, thinking ON, adapter off, up to 4096 tokens),
n times in one batch. Each run ends with PLAN: and a last ANSWER: line.

If >= 2 ANSWER lines agree -- numbers with their units, or option letters,
never prose -- and at least one of the agreeing runs finished uncapped, that
line is the answer and the colony never starts. With n=1 (the default since
the time run: 3 batched runs cost 2.1-2.4x one) the single run settles when
it finished uncapped with a number or letter. Otherwise the colony runs,
with the best PLAN as background in its agents' think() seeds, and the
thinker's own best line is kept as the fallback the gate compares against.

Agreement is a stopping signal, not verification: the runs share a prompt
and are sampled at T=0.6, so their mistakes are correlated.
"""
import math
import os
import re
import time

import hive_grader
import serving
import usage
from text_utils import sanitize_thought_text

INSTRUCTION = (
    "\n\nSolve this completely. When you are done, write PLAN: followed by at most 6 short "
    "numbered steps that your solution followed. Then write a last line ANSWER: followed by "
    "only the final value with its unit, or only the option letter, or NONE if you could not "
    "finish.")
CHOICE_MARK = "Answer with the letter of the correct option."
PLAN_MAX_CHARS = 600
AGREE_REL_TOL = 1e-3      # a consensus bar only; the answer key still grades
CLOSE_TOKENS = 400        # a capped run gets this many greedy tokens to answer
# Time run 2026-11-23: a bare "</think>" closure wrote a long write-up and
# never reached PLAN:/ANSWER:. So the closure starts the plan itself, and a
# run still without an ANSWER line is made to give one.
CLOSE_TEXT = "\n</think>\n\nPLAN:\n"
FORCE_ANSWER_TEXT = "\nANSWER:"
ANSWER_TOKENS = 40

_ANSWER_RE = re.compile(r"^[ \t>*#\-\u2022]*ANSWER[ \t*]*:[ \t*]*(.*?)[ \t*]*$", re.M | re.I)
_PLAN_RE = re.compile(r"^[ \t>*#\-\u2022]*PLAN[ \t*]*:(.*?)(?=^[ \t>*#\-\u2022]*ANSWER[ \t*]*:|\Z)",
                      re.M | re.I | re.S)
_NUM_PREFIX_RE = re.compile(
    r"\s*(?:(?:about|approximately|approx\.?|roughly|~|≈)\s*"
    r"|[A-Za-z_][\w]{0,15}\s*(?:=|≈)\s*)?"
    r"(?:(?:Rs\.?|INR|USD|EUR|GBP|US\$|\$|₹|€|£)\s*)?",
    re.I,
)
_PROSE_STOP_WORDS = frozenset(
    "per of each and or to for in because if when that is are was were by with from".split()
)
_NUM_SUFFIX_RE = re.compile(
    r"\s*(?:([A-Za-z][\w/^·\-]*)(?:\s+([A-Za-z][\w/^·\-]*))?)?\s*[.)]?\s*"
)
_CHOICE_RE = re.compile(r"\s*(?:(?:option|choice)\s+)?\(?([A-Da-d])\)?\.?\s*", re.I)   # the grader's labels are A-D too
_BOXED_MARK_RE = re.compile(r"(?:^|\n)\s*ANSWER:\s*|\s*$")


def visible(text):
    """The part of a thinking-mode run after the last </think> ('' if unclosed)."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return "" if "<think>" in text else text.strip()


def answer_value(text):
    """What follows the last ANSWER: in the visible text, or None."""
    found = _ANSWER_RE.findall(visible(text))
    return found[-1].strip() if found else None


def plan_text(text):
    """The last PLAN: block of the visible text, sanitised, without any
    ANSWER line, cut at a line boundary to PLAN_MAX_CHARS. None if absent."""
    found = _PLAN_RE.findall(visible(text))
    if not found:
        return None
    plan = sanitize_thought_text(found[-1]) or ""
    lines = [l.rstrip() for l in plan.strip().split("\n")
             if l.strip() and not _ANSWER_RE.match(l)]
    out = ""
    for line in lines:
        if len(out) + len(line) + 1 > PLAN_MAX_CHARS:
            break
        out += line + "\n"
    if not out and lines:
        out = lines[0][:PLAN_MAX_CHARS]
    return out.strip() or None


def parse_vote(value, choice_item):
    """("choice", letter) | ("num", value, unit) | None. Only a bare letter
    (option items) or one number with an optional unit votes; prose, plans
    and NONE never do."""
    if not value:
        return None
    v = value.strip().strip("*`$").rstrip(".").strip()
    if not v or v.upper() == "NONE":
        return None
    # _clean rewrites \boxed{x} to "\nANSWER: x\n"; take the x back out even mid-string.
    text = _BOXED_MARK_RE.sub(" ", hive_grader._clean(v)).strip()
    # Collapse unary sign spaces left by hive_grader._frac (e.g. "-\frac{1}{3}" -> "- 1/3").
    text = re.sub(r"(^|[\s(=≈])([\-−+])\s+(?=\d)", r"\1\2", text)
    if choice_item:
        m = _CHOICE_RE.fullmatch(text)
        return ("choice", m.group(1).upper()) if m else None
    toks = hive_grader._tokens(text)
    if len(toks) != 1 or not math.isfinite(toks[0].value):
        return None
    tok = toks[0]
    if not _NUM_PREFIX_RE.fullmatch(text[:tok.start]):
        return None
    rest = text[tok.end:]
    if tok.unit:
        rest_norm = re.sub(r"^([^\s/]+)(?:\s+per\s+|\s*/\s*)(?=\w)", r"\1/", rest.lstrip())
        if rest_norm.startswith(tok.unit):
            rest_tail = rest_norm[len(tok.unit):]
            if not re.fullmatch(r"\s*(?:RMS|rms|peak|pp|p-p|dc|ac|abs|gauge)?\s*[.)]?\s*", rest_tail):
                return None
        else:
            return None
    else:
        m_suf = _NUM_SUFFIX_RE.fullmatch(rest)
        if not m_suf:
            return None
        for w in m_suf.groups():
            if w and w.lower() in _PROSE_STOP_WORDS:
                return None
    return ("num", tok.value, tok.unit)


def _to_kelvin(val, unit):
    """Convert a temperature value+unit to Kelvin so 100 °C != 100 K != 100 °F."""
    u = (unit or "").strip()
    ul = u.lower()
    if ul in ("k", "kelvin"):
        return val
    if u in ("°C", "degC", "C") or ul in ("degc", "celsius", "°c"):
        return val + 273.15
    if u in ("°F", "degF", "F") or ul in ("degf", "fahrenheit", "°f"):
        return (val - 32.0) * 5.0 / 9.0 + 273.15
    return None


def agree(a, b):
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "choice":
        return a[1] == b[1]
    (_, va, ua), (_, vb, ub) = a, b
    ia, ib = hive_grader.unit_info(ua), hive_grader.unit_info(ub)
    # abs_tol stays 0: tiny quantities (pA, pF) must not all agree.
    if ia and ib:
        if ia[0] in ("kelvin", "celsius", "fahrenheit") and ib[0] in ("kelvin", "celsius", "fahrenheit"):
            ka, kb = _to_kelvin(va, ua), _to_kelvin(vb, ub)
            if ka is not None and kb is not None:
                return math.isclose(ka, kb, rel_tol=AGREE_REL_TOL)
            return (ua or "").strip() == (ub or "").strip() and math.isclose(va, vb, rel_tol=AGREE_REL_TOL)
        return ia[0] == ib[0] and math.isclose(va * ia[1], vb * ib[1], rel_tol=AGREE_REL_TOL)
    if ua and ub and ua.strip() != ub.strip():
        # Two units, one unknown to the grader: no conversion is possible,
        # so they agree only when written the same ("5 pF" is not "5 nF").
        return False
    # One side has no unit: raw values ("20" matches "20 mA", not "0.02 A").
    return math.isclose(va, vb, rel_tol=AGREE_REL_TOL)


def decide(runs, choice_item):
    """Vote over runs ([{text, capped, ...}]). Returns the agreed line (or
    None), the fallback line and its run index, the plan and its source."""
    lines = [answer_value(r["text"]) for r in runs]
    votes = [parse_vote(l, choice_item) for l in lines]

    def _has_unit(v):
        return v is not None and v[0] == "num" and bool(v[2])

    # Seed unit-bearing / choice votes before unitless votes, and require
    # mutual agreement with ALL group members so unitless "20" never bridges
    # "20 mA" and "20 V" into one group.
    order_idx = (
        [i for i, v in enumerate(votes) if v is not None and (v[0] == "choice" or _has_unit(v))]
        + [i for i, v in enumerate(votes) if v is not None and v[0] == "num" and not _has_unit(v)]
    )
    groups = []
    for i in order_idx:
        v = votes[i]
        for g in groups:
            if all(agree(votes[j], v) for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    for g in groups:
        g.sort()
    # Biggest group; ties go to the one with an uncapped run, then the earliest.
    best = max(groups, key=lambda g: (len(g), any(not runs[i]["capped"] for i in g), -min(g)),
               default=[])
    best_uncapped = [i for i in best if not runs[i]["capped"]]

    # n >= 2: at least two agree, one of them uncapped. n == 1 (time run
    # 2026-11-23: a batch of 3 cost 2.1-2.4x one call): the lone run settles
    # if it finished uncapped with a number or letter -- the plain call's own
    # behaviour on items it can finish.
    settles = len(best) >= 2 or len(runs) == 1
    agreed_run = best_uncapped[0] if settles and best_uncapped else None

    # Fallback (the gate's thinker-only answer): plurality, else the first
    # uncapped run with a usable parsed ANSWER line, else uncapped usable line.
    def _usable_line(l):
        if not l:
            return False
        s = l.strip().strip("*`$").rstrip(".").strip()
        return bool(s) and s.upper() != "NONE"

    with_line = [i for i, l in enumerate(lines) if _usable_line(l)]
    parsed_idx = [i for i in with_line if votes[i] is not None]
    if len(best) >= 2:
        fallback_run = (best_uncapped or best)[0]
    else:
        fallback_run = None
        for group in ([i for i in parsed_idx if not runs[i]["capped"]],
                      parsed_idx,
                      [i for i in with_line if not runs[i]["capped"]],
                      with_line):
            if group:
                fallback_run = group[0]
                break

    # Plan: the plurality group (uncapped first), else any uncapped run,
    # else any capped one.
    plurality = sorted(best, key=lambda i: runs[i]["capped"]) if len(best) >= 2 else []
    order = ([("plurality", i) for i in plurality]
             + [("uncapped", i) for i in range(len(runs)) if not runs[i]["capped"]]
             + [("capped", i) for i in range(len(runs)) if runs[i]["capped"]])
    plan, plan_source = None, "none"
    for source, i in order:
        plan = plan_text(runs[i]["text"])
        if plan:
            plan_source = source
            break

    return {
        "answer_line": f"ANSWER: {lines[agreed_run]}" if agreed_run is not None else None,
        "fallback_line": f"ANSWER: {lines[fallback_run]}" if fallback_run is not None else None,
        "fallback_run": fallback_run,
        # A number or an option letter, not prose: only these replace the
        # colony's answer (Orchestrator._ship).
        "fallback_scorable": fallback_run is not None and votes[fallback_run] is not None,
        "plan": plan, "plan_source": plan_source,
        "answers": lines,
    }


def ship_fallback():
    """HIVE_THINK_FALLBACK (default on): the thinker's own answer ships when
    its runs did not settle, and the colony's is only recorded."""
    return os.environ.get("HIVE_THINK_FALLBACK", "1").strip().lower() not in ("0", "false", "off", "no")


class Thinker:
    """`generate_fn(prompt, n) -> [{"text", "capped", "tokens"}]`; the
    default runs the model. Tests pass a fake."""

    def __init__(self, model=None, tokeniser=None, n=1, max_new_tokens=4096, generate_fn=None,
                 settle=True):
        self.model, self.tokeniser = model, tokeniser
        self.n, self.max_new_tokens = n, max_new_tokens
        # settle=False: never end the run, only hand the colony a plan. For a
        # request whose answer is a whole plan (the G5 school canary), where
        # one agreed figure ("40,000 rupees") is not an answer.
        self.settle = settle
        self.generate_fn = generate_fn or self._generate

    def solve(self, request_text):
        t0 = time.time()
        runs = self.generate_fn(request_text.rstrip() + INSTRUCTION, self.n)
        out = decide(runs, CHOICE_MARK in request_text)
        if not self.settle:
            out["answer_line"] = None
        out["runs"] = [dict(r, answer=a) for r, a in zip(runs, out.pop("answers"))]
        out["seconds"] = round(time.time() - t0, 1)
        out["n"] = self.n
        return out

    def _generate(self, prompt, n):
        import torch
        model, tok = self.model, self.tokeniser
        stops = serving.stop_ids(tok)
        pad = tok.pad_token_id if tok.pad_token_id is not None else (stops[-1] if stops else None)
        ids = torch.tensor([serving.render(tok, prompt, thinking=True)], device=serving._model_device(model))
        runs = []
        try:
            with torch.no_grad(), serving.adapter_off(model, force=True):
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=self.max_new_tokens, do_sample=True,
                                     temperature=0.6, top_p=0.95, top_k=20, num_return_sequences=n,
                                     eos_token_id=stops, pad_token_id=pad)
                for row in out:
                    new = row[ids.shape[1]:].tolist()
                    end = next((k for k, t in enumerate(new) if t in stops), None)
                    capped = end is None
                    used = new if capped else new[:end]
                    total_tokens = len(used)
                    text = tok.decode(used, skip_special_tokens=False)
                    if capped:
                        # A capped row ran to max_new_tokens, so it carries no padding.
                        seq = row.unsqueeze(0)
                        if "</think>" not in text:
                            seq, more, n_cont = self._continue(seq, CLOSE_TEXT, CLOSE_TOKENS, stops, pad)
                            text += CLOSE_TEXT + more
                            total_tokens += n_cont
                        if not answer_value(text):   # none, or an empty "ANSWER:" at the closure's end
                            seq, more, n_cont = self._continue(seq, FORCE_ANSWER_TEXT, ANSWER_TOKENS, stops, pad)
                            text += FORCE_ANSWER_TEXT + more
                            total_tokens += n_cont
                    for sp in ("<|im_end|>", "<|endoftext|>"):
                        text = text.replace(sp, "")
                    runs.append({"text": text, "capped": capped, "tokens": total_tokens})
                usage.tokens(ids.shape[1], sum(r["tokens"] for r in runs))
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return runs

    def _continue(self, seq, text, max_new_tokens, stops, pad):
        """Append `text` to the sequence and continue it greedily. Returns the
        extended sequence, decoded continuation (cut at a stop token), and token count."""
        import torch
        tail = self.tokeniser(text, return_tensors="pt", add_special_tokens=False
                              )["input_ids"].to(seq.device)
        ids = torch.cat([seq, tail], dim=1)
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  eos_token_id=stops, pad_token_id=pad)
        new = out[0, ids.shape[1]:].tolist()
        new = new[:next((k for k, t in enumerate(new) if t in stops), len(new))]
        cont = torch.tensor([new], dtype=ids.dtype, device=ids.device)
        return torch.cat([ids, cont], dim=1), self.tokeniser.decode(new, skip_special_tokens=False), len(new)
