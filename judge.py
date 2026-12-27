"""
judge.py

Tiered verification of agent outputs for Project Hive. Decides life and death.

Three tiers, run in escalating order, each gated behind the previous passing:

    Tier 1 -- fast_check     : sub-10ms syntax/execution check, runs on every output
    Tier 2 -- semantic_check : cosine similarity vs the target embedding the
                               caller supplies for THIS task (its own subtask
                               description, or the colony goal only for the
                               root task) -- runs only if tier 1 passed, and
                               is skipped entirely for a decomposer (a plan
                               isn't supposed to resemble the answer)
    Tier 3 -- deep_critique  : full LLM call, runs only when the caller flags
                               the output as needing a deep check (a child
                               promoting a result to its parent, or the root
                               task's final answer)

Energy-conservation principle: a tier 1 failure short-circuits immediately --
tiers 2 and 3 never run on broken output. Running an expensive check to
confirm something already known to be broken wastes energy the colony needs
elsewhere, and pollutes the eventual ghost record with noise instead of signal.

Judge does not own an embedding model. semantic_check takes pre-computed
embedding vectors (output_embedding, target_embedding) as arguments -- the
caller (agent_node / problem_parser) is responsible for producing them. This
keeps judge decoupled from any specific embedding backend.
"""

import re
import numpy as np
import serving
import usage
from text_utils import dedupe_and_cap as _dedupe_and_cap
from text_utils import figure_values as _figure_values


# --- Tier 2 thresholds -----------------------------------------------------
# The entire tuning surface for semantic drift detection. Adjust these two
# numbers after watching real colony runs -- if good agents get executed or
# drifting agents survive, these are the knobs to turn.
SEMANTIC_WARN_THRESHOLD = 0.6      # below this -> warn
SEMANTIC_EXECUTE_THRESHOLD = 0.3   # at or below this -> execute, too far gone

# Strike system: after this many warnings, skip the similarity check
# entirely on the next tier 2 pass and execute regardless of current score.
MAX_WARNINGS = 3

# PATCH 79: a REPORT this short under SEMANTIC_EXECUTE_THRESHOLD goes to the
# tier-3 critique instead of being executed on the topic score alone.
DRIFT_FLOOR_SHORT_WORDS = 40

# PATCH 41: WARNs a task may draw (across all its attempts) before a further
# low-similarity REPORT goes to the tier-3 critique instead of another WARN.
WARN_ESCALATE_AFTER = 1

# --- Tier 1 empty-answer detection ------------------------------------------
# A single-line REPORT matching either pattern is a label, not an answer --
# an ATX markdown heading ("## Summary") or a line wrapped entirely in bold
# markup ("**Conclusion**") with nothing else in the payload.
_HEADING_ONLY_RE = re.compile(r'^\s*#{1,6}\s+\S.*$')
_BOLD_ONLY_RE = re.compile(r'^\s*\*{1,3}[^*\n]+\*{1,3}\s*$')
_HEADING_LABELS_RE = re.compile(
    r"^(?:summary|conclusion|final\s+answer|answer|output|result|overview|notes?|plan|introduction)$",
    re.IGNORECASE,
)

# Common LLM non-answers that survive the "non-empty" check but carry no
# actual content. Compared against the REPORT with surrounding punctuation
# and markdown decoration stripped and casefolded.
_PLACEHOLDER_REPORTS = {
    "n/a", "na", "tbd", "todo", "none", "null", "done", "ok", "okay",
    "no answer", "no content", "pending", "n a",
}


def _code_without_comments_or_asserts(code):
    """PATCH 81. The code with # comments and assert statements removed: a figure
    named only in "# expect 4096" or "assert abs(x - 12.5) < 1e-9" is a check,
    not a typed-in answer."""
    import ast
    import io
    import tokenize
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type != tokenize.COMMENT]
        code = tokenize.untokenize(toks)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        code = re.sub(r"#[^\n]*", "", code)   # unparsable snippet: cut naively
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "\n".join(l for l in code.splitlines() if not re.match(r"^\s*assert\b", l))
    lines = code.splitlines(keepends=True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and getattr(node, "end_lineno", None) is not None:
            for ln in range(node.lineno - 1, node.end_lineno):
                raw = lines[ln].encode("utf-8")
                lo = node.col_offset if ln == node.lineno - 1 else 0
                hi = node.end_col_offset if ln == node.end_lineno - 1 else len(raw.rstrip(b"\r\n"))
                lines[ln] = (raw[:lo] + (b" " * max(0, hi - lo)) + raw[hi:]).decode("utf-8")
    return "".join(lines)


def typed_literal_note(output, tool_code, tool_output, task_text=""):
    """PATCH 81. A code note when the printout only echoes a number typed into
    the code, else "". Gate log T4-14: the agent put its guess 2730.67 into
    run_code and the critique accepted it as "matches the code". Fire drill
    2026-12-16: the same x1.5-wrong answers were caught 7 of 11 times bare and
    4 of 11 with a run_code that just prints them. A figure counts when the
    REPORT states it, the code holds it as a literal, the printout shows it,
    and the task text does not supply it (inputs may be typed in). Small whole
    numbers (indices, counts) are ignored."""
    if not tool_code or not tool_output:
        return ""
    said = _figure_values(str(output))
    typed = set(_figure_values(_code_without_comments_or_asserts(str(tool_code))))
    printed = set(_figure_values(str(tool_output)))
    given = set(_figure_values(str(task_text or "")))
    echoed = [said[v] for v in said
              if v in typed and v in printed and v not in given
              and not (float(v).is_integer() and abs(v) <= 10)]
    if not echoed:
        return ""
    return (f"the printed figure(s) {', '.join(echoed)} are typed into the code as constants, "
            f"not computed by it, so the printout is no evidence that they are right")


class Judge:
    """
    Tiered verification of agent outputs. One instance shared by the
    orchestrator, called once per agent output (routine check) or once per
    promotion attempt (graduation check).

    llm_call_fn is bound once here, not passed per-call -- the orchestrator
    constructs a single Judge and never touches this again. Injected rather
    than owned outright so judge.py stays decoupled from any specific model
    client (mirrors how semantic_check takes pre-computed embedding vectors
    instead of owning an embedding model -- see semantic_check docstring for
    why: target_embedding and output_embedding must come from the SAME
    embedding model instance for cosine similarity to mean anything, and
    that instance belongs wherever problem_parser's generate_embedding()
    lives, not duplicated here).
    """

    # Legacy deep_critique's prompt ends with VERDICT_PREFILL.
    # Under HIVE_SERVING=v2, deep_critique uses REASONING_PREFILL so the model
    # checks arithmetic and choice consistency BEFORE committing to a verdict
    # token (preventing zero-CoT greedy verdict-first rationalization).
    VERDICT_PREFILL = "VERDICT:"
    REASONING_PREFILL = "REASONING:"

    # P3 (HIVE_SERVING=v2). The legacy criteria asked about engagement,
    # calibration and topic, never whether the answer is right, so the
    # probe-4 judge accepted every wrong REPORT. Correctness comes first.
    V2_CRITERIA = (
        "Judge on correctness first:\n"
        "- is every figure in the OUTPUT right? Each must be given in the subtask "
        "or the request, or follow from those by arithmetic the OUTPUT shows "
        "or a tool printed. Recompute the arithmetic you can see, unless a note below "
        "says code already checked it. A wrong result, or a figure for the wrong "
        "quantity (for example counting only some of the people), is a reject.\n"
        "- does it answer the subtask that was asked, in the form asked, with no part "
        "left out, and does any choice or conclusion match the numbers?\n"
        "- is it on-topic for the subtask, not a tangent or a restatement of the "
        "question?\n"
        # Judge run 1: a right 0.3 was rejected only for "the explanation is
        # missing"; the v2 adapter is trained to give the answer alone.
        "A short OUTPUT that states the right result is complete: do not reject it "
        "for leaving out its working or an explanation.\n"
    )

    # A line the model starts after its ruling that is not critique: an
    # invented few-shot sample ("Example:", "Example 2:") or another
    # VERDICT line. Markdown bullets/emphasis in front are allowed. The
    # colon is required, so reasoning that merely opens with the word
    # ("Example output lacks units") is kept.
    _VERDICT_LINE_RE = re.compile(
        r"^[\s*#>\-_`]*verdict[*_`]*\s*:", re.IGNORECASE
    )
    _RULING_LINE_RE = re.compile(
        r"^[\s*#>\-_`]*verdict[*_`]*\s*:[\s*'\"_`\[\(*]*(?:accept(?:ed)?|reject(?:ed)?)\b",
        re.IGNORECASE,
    )
    _INVENTED_CONTINUATION_RE = re.compile(
        r"^[\s*#>\-_`]*(?:example(?:\s*\d+)?[*_`]*\s*:|verdict[*_`]*\s*:)", re.IGNORECASE
    )
    _FILLER_MARKER_RE = re.compile(
        r"(?:^|[.!?\n]\s*)(?:Let me know|Want help|Thank you very much|"
        r"I'm always looking|You're welcome to|Stay curious|"
        r"Submitting revised|Ready for final review)",
        re.IGNORECASE,
    )

    def __init__(self, llm_call_fn=None):
        self.llm_call_fn = llm_call_fn

    @classmethod
    def _cut_invented_continuation(cls, text: str, reasoning_first: bool = False) -> str:
        """Keep the ruling and its reasoning, up to the first invented
        Example:/VERDICT: line after the ruling. Under reasoning_first (v2),
        Example: inside REASONING before the VERDICT line is preserved, and
        only a line-start VERDICT: on line 0 counts as an already-seen ruling
        (so quoting 'VERDICT: accept' inside line 0 REASONING cannot drop the
        real VERDICT line below)."""
        lines = text.splitlines()
        if not lines:
            return text
        saw_ruling = bool(cls._RULING_LINE_RE.match(lines[0]))
        for i, line in enumerate(lines[1:], start=1):
            if cls._INVENTED_CONTINUATION_RE.match(line):
                if not saw_ruling:
                    if cls._VERDICT_LINE_RE.match(line):
                        saw_ruling = True
                        continue
                    if reasoning_first:
                        continue
                return "\n".join(lines[:i]).rstrip()
        return text

    # ------------------------------------------------------------------
    # Tier 1 -- fast check
    # ------------------------------------------------------------------

    def fast_check(self, output, output_type: str) -> dict:
        """
        Cheap, near-instant validity check. Runs after every tool call / output.

        output_type: "code_result" | "math_result" | "text"

        For code_result / math_result: `output` is expected to be the dict
        already returned by ToolRegistry.execute() (e.g. run_code, verify_math).
        Their "status" field already encodes success/failure -- fast_check
        just reads it rather than re-deriving anything, since re-verification
        would duplicate work ToolRegistry already did.

        For text: presence check only (non-empty, non-None) -- there's
        nothing cheaper to check about free-form text than "did anything
        come back at all".

        Returns {"pass": bool, "error": str | None}
        """
        if output_type in ("code_result", "math_result", "tool_result"):
            if not isinstance(output, dict):
                return {"pass": False, "error": "malformed tool output: expected dict"}

            status = output.get("status")
            if status in ("success", "partial_data"):
                return {"pass": True, "error": None}

            # ToolRegistry already produced a condensed, path-scrubbed verdict
            # (TracebackSummarizer for code_result, SymPy error for math_result).
            # fast_check surfaces it verbatim -- this string is exactly what
            # the ghost extractor wants for "what not to do" context.
            # "message" first: it is the key ToolRegistry's error results
            # actually use (the condensed TracebackSummarizer verdict lives
            # there). Without it every code_result failure collapsed to the
            # contentless "status=error", discarding the one string the ghost
            # extractor and the agent both need.
            error = (
                output.get("message")
                or output.get("data")
                or output.get("error")
                or f"status={status}"
            )
            return {"pass": False, "error": str(error)}

        if output_type == "text":
            if output is None or not isinstance(output, str) or output.strip() == "":
                return {"pass": False, "error": "empty or missing text output"}

            stripped = output.strip()

            # FIX (empty-answer hole): the presence check above only catches
            # a REPORT that is literally empty. It let through the far more
            # common degenerate shape -- a REPORT that trails off into a
            # heading with nothing behind it ("Summary:", "## Final
            # Answer"). Confirmed in a real run: "short" was being treated
            # as "trustworthy" by everything downstream once tier 1 passed
            # it, so one of these worthless REPORTs got promoted with zero
            # actual content. These three checks close that hole without
            # touching legitimate short answers (e.g. a bare "42") --
            # none of them fire on a complete short answer, only on the
            # shapes above.
            if stripped.endswith(":"):
                return {
                    "pass": False,
                    "error": f"REPORT ends on a colon with nothing after it: {stripped!r}",
                }

            lines = [line for line in stripped.splitlines() if line.strip()]
            if len(lines) == 1:
                line0 = lines[0]
                if _HEADING_ONLY_RE.match(line0):
                    return {
                        "pass": False,
                        "error": f"REPORT is a bare heading with no content: {line0!r}",
                    }
                if _BOLD_ONLY_RE.match(line0):
                    inner = line0.strip().strip("*").strip()
                    if inner.endswith(":") or (
                        not re.search(r"\d", inner) and _HEADING_LABELS_RE.match(inner)
                    ):
                        return {
                            "pass": False,
                            "error": f"REPORT is a bare heading with no content: {line0!r}",
                        }

            normalized = stripped.strip(" \t\n.-_*#").lower()
            if not any(ch.isalnum() for ch in stripped) or normalized in _PLACEHOLDER_REPORTS:
                return {
                    "pass": False,
                    "error": f"REPORT has no substantive content: {stripped!r}",
                }

            return {"pass": True, "error": None}

        return {"pass": False, "error": f"unknown output_type: {output_type!r}"}

    # ------------------------------------------------------------------
    # Tier 2 -- semantic check
    # ------------------------------------------------------------------

    def semantic_check(self, output_embedding, target_embedding) -> float:
        """
        Cosine similarity between the agent's output embedding and the
        colony's master target embedding (from problem_parser). Returns the
        raw float score only -- decide() owns all thresholding logic, this
        method has no opinion about what the score means.
        """
        if output_embedding is None or target_embedding is None:
            return 0.0
        a = np.asarray(output_embedding, dtype="float32").ravel()
        b = np.asarray(target_embedding, dtype="float32").ravel()
        if a.shape != b.shape or a.size == 0:
            return 0.0
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return 0.0

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0

        score = float(np.dot(a, b) / (norm_a * norm_b))
        return score if np.isfinite(score) else 0.0

    # ------------------------------------------------------------------
    # Tier 3 -- deep critique
    # ------------------------------------------------------------------

    @staticmethod
    def _figures_checked_note(derivations=None, request_labels=None):
        """PATCH 71. The tier-3 note when every figure checked out: the
        arithmetic code verified, with each operand's request label, and no
        ruling on whether the operands are the right quantities."""
        stated = (f"The request states: {', '.join(request_labels)}. "
                  if request_labels else "")
        if derivations:
            return (f"ARITHMETIC CHECKED BY CODE (the OUTPUT's own equations): "
                    f"{'; '.join(derivations)}. These steps are right; do not "
                    "recompute it. This concerns only that arithmetic; it is not a "
                    "ruling on the OUTPUT. " + stated
                    + "On these steps, reject only if an operand is the wrong "
                    "quantity for the subtask.\n\n")
        # v2: a figure may also be grounded only by the agent's own code output,
        # whose inputs nothing checked -- say so rather than call it checked.
        where = ("in the request, or the printout of code the agent "
                 "ran (its inputs not checked)" if serving.is_v2()
                 else "in the request or the results it builds on")
        return ("FIGURES CHECKED: an automatic check found every figure in the OUTPUT "
                f"{where}. " + stated + "Still reject if a figure stands for "
                "the wrong quantity or the reasoning is wrong.\n\n")

    @staticmethod
    def _is_kv_object(x) -> bool:
        """Duck-type check for kv.Memory / DynamicCache without importing torch or latent.kv."""
        if x is None or isinstance(x, (str, bytes, int, float, bool)):
            return False
        if hasattr(x, "cache") and hasattr(x, "next_pos"):
            return True
        if hasattr(x, "key_cache") and hasattr(x, "value_cache"):
            return True
        if type(x).__name__ in ("Memory", "DynamicCache", "StaticCache", "SlidingWindowCache", "SinkCache"):
            return True
        return False

    @classmethod
    def _assert_text_only_input(cls, *values) -> None:
        """Enforce Judge isolation: never allow KV Memory / cache objects into Judge."""
        for val in values:
            if val is None or isinstance(val, (str, bytes, int, float, bool)):
                continue
            if cls._is_kv_object(val):
                raise TypeError("Judge isolation violation: KV Memory cannot be passed to Judge")
            if isinstance(val, (list, tuple, set)):
                cls._assert_text_only_input(*val)
            elif isinstance(val, dict):
                cls._assert_text_only_input(*val.keys(), *val.values())

    @classmethod
    def _read_critique(cls, completion, v2):
        """(verdict, response) from one critique completion. verdict is
        "accept", "reject", or None when the model never gave a ruling."""
        raw_completion = str(completion or "")
        for _sp in ("<|im_end|>", "<|endoftext|>"):
            raw_completion = raw_completion.replace(_sp, "")
        if "</think>" in raw_completion:
            raw_completion = raw_completion.rsplit("</think>", 1)[1]
        elif "<think>" in raw_completion:
            raw_completion = ""
        raw_completion = raw_completion.lstrip()
        if v2:
            cleaned_completion = re.sub(
                r"^(?:[*_`]*reasoning[*_`]*\s*:\s*)+",
                "",
                raw_completion,
                flags=re.IGNORECASE,
            )
            if cls._RULING_LINE_RE.match(cleaned_completion):
                assembled = cleaned_completion
            else:
                assembled = f"{cls.REASONING_PREFILL} {cleaned_completion}".rstrip()
        else:
            cleaned_completion = re.sub(
                r"^(?:[*_`]*verdict[*_`]*\s*:\s*)+",
                "",
                raw_completion,
                flags=re.IGNORECASE,
            )
            assembled = f"{cls.VERDICT_PREFILL} {cleaned_completion}".rstrip()
        response = cls._cut_invented_continuation(assembled, reasoning_first=v2)

        verdict = None
        matched = False

        if v2:
            verdict_matches = list(re.finditer(
                r"(?:^|\n)[\s*#>\-_`]*verdict[*_`]*\s*:[\s*'\"_`\[\(*]*(accept(?:ed)?|reject(?:ed)?)\b",
                response,
                re.IGNORECASE,
            ))
            if not verdict_matches:
                verdict_matches = list(re.finditer(
                    r"\bverdict[*_`]*\s*:[\s*'\"_`\[\(*]*(accept(?:ed)?|reject(?:ed)?)\b",
                    response,
                    re.IGNORECASE,
                ))
            match = verdict_matches[-1] if verdict_matches else None
            verdict = ("accept" if match.group(1).lower().startswith("accept") else "reject") if match else None
            matched = True

        if not matched:
            match = re.search(
                r"verdict\s*:[\s*'\"_`\[\(*]*(accept(?:ed)?|reject(?:ed)?)\b",
                response,
                re.IGNORECASE,
            )
            if match is None:
                match = re.search(r"\b(accept|reject)\b", response, re.IGNORECASE)
            if match is not None:
                verdict = "accept" if match.group(1).lower().startswith("accept") else "reject"
                matched = True

        if not matched:
            # Allow whitespace between every letter of each word.
            spaced_pattern = r"\b" + r"\s*".join("a c c e p t".split()) + r"\b|\b" + r"\s*".join("r e j e c t".split()) + r"\b"
            match = re.search(spaced_pattern, response, re.IGNORECASE)
            if match is not None:
                cleaned = re.sub(r"\s+", "", match.group(0)).lower()
                if cleaned in ("accept", "reject"):
                    verdict = cleaned
                    matched = True

        return verdict, response

    # A whole reply to _ask_for_ruling: the ruling comes first, alone.
    _RULING_REPLY_RE = re.compile(
        r"^[\s*_`'\"#>\[(-]*(?:verdict[\s*_`]*:)?[\s*_`'\"\[(]*(accept|reject)(?:ed)?\b(?!\s*(?:or\b|/))",
        re.IGNORECASE,
    )
    # A trailing dangling verdict header with no ruling after it ("VERDICT:", "**VERDICT:**", "### VERDICT:", "> VERDICT:", "- **VERDICT**:").
    _DANGLING_VERDICT_RE = re.compile(
        r"(?:(?:\n|^)[\s*#>\-_`]*|[\s*_`]+)\bverdict[\s*_`]*:[\s*_`]*$",
        re.IGNORECASE,
    )

    FINISH_TOKENS = 300     # for the rest of a critique that ran out of tokens
    RULING_TOKENS = 8

    def _finish_critique(self, prompt, critique, capped):
        """J-6. The judge goes on with its own critique: same prompt, its text so
        far, then the rest of it if it ran out of tokens, then the verdict line.
        A new prompt asking for one word does not work: the real model gave no
        ruling to it 15 times of 17. Returns (verdict or None, critique,
        [what it added])."""
        if prompt.endswith(self.REASONING_PREFILL):
            prompt = prompt[:-len(self.REASONING_PREFILL)]
        added = []
        if capped:
            with usage.call("judge"):
                added.append(str(self.llm_call_fn.go_on(prompt, critique, self.FINISH_TOKENS) or ""))
            verdict, critique = self._read_critique(critique + added[-1], True)
            if verdict:
                return verdict, critique, added
        # "VERDICT:" left dangling at the end is written again, once
        critique = self._DANGLING_VERDICT_RE.sub("", critique).rstrip()
        body = (critique[len(self.REASONING_PREFILL):].strip()
                if critique.startswith(self.REASONING_PREFILL) else critique.strip())
        if not body:
            return None, critique, added
        with usage.call("judge"):
            added.append(str(self.llm_call_fn.go_on(
                prompt, f"{critique}\n\n{self.VERDICT_PREFILL}", self.RULING_TOKENS) or ""))
        match = self._RULING_REPLY_RE.match(added[-1])
        ruling = match.group(1).lower() if match else None
        if ruling:
            critique = f"{critique}\n\n{self.VERDICT_PREFILL} {ruling}"
        return ruling, critique, added

    def _ask_for_ruling(self, safe_output, subtask_spec, critique_text):
        """J-6. One short call for the ruling an unfinished critique left out,
        for a model with no go_on (legacy serving). Returns "accept", "reject" or None."""
        prompt = (
            "You are the judge for an AI agent colony. You wrote the critique below but "
            "stopped before giving the verdict.\n\n"
            f"SUBTASK: {subtask_spec}\n\n"
            f"=== BEGIN OUTPUT ===\n{safe_output}\n=== END OUTPUT ===\n\n"
            f"YOUR CRITIQUE:\n{critique_text}\n\n"
            "Give the verdict this critique supports. If it found an error, the verdict is "
            "reject. Write one word, accept or reject, and nothing else.\n"
            + self.VERDICT_PREFILL)
        with usage.call("judge"):
            reply = str(self.llm_call_fn(prompt) or "")
        if "</think>" in reply:
            reply = reply.rsplit("</think>", 1)[1]
        match = self._RULING_REPLY_RE.match(reply)
        return match.group(1).lower() if match else None

    def deep_critique(self, output, subtask_spec, project_goal=None,
                      ungrounded_figures=None, figures_follow=False,
                      derivations_checked=None, request_labels=None,
                      tool_output=None, code_note=None,
                      labelled_estimates=None, built_on=None, tool_code=None,
                      earlier_figures=None) -> dict:
        """
        Full LLM call. Only invoked when an agent is attempting to promote
        its result to its parent -- the most expensive tier, reserved for
        the one moment it actually matters.

        Uses self.llm_call_fn, bound once at Judge construction.

        Looks beyond surface correctness:
            - did the agent engage with the actual problem, or collapse it
              into something simpler?
            - is confidence calibrated -- does certainty match accuracy?
            - is the output actually on-topic relative to the subtask?

        Returns {"verdict": "accept" | "reject" | "unknown", "reasoning": str,
        "critique": the uncut text, "asked_again": bool, "added": what the judge
        wrote when asked again, "capped", "tokens"}.
        "unknown" (J-6): the model gave no ruling, even when asked once more.
        capped/tokens describe the first call; None if the call fn does not say.
        """
        self._assert_text_only_input(
            output, subtask_spec, project_goal,
            ungrounded_figures, derivations_checked, request_labels,
            tool_output, code_note, labelled_estimates, built_on, tool_code,
            earlier_figures,
        )
        if self.llm_call_fn is None:
            raise ValueError("deep_critique requires llm_call_fn to be set at Judge construction")
        # PATCH 62: "a = b - c" entries are derivations, the rest figures.
        figures = [str(f) for f in (ungrounded_figures or [])]
        chained = [f for f in figures if " = " in f]
        loose = [f for f in figures if " = " not in f]
        # PATCH 77: figures the OUTPUT itself marks as estimates.
        estimated = [str(f) for f in (labelled_estimates or [])]

        # FIX (tier-3 scope rewrite): the docstring above has always promised
        # this critique looks at engagement depth, confidence calibration,
        # and on-topic-ness -- but the prompt itself never told the model
        # any of that; it was just "critique this", so the promised scope
        # existed only in the docstring, never in what the model actually
        # saw. Now stated explicitly.
        #
        # Also closes the leak where invented content bled into the
        # reviewed text: the old prompt ended cold on `f"OUTPUT: {output}\n"`
        # with no marker saying the output was finished. A small model reads
        # that as "continue this text", not "now critique it", and would
        # keep extending OUTPUT with its own invented content before ever
        # reaching a verdict -- which then rode into `reasoning` looking
        # like part of the thing being judged. BEGIN/END fencing plus an
        # explicit "this is finished, don't continue it" instruction mirrors
        # the same delimiter fix already used for agent_node.py's
        # [VERDICT FROM REVIEWER]/[END VERDICT] block.
        def _esc_fence(val):
            text = "" if val is None else str(val)
            return re.sub(r"===\s*((?:BEGIN|END)\s+OUTPUT)", r"= = = \1", text, flags=re.IGNORECASE)

        safe_output = _esc_fence(output)
        safe_tool_output = _esc_fence(tool_output) if tool_output is not None and tool_output != "" else ""
        safe_tool_code = _esc_fence(tool_code) if tool_code is not None and tool_code != "" else ""

        v2 = serving.is_v2()
        judge_think = serving.judge_thinking()
        prefill = self.REASONING_PREFILL if v2 else self.VERDICT_PREFILL

        prompt = (
            "You are the judge for an AI agent colony. You will be shown a "
            "subtask and the OUTPUT an agent produced for it, then critique "
            "that output -- and only that output.\n\n"
            + (self.V2_CRITERIA if v2 else
               "Judge specifically on:\n"
               "- did the agent actually engage with the subtask, or quietly "
               "collapse it into something simpler?\n"
               "- is its confidence calibrated -- does how sure it sounds match "
               "how accurate it actually is?\n"
               "- is the output on-topic for the subtask, not a tangent or a "
               "restatement of the question?\n")
            + ("- given the PROJECT GOAL below, is this subtask's output "
               "plausibly a piece of that project? A subtask is meant to be "
               "much narrower than the goal, so narrowness alone is fine -- "
               "flag it only if the output belongs to a different problem "
               "than the one the goal describes.\n" if project_goal else "")
            + "\n"
            + (f"PROJECT GOAL (context for the question above -- the agent "
               f"was NOT asked to do all of this): {project_goal}\n\n"
               if project_goal else "")
            + f"SUBTASK: {subtask_spec}\n\n"
            # J-4: they were headed "already accepted" and counted as a source, so one
            # wrong accept below made every answer built on it right by the rules.
            + ("EARLIER RESULTS THE OUTPUT USES (from other agents; not proven, may be wrong):\n"
               + "".join(f"- {r}\n" for r in built_on)
               + "Matching them does not make the OUTPUT right. It need not repeat their "
               "working, but if the request shows that one is wrong, reject.\n\n"
               if built_on and v2 else "")
            + (f"FIGURES FROM OTHER AGENTS: {', '.join(str(f) for f in earlier_figures)}. "
               "The request does not give them and nothing has proven them. Work each one "
               "out from the request yourself, and reject if yours differs.\n\n"
               if earlier_figures and v2 else "")
            + (f"FIGURES TO CHECK: the OUTPUT states {', '.join(loose)}, which "
               "appear neither in the project request, the subtask, nor "
               + ("earlier " if v2 else "accepted ") +
               "results, and are not simple arithmetic on their figures. Reject if "
               "the output's answer depends on one of these and it does not present "
               "it as an assumption.\n\n" if loose else "")
            + (f"LABELLED ESTIMATES (figures the OUTPUT marks as estimates): "
               f"{', '.join(estimated)}. An estimate is allowed only for a value the "
               "request does not give and does not let you compute; for such a value "
               "it is not fabrication. Reject an estimate of a value the request "
               "states or determines, an implausible one, or one whose totals break "
               "a limit the request states.\n\n" if estimated else "")
            + (f"DERIVATIONS TO CHECK: {'; '.join(chained)}. Each shows one way "
               "the figure follows from the output's own numbers, not necessarily "
               "the output's working. Find where the output gets the figure and "
               "reject if it builds on a number the output itself rejected (for "
               "example the cost of an option it did not choose).\n\n"
               if chained else "")
            + (self._figures_checked_note(derivations_checked, request_labels)
               if derivations_checked or (figures_follow and not figures) else "")
            + (f"CODE THE AGENT RAN PRINTED: {safe_tool_output} (computed; inputs not "
               "checked)\n\n" if safe_tool_output != "" else "")
            + ("THAT CODE:\n" + safe_tool_code + "\nCheck the code's inputs against "
               "the figures the request gives. Reject if one is entered wrongly (for "
               "example 3 where the request says 3/5) or the code computes a different "
               "quantity than the subtask asks for.\n\n"
               if safe_tool_output != "" and safe_tool_code != "" and v2 else "")
            + "=== BEGIN OUTPUT (verbatim, produced by the agent being judged) ===\n"
            f"{safe_output}\n"
            "=== END OUTPUT ===\n\n"
            "The OUTPUT block above is already finished. Do not continue, "
            "extend, or add to it -- everything you write from here on is "
            "your own critique, not a continuation of the agent's answer.\n"
            + (f"A code check found: {str(code_note).rstrip('.')}.\n" if code_note else "")
            + ("First write a brief REASONING (2-4 sentences) checking: (1) every figure and "
               "arithmetic step against the request, (2) whether any choice or conclusion "
               "matches that comparison, and (3) whether every part of the subtask is answered. "
               "If rejecting, state the error in the first sentence.\n"
               "Then end on a new line with exactly one verdict: 'VERDICT: accept' or "
               "'VERDICT: reject'."
               + ("" if judge_think else "\n" + self.REASONING_PREFILL)
               if v2 else
               "Respond with exactly one verdict line: 'VERDICT: accept' or "
               "'VERDICT: reject', followed by a brief reasoning.\n"
               + self.VERDICT_PREFILL)
        )

        with usage.call("judge"):
            completion = self.llm_call_fn(prompt)
        spent = getattr(self.llm_call_fn, "last", None) or {}
        verdict, response = self._read_critique(completion, v2)
        # J-6: a critique with no ruling (cut off before its last line) used to
        # come back as "reject", and nothing said so. Ask once more; if there is
        # still no ruling the verdict is "unknown", never an accept.
        asked_again, added = verdict is None, []
        if asked_again:
            critique_text = response[len(prefill):].strip() if response.startswith(prefill) else response.strip()
            critique_text = self._DANGLING_VERDICT_RE.sub("", critique_text).strip()
            if critique_text and v2 and getattr(self.llm_call_fn, "go_on", None):
                verdict, response, added = self._finish_critique(prompt, response, spent.get("capped"))
            elif critique_text:
                verdict = self._ask_for_ruling(safe_output, subtask_spec, _esc_fence(critique_text))
            elif not getattr(self.llm_call_fn, "greedy", False):
                # nothing written at all: a bare one-word ruling would rest on no check;
                # skip on deterministic greedy calls where repeating the identical prompt
                # can only produce the identical empty output.
                with usage.call("judge"):
                    completion = self.llm_call_fn(prompt)
                retry_spent = getattr(self.llm_call_fn, "last", None) or {}
                if retry_spent:
                    spent = {
                        "tokens": (spent.get("tokens") or 0) + (retry_spent.get("tokens") or 0),
                        "capped": retry_spent.get("capped", spent.get("capped")),
                    }
                verdict, response = self._read_critique(completion, v2)
        full_critique = response

        # FIX: confirmed via testing -- this generate() call has no stop
        # condition tied to the model actually finishing its critique, so a
        # chat-tuned model reliably drifts into conversational filler once
        # the real critique is done ("Let me know what you think!", "Want
        # help designing tests?"). That filler doesn't just look odd in
        # logs -- it was the majority of the text making it into
        # agent_node.fail_reason / ghost records once orchestrator.py
        # started forwarding this reasoning to respawned agents, crowding
        # out the one specific, actionable finding within the respawn's
        # limited prompt budget. Cut at the first sign-off/conversational
        # marker rather than fixing this via a hard length cap alone -- a
        first_break = response.find("\n")
        search_from = first_break if first_break != -1 else len(prefill)
        while True:
            m_fill = self._FILLER_MARKER_RE.search(response, search_from)
            if m_fill is None:
                break
            cut_at = m_fill.start() + (1 if m_fill.group(0)[:1] in ".!?\n" else 0)
            trimmed = response[:cut_at].strip()
            if trimmed == response:
                break
            response = trimmed

        self._last_uncapped_reasoning = response
        response = _dedupe_and_cap(response)

        return {"verdict": verdict or "unknown", "reasoning": response,
                "critique": full_critique, "asked_again": asked_again, "added": added,
                "capped": spent.get("capped"), "tokens": spent.get("tokens")}

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def decide(
        self,
        agent,
        output,
        output_type: str,
        output_embedding=None,
        target_embedding=None,
        needs_deep_check: bool = False,
        goal_embedding=None,
        project_goal=None,
        prior_warnings: int = 0,
        ungrounded_figures=None,
        figures_follow=False,
        derivations_checked=None,
        request_labels=None,
        tool_output=None,
        critique_check=None,
        labelled_estimates=None,
        built_on=None,
        tool_code=None,
        code_note=None,
        earlier_figures=None,
        second_look=False,
    ) -> dict:
        """
        The single entry point the orchestrator calls. Aggregates all three
        tiers into one verdict. `built_on` (v2 only): the earlier results this
        output uses, shown to the critique as unproven; `earlier_figures`: the
        figures it has only from them (J-4).

        PATCH 71. critique_check(reason) -> note or None. A tier-3 reject
        whose ground it finds checkably false is critiqued once more with
        the note shown; that second verdict is final ("arith_recheck").

        J-10. second_look: an earlier REPORT for this task was rejected, so an
        accept must hold twice: the critique is sampled again and a reject then
        stands ("second_look" in the result). A greedy judge would only repeat
        itself, so it is not asked. No ruling the second time, or a reject on a
        ground code finds false ("unfounded"), leaves the accept.

        agent: the AgentNode being judged. Must expose `warning_count`
               (int) and `fail_reason` (str) -- decide() mutates both as a
               side effect of a warn verdict.

        Returns {"verdict": "pass" | "warn" | "execute" | "promote",
                 "reason": str, "tier": int}
        Tier 3 adds "no_verdict" (True: "execute" only because the critique
        gave no ruling) and "critiques" (each deep_critique result, in full).

        FIX (confirmed via code audit): added "tier" -- which of the three
        checks actually produced this verdict. Without it, a caller sees
        "execute" and has no way to tell tier 1 (near-free), tier 2
        (near-free), and tier 3 (deep_critique -- a full separate LLM call
        via self.llm_call_fn, run completely outside any Agent's own
        think()/decide() loop) apart. That distinction matters because tier
        3's real compute cost was going completely untracked by the
        colony's energy budget -- orchestrator.py's per-tick debit only
        measures growth in a live Agent's own thought_process, which
        deep_critique never touches. "tier" lets the orchestrator debit
        specifically for tier-3 calls (see orchestrator.py's
        handle_completion) without needing to guess from "verdict" alone
        whether the expensive path actually ran.
        """
        # ---------------- Tier 1 ----------------
        self._assert_text_only_input(
            output, project_goal,
            ungrounded_figures, derivations_checked, request_labels,
            tool_output, labelled_estimates, built_on, tool_code, code_note,
            earlier_figures,
        )
        fast_result = self.fast_check(output, output_type)
        if not fast_result["pass"]:
            return {"verdict": "execute", "reason": fast_result["error"], "tier": 1}

        # ---------------- Tier 2 ----------------
        # FIX (confirmed via code audit): the strike-limit check previously
        # ran unconditionally here, BEFORE checking whether embeddings were
        # even supplied for this call. That meant an agent already at
        # MAX_WARNINGS got force-executed even on a round where tier 2 was
        # deliberately skipped (e.g. orchestrator.py's short-answer bypass
        # for a terse, factual result too short for goal-similarity
        # comparison to mean anything) -- punishing the agent for past
        # drift with zero new evidence that THIS answer drifted at all.
        # The strike system's whole point is "stop trusting the similarity
        # score once someone's drifted three times" -- that only makes
        # sense as a modifier ON a similarity check, not as a blanket
        # override that also fires when no similarity check is happening
        # this round. Moved inside the `else` branch so it only applies
        # when tier 2 is actually about to run.
        # N2a: a decomposer's output is a plan (a SPAWN batch / DIE reason),
        # not an attempt at the goal itself -- it is not supposed to
        # resemble the target text, and no SEMANTIC_WARN/EXECUTE threshold
        # is meaningful against it. Exempting by role, ahead of the
        # embedding-presence check below, so this holds even on a call that
        # happens to have both embeddings available.
        # PATCH 8 (measure-only, like PATCH 7). A second, project-level score
        # for the same output: cosine against the colony goal. NOTHING is
        # gated on it this round -- it only annotates a tier-2 verdict that
        # the task-level score already produced, so a WARN now tells the
        # agent (and the log) whether it drifted from its own task, from the
        # project, or from both. Thresholding waits for the spawn-time
        # distribution PATCH 7 is collecting; picking a cutoff now would
        # re-create exactly the N2b failure the own-task target was
        # introduced to fix, where deep subtasks were executed for not
        # resembling the whole project.
        goal_similarity = None
        if output_embedding is not None and goal_embedding is not None:
            g_arr = np.asarray(goal_embedding, dtype="float32").ravel()
            if np.all(np.isfinite(g_arr)) and np.linalg.norm(g_arr) > 0:
                goal_similarity = self.semantic_check(output_embedding, goal_embedding)
        goal_note = (f" [project-goal similarity={goal_similarity:.3f}, "
                     f"not gated]" if goal_similarity is not None else "")

        escalated = False
        floor_escalated = False   # PATCH 79
        if str(getattr(agent, "role", "")).lower() == "decomposer":
            similarity = None
        elif output_embedding is None or target_embedding is None:
            # No embeddings supplied (e.g. Phase 1 text-only agent with no
            # embedding pipeline wired up yet, or a short/terse result
            # deliberately exempted from tier 2 -- see orchestrator.py's
            # SHORT_ANSWER_WORD_THRESHOLD) -- skip tier 2 entirely rather
            # than fabricate a score. Falls through to tier 3 gate below.
            similarity = None
        else:
            if agent.warning_count >= MAX_WARNINGS:
                return {
                    "verdict": "execute",
                    "reason": f"strike limit reached ({agent.warning_count} warnings)",
                    "tier": 2,
                }

            similarity = self.semantic_check(output_embedding, target_embedding)

            # PATCH 79. A short answer under the drift floor goes to the deep
            # critique instead of being killed on a topic score. Gate runs on
            # 2026-12-16 executed answer-shaped REPORTs of 14-17 words ("The
            # smallest N is 12: for G=12 and N=12, all three constraints are
            # satisfied.") at 0.26-0.29, and the L4 run rejected a right "C"
            # four times at 0.05-0.19 -- the same task respawned 24 times. A
            # cosine against the task text says nothing about whether a short
            # answer is right; the critique can. Long off-topic output still
            # meets the floor below.
            if (similarity <= SEMANTIC_EXECUTE_THRESHOLD and needs_deep_check
                    and len(str(output).split()) <= DRIFT_FLOOR_SHORT_WORDS):
                escalated = floor_escalated = True
            elif similarity <= SEMANTIC_EXECUTE_THRESHOLD:
                return {
                    "verdict": "execute",
                    "reason": (f"semantic drift too severe "
                               f"(similarity={similarity:.3f}){goal_note}"),
                    "tier": 2,
                }

            # PATCH 41. One WARN per task, then the deep critique decides.
            # Runs 17 and 18 warned on-topic prose answers at 0.35-0.58 again
            # and again (19 WARNs, 5 agents cycled out, one task abandoned at
            # 118 energy in run 18) -- a topic score cannot tell a revised
            # answer from a reworded one. prior_warnings carries WARNs earlier
            # attempts on the same task drew, so a respawn does not restart
            # the loop. Only a call that may run tier 3 escalates; the
            # SEMANTIC_EXECUTE_THRESHOLD floor above still applies first.
            if escalated:
                pass   # PATCH 79 already sent it to the critique
            elif (similarity <= SEMANTIC_WARN_THRESHOLD and needs_deep_check
                    and agent.warning_count + max(0, prior_warnings)
                    >= WARN_ESCALATE_AFTER):
                escalated = True
            elif similarity <= SEMANTIC_WARN_THRESHOLD:
                agent.warning_count += 1
                # N2b: target_embedding is now this agent's OWN task (its
                # subtask's description embedding, or the colony goal only
                # for the root) -- never mention "the colony goal" here
                # unconditionally, since for a non-root agent that's not
                # what similarity was actually measured against, and
                # agent.task already names whatever it really was.
                correction = (
                    f"WARNING: Your last output had low semantic similarity "
                    f"to your assigned task (similarity={similarity:.3f}). You "
                    f"are drifting from it. Refocus on: "
                    f"{getattr(agent, 'task', '<task unavailable>')}"
                    f"{goal_note}"
                )
                agent.fail_reason = correction
                return {"verdict": "warn", "reason": correction, "tier": 2}

        # tier 2 passed cleanly (or was skipped) -> agent continues normally
        # unless this call needs the deep tier-3 critique

        # ---------------- Tier 3 ----------------
        if not needs_deep_check:
            return {
                "verdict": "pass",
                "reason": "tier 1/2 clear, deep check not required",
                "tier": 1 if similarity is None else 2,
            }

        figures = list(ungrounded_figures or [])
        optional = {"ungrounded_figures": figures, "figures_follow": figures_follow,
                    "derivations_checked": derivations_checked,
                    "request_labels": request_labels, "tool_output": tool_output,
                    "labelled_estimates": list(labelled_estimates or []),
                    "built_on": list(built_on or []), "tool_code": tool_code,
                    "code_note": code_note, "earlier_figures": list(earlier_figures or [])}
        optional = {k: v for k, v in optional.items()
                    if v is not None and v != [] and v != "" and v is not False}
        self._last_uncapped_reasoning = None
        critique = self.deep_critique(output, getattr(agent, "task", None),
                                      project_goal=project_goal, **optional)
        critiques = [critique]
        last_kwargs = optional
        # PATCH 71. One re-critique, never on an accept; code never rules.
        recheck = None
        if critique["verdict"] == "reject" and critique_check is not None:
            uncapped = getattr(self, "_last_uncapped_reasoning", None) or critique["reasoning"]
            try:
                note = critique_check(uncapped)
            except Exception as exc:
                print(f"[Judge] WARNING: critique_check failed: {exc}")
                note = None  # a failed check is no finding
            if note:
                first_reason = critique["reasoning"]
                recheck_kwargs = dict(optional)
                existing_note = recheck_kwargs.pop("code_note", None)
                combined_note = f"{existing_note}; {note}" if existing_note else note
                last_kwargs = dict(recheck_kwargs, code_note=combined_note)
                critique = self.deep_critique(output, getattr(agent, "task", None),
                                              project_goal=project_goal, **last_kwargs)
                critiques.append(critique)
                recheck = {"note": note, "verdict": critique["verdict"],
                           "first_reason_chars": len(str(first_reason or ""))}
        second = None
        if (second_look and critique["verdict"] == "accept"
                and not getattr(self.llm_call_fn, "greedy", False)):
            uncapped = self._last_uncapped_reasoning
            again = self.deep_critique(output, getattr(agent, "task", None),
                                       project_goal=project_goal, **last_kwargs)
            critiques.append(again)
            second = again["verdict"]
            if second == "reject" and critique_check is not None:
                # PATCH 71's rule here too: a reject whose ground code finds false does not count.
                try:
                    if critique_check(self._last_uncapped_reasoning or again["reasoning"]):
                        second = "unfounded"
                except Exception as exc:
                    print(f"[Judge] WARNING: critique_check failed: {exc}")
            if second == "reject":
                critique = again
            else:
                self._last_uncapped_reasoning = uncapped
        # Only an explicit accept promotes. "unknown" stops the REPORT too, but
        # carries no_verdict so nobody records it as a reject (J-6).
        out = {"verdict": "promote" if critique["verdict"] == "accept" else "execute",
               "no_verdict": critique["verdict"] not in ("accept", "reject"),
               "critiques": critiques,
               "reason": critique["reasoning"], "tier": 3,
               # J-15: uncut, because the complaint can come after the 500-character cap
               "full_reason": getattr(self, "_last_uncapped_reasoning", None) or critique["reasoning"],
               "escalated": escalated, "floor_escalated": floor_escalated,
               "similarity": similarity,
               "ungrounded_figures": figures,
               "labelled_estimates": list(labelled_estimates or [])}
        if recheck:
            out["arith_recheck"] = recheck
        if second:
            out["second_look"] = second
        return out