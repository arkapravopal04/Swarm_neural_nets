'''
the actual agent sits here
the agent can
think(): runs latent forward passes, updates hidden state, returns nothing
decide(): decodes once, returns one action token
execute(): reads the action, calls the right method


role_caps = {
    "decomposer": 512, # root agent thinks longer
    "executor": 256, # workers think less
    "verifier": 128, # verifier just checks
} - maybe double them
'''


from event_queue import Event, Messenger
from colony_state import AgentNode
from tools import ToolRegistry, check_script
from text_utils import (
    dedupe_and_cap as _dedupe_repeated_sentences,
    looks_degenerate,
    normalize_identifier,
    record_decision_text,
    sanitize_thought_text,
    strip_special_tokens,
    strip_scaffolding_lines,
    trim_closer_tail,
    without_decision_records,
)
# PATCH 51 (review): the residue rule shared with is_exemplar_echo.
from text_utils import EXEMPLAR_ONLY_MAX_EXTRA_WORDS, normalize_words
import serving
import usage
import latent_bridge
import torch
from transformers import StoppingCriteria, StoppingCriteriaList
import ast
import os
import re
import json
from collections import deque


# ---------------------------------------------------------------------------
# ACTION: line parsing -- one definition, used by BOTH the streaming stop
# criterion and decide()'s own post-hoc read, which are required to agree.
#
# FIX (label-parsed-as-action): the old pattern was r"ACTION:\s*([A-Za-z]+)",
# which captures whatever word follows the FIRST colon. When the model emits
# the label twice -- "ACTION: ACTION: SPAWN", a common restatement of the
# format block -- that word is "ACTION" itself. "ACTION" is not in
# action_tokens and is too far from any of them to fuzzy-match, so a
# perfectly readable SPAWN was thrown away and downgraded to a wasted THINK
# cycle (three of them on the root, before any work started, in one run).
# Any run of repeated ACTION:/PAYLOAD: labels is now skipped, so the
# captured group is the token AFTER the label rather than the label itself.
#
# Anchored to the start of a line (after optional markdown decoration such
# as "**" or "- "). Unanchored, the label matched anywhere -- including
# inside a PAYLOAD -- and once decide() started taking the LAST block,
# prose like "PAYLOAD: The recommended action: DIE if pressure > 5 bar."
# was parsed as ACTION: DIE. A real label always opens its own line.
#
# PATCH 48 (review): markdown emphasis around the colon is tolerated --
# "**ACTION:** REPORT" and "**ACTION**: REPORT" used to match nothing (the
# "**" after the colon is not a letter), so a bold-labelled answer fell
# through to the no-ACTION path. A backtick may open the line too
# ("`ACTION:` REPORT").
_ACTION_LINE_RE = re.compile(
    r"^[ \t>*_#`-]*ACTION[*_`]*\s*:[*_`\s]*"
    r"(?:(?:ACTION|PAYLOAD)\b[*_`]*\s*:?[*_`\s]*)*([A-Za-z]+)",
    re.IGNORECASE | re.MULTILINE,
)
_ACTION_TOKENS = ("THINK", "SPAWN", "TOOL", "REPORT", "DIE")
# A bare keyword opening a line, no "ACTION:" label.
_BARE_ACTION_RE = re.compile(
    r"^[ \t]*(THINK|SPAWN|TOOL|REPORT|DIE)\b", re.IGNORECASE | re.MULTILINE
)
# PATCH 48 (review): "**PAYLOAD:** x" / "**PAYLOAD**: x" -- emphasis that
# sits right against the label (and is followed by whitespace) is not part
# of the payload. Emphasis that opens the payload itself ("*Option B* is
# best", "`x = 3`", "* item") is kept.
_PAYLOAD_RE = re.compile(
    r"^[ \t>*_#`-]*PAYLOAD[*_`]*\s*:(?:[*_`]+(?=\s))?\s*(.*)",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)
_PAYLOAD_LABEL_RE = re.compile(
    r"^[ \t>*_#`-]*PAYLOAD[*_`]*\s*:", re.IGNORECASE | re.MULTILINE
)
_SAME_LINE_PAYLOAD_RE = re.compile(
    r"[*_`]*[ \t]+PAYLOAD[*_`]*\s*:(?:[*_`]+(?=\s))?\s*(.*)",
    re.DOTALL | re.IGNORECASE,
)
# PATCH 47. Where a plain-text payload ends if the model opened another
# block after it: a line starting with an uppercase "ACTION:" label, or a
# bare "ACTION" at the very end. The colon is required otherwise, so prose
# headings such as "ACTION ITEMS:" or "ACTION PLAN:" stay in the payload.
# PATCH 47 (review): emphasis between ACTION and the colon ("**ACTION**:")
# still ends a block.
_NEXT_ACTION_LINE_RE = re.compile(r"\n[ \t>*_#`-]*ACTION[*_`]*[ \t]*(?::|\s*$)")


def _last_action_match(text):
    """
    The action block decide() acts on: the LAST one in the generation, not
    the first.

    A model that drafts a block and then corrects itself ("ACTION: REPORT
    ... wait, this needs splitting ... ACTION: SPAWN") means the later
    block; first-match acted on the abandoned draft.

    Labelled lines win over bare keywords. A label only counts at the start
    of a line (see _ACTION_LINE_RE), so payload prose ("the recommended
    action: DIE if ...") is never a candidate. Among labelled lines, the
    last one whose token is a real action is preferred -- only if no
    labelled token is a real action does the last labelled match stand
    (decide() then fuzzy-matches or THINKs it).

    Bare-keyword fallback: the last line opening with an UPPERCASE keyword,
    or the text's own leading word in any case (the pre-existing recovery
    for "Spawn\\n{...}"). Mid-text lines need uppercase because "Think
    about..." / "Report the..." open ordinary prose lines constantly.
    """
    labelled = list(_ACTION_LINE_RE.finditer(text))
    if labelled:
        real = [m for m in labelled if m.group(1).strip().upper() in _ACTION_TOKENS]
        return (real or labelled)[-1]
    bare = [
        m for m in _BARE_ACTION_RE.finditer(text)
        if m.group(1).isupper() or not text[:m.start(1)].strip()
    ]
    return bare[-1] if bare else None


def role_may_use_tools(role):
    """Single source of truth for TOOL access by role: the prompt menu
    (Agent._role_may_tool) and the orchestrator's enforcement both read it."""
    return role != "decomposer"


# D4 (TRAINING_SPEC.md §6.3): deeper decomposition. A decomposer at
# generation <= MAX_DECOMPOSER_GENERATION may give a child the role
# "decomposer" (root 0 -> decomposer 1 -> decomposer 2 -> executors 3); a
# deeper one spawns executors only. Before D4 only the root could.
MAX_DECOMPOSER_GENERATION = 1
# No agent is created deeper than this. A TASK TOO LARGE conversion turns an
# executor at generation g into a decomposer at g whose children sit at g + 1,
# so it is offered (prompt) and allowed (orchestrator) only while
# g + 1 <= MAX_AGENT_GENERATION. Before D4 conversions could nest without end.
MAX_AGENT_GENERATION = 3


def may_spawn_decomposers(generation):
    """Single source of truth for D4, read by the decomposer prompt rule and
    Orchestrator._enforce_child_role so the two cannot disagree."""
    return generation <= MAX_DECOMPOSER_GENERATION


def may_convert_to_decomposer(generation):
    """Whether an executor at `generation` may DIE with TASK TOO LARGE and be
    re-planned as a decomposer (its children would sit one level deeper)."""
    return generation + 1 <= MAX_AGENT_GENERATION


# Per-role ceiling on think()'s generation, module level for the same reason
# role_may_use_tools is: more than one place reads it. Changing it changes what
# an attempt costs, so the orchestrator's RESERVE_* figures need re-fitting
# (sims/reservation_formula/fit_quantiles.py) when it moves.
THINK_TOKEN_CAPS = {"decomposer": 64, "executor": 128, "verifier": 64}
DEFAULT_THINK_TOKEN_CAP = 128


def think_token_cap(role):
    return THINK_TOKEN_CAPS.get(role, DEFAULT_THINK_TOKEN_CAP)


def agent_cycle_tokens(role):
    """Tokens one think() + REPORT decide() cycle can generate for this role:
    think() has no EOS check, so it always runs its whole cap (see
    Agent._get_role_cap), and a REPORT is stopped at REPORT_MAX_NEW_TOKENS.
    NOT a bound on every cycle: THINK/DIE/SPAWN decisions run to decide()'s
    400-token max_new_tokens, so the orchestrator's energy ceiling is fitted
    from measured spend rather than derived from this."""
    return think_token_cap(role) + _ActionPayloadStop.REPORT_MAX_NEW_TOKENS


def _payload_match_for(text, action_match):
    """PAYLOAD: belonging to action_match -- checking same-line PAYLOAD first so a
    later prose 'Payload:' line cannot steal an inline ACTION: ... PAYLOAD: ... block."""
    if action_match is not None:
        same = _SAME_LINE_PAYLOAD_RE.match(text, action_match.end())
        if same is not None:
            return same
        return _PAYLOAD_RE.search(text, action_match.end())
    last = None
    for last in _PAYLOAD_LABEL_RE.finditer(text):
        pass
    return _PAYLOAD_RE.search(text, last.start()) if last else None


# ---------------------------------------------------------------------------
# Every task string that appears inside a SPAWN example in the prompt below.
#
# These exist in ONE place and are interpolated into the examples rather
# than written out inline, because orchestrator.handle_spawn rejects any
# spawned subtask whose description near-matches one of them. Three separate
# attempts to fix this by rewording the prompt have failed: a decomposer
# under load copies the example's task text verbatim into its own SPAWN
# payload, and the colony then spends real agents on a subtask that belongs
# to the EXAMPLE's problem rather than its own. The guard is in code now, and
# a guard that can drift out of sync with the prompt it guards is worse than
# no guard -- so the prompt reads its strings from here too.
#
# Deliberately domain-free placeholders, not realistic tasks. The previous
# exemplars (a newsletter template, a turbine blade's material/coating,
# coolant channel geometry) were concrete enough to be lifted into a real
# plan, and concrete enough to drag an unrelated colony's vocabulary toward
# that domain even when not copied verbatim. A placeholder only teaches the
# SHAPE of a batch; copied literally it is unmistakable, and the guard
# rejects it.
#
# Add a task string to a prompt example ONLY by adding it here.
_EX_ONE_PIECE = "<one focused piece of YOUR task>"
_EX_PART_A = "<independent part A of YOUR task>"
_EX_PART_B = "<independent part B of YOUR task>"
_EX_NEEDS_A = "<step that needs the result of part A>"
_EX_FINAL_ABC = "<final step that needs the results of parts A, B and C>"

EXEMPLAR_SUBTASK_DESCRIPTIONS = (
    _EX_ONE_PIECE,
    _EX_PART_A,
    _EX_PART_B,
    _EX_NEEDS_A,
    _EX_FINAL_ABC,
)

# The prompt's one worked REPORT (see _get_format_example). Domain-free on
# purpose, which also means a copy of it is never an answer to anything: run
# 3 got it back as REPORT content three times, once as a whole REPORT
# (agent_8d992982). Defined here, like the SPAWN placeholders, so the echo
# checks read the exact string the prompt prints.
_EX_WORKED_REPORT = ("Both options meet every constraint, and the second costs "
                     "less, so choose the second.")
EXEMPLAR_REPORT_TEXTS = (_EX_WORKED_REPORT,)


def _exemplar_pattern(example):
    """PATCH 51 (review). A copy of `example` as a REPORT may carry it:
    any case, any whitespace between its words, its final punctuation
    optional, on word boundaries ("...the secondary school" is not a copy),
    and wrapped in a MATCHING pair of quotes or none -- a lone quote mark
    next to it belongs to the agent's own text ('"Plan B"', "'A'")."""
    body = example.rstrip(".!?")
    words = r"\s+".join(re.escape(w) for w in body.split())
    core = r"(?<!\w)" + words + r"(?!\w)[.!?]?"
    quoted = [r'"\s*' + core + r'\s*"', r"'\s*" + core + r"\s*'",
              "\u201c\\s*" + core + "\\s*\u201d", "\u2018\\s*" + core + "\\s*\u2019"]
    return re.compile("(?:" + "|".join(quoted + [core]) + ")", re.IGNORECASE)


def _is_example_fragment(text, example):
    """PATCH 51 (review). True when `text`, word-normalized, is a run of
    consecutive words from `example` -- the cut-off tail of a looped copy."""
    left = normalize_words(text).split()
    words = normalize_words(example).split()
    if not left or len(left) > len(words):
        return False
    return any(words[i:i + len(left)] == left for i in range(len(words) - len(left) + 1))


_EXEMPLAR_REPORT_PATTERNS = tuple(_exemplar_pattern(ex) for ex in EXEMPLAR_REPORT_TEXTS)

# PATCH 11. What decide() substitutes when generation came back empty and no
# action could be recovered from it. Hoisted out of decide()'s body into a
# module constant so orchestrator.handle_completion can identity-compare
# against the exact string rather than pattern-match it.
#
# It is not a REPORT and must never be treated as one. In run 4 it reached
# tier 3 and cost 5 energy: judge.fast_check clears it on every gate (not
# empty, no trailing colon, not a heading, 52 alphanumeric characters), and
# _PLACEHOLDER_REPORTS misses it because that lookup strips " \t\n.-_*#" --
# not the square brackets this string is wrapped in.
EMPTY_DECISION_PLACEHOLDER = "[No content generated -- decide() produced an empty response.]"

# Every piece of example CONTENT the prompt shows: what degeneracy_cut's
# exemplar pass cuts at. The whole-REPORT reject in
# orchestrator.handle_completion matches EXEMPLAR_REPORT_TEXTS only, and
# copied SPAWN descriptions are still judged against
# EXEMPLAR_SUBTASK_DESCRIPTIONS alone (orchestrator._matching_exemplar).
PROMPT_EXEMPLARS = EXEMPLAR_SUBTASK_DESCRIPTIONS + EXEMPLAR_REPORT_TEXTS


class _ActionPayloadStop(StoppingCriteria):
    """
    N3: real early-stop for decide()'s generation, checked every step.

    Without this, decide() always burns its full max_new_tokens budget --
    confirmed via real decide() calls discarding ~1000-1300 trailing chars
    (roughly two-thirds of the 400-token budget) every single time, all of
    it generated then thrown away by the post-hoc extraction below ("N3-lite":
    _extract_first_balanced_object trims the wasted tail AFTER the fact,
    it never stops generation from producing that tail in the first place).
    This stops the model the moment its own output already contains a
    complete ACTION:/PAYLOAD: block, so the wasted tokens are never
    generated at all.

    Only decodes the NEWLY generated suffix (input_ids sliced at
    prompt_len) each step -- decoding the whole sequence repeatedly would
    re-scan the entire prompt (which can itself contain "ACTION:"/
    "PAYLOAD:" as instructional text) on every one of the ~400 steps.
    """

    # Per-action budget for a REPORT. Everything else in this class waits
    # for a STRUCTURAL closer -- a balanced "}" for SPAWN/TOOL, a blank
    # line for the rest -- but a free-text REPORT has no closing token at
    # all, so when the model does not happen to emit a blank line the
    # criterion never fires and generation runs to the full 400. That is
    # the common case, not the edge case: a colony whose subtasks are
    # "list the waste types" does not need 400 tokens to answer one, and
    # the surplus is where the restatement-and-rambling that gets the
    # REPORT rejected comes from.
    #
    # Raised from 80 (roughly 60 words). 80 was chosen as the length these
    # answers want to BE, which is the right target only if the answer
    # starts at token 1 -- and it did not: a preamble sentence ("The
    # icebreaker activity prompt and timing guide are structured as
    # follows:") consumed the entire allowance on its own, and the cap then
    # fired before a single word of the actual answer was generated. The
    # prompt now tells REPORT to lead with the answer, and the budget is
    # wide enough to survive a preamble when it appears anyway.
    #
    # The cap still fires mid-sentence -- a free-text REPORT has no closing
    # token to wait for -- so the resulting stump is walked back to the last
    # complete sentence by text_utils.drop_incomplete_tail before the judge
    # reads it. The budget is a ceiling on generation, not on what is kept.
    #
    # Raised from 200. The model writes one token per digit, so a report full
    # of sums was cut at 350-470 characters: a worker lost its remaining budget
    # and a root lost two of its four parts, and both were accepted. A finished
    # REPORT still ends on its own; just under decide()'s own 400.
    REPORT_MAX_NEW_TOKENS = 380

    # PATCH 47. A trailing line that opens a new "ACTION:" label (no action
    # word yet). Case-sensitive, and the colon is required: prose "action"
    # and headings such as "ACTION ITEMS" / "ACTION PLAN" / "ACTIONS TAKEN"
    # inside a payload are not a new block.
    # PATCH 47 (review): "**ACTION**:" and "**ACTION:**" too -- emphasis
    # before or after the colon.
    _TRAILING_ACTION_STUB_RE = re.compile(r"\n[ \t>*_#`-]*ACTION[*_`]*[ \t]*:[*_` \t]*$")

    def __init__(self, tokenizer, prompt_len, extract_balanced_object, min_new_tokens=6,
                 report_max_new_tokens=None, role=None):
        self.tokenizer = tokenizer
        # PATCH 47: a decomposer's REPORT (the roll-up) ends on the cap or
        # EOS only, never on a blank line.
        self.role = role
        self.prompt_len = prompt_len
        self.extract_balanced_object = extract_balanced_object
        self.min_new_tokens = min_new_tokens
        self.report_max_new_tokens = (
            self.REPORT_MAX_NEW_TOKENS if report_max_new_tokens is None
            else report_max_new_tokens
        )

    def _parsed_action(self, text):
        """The action decide() would parse out of this partial generation.

        Mirrors decide()'s own two-step read: a labelled "ACTION: X" line
        first, and failing that a bare leading keyword -- decide()
        recovers from a missing label that way, so the budget below has
        to recognize the same generations decide() will.
        """
        match = _last_action_match(text)
        return match.group(1).strip().upper() if match else None

    def should_stop_ids(self, new_ids):
        if len(new_ids) < self.min_new_tokens:
            return False

        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        action = self._parsed_action(text)
        if action is None:
            return False

        # REPORT's own budget, checked before the structural tests below:
        # those can only ever fire on a blank line for this action, and
        # waiting for one is exactly what burns the other 320 tokens.
        if action == "REPORT" and len(new_ids) >= self.report_max_new_tokens:
            return True

        action_match = _last_action_match(text)
        if action_match is None or action_match.re is not _ACTION_LINE_RE:
            return False
        # The payload of the LAST block, same as decide() reads -- a
        # complete earlier block no longer ends generation on its own if
        # the model has already opened a newer one.
        payload_match = _payload_match_for(text, action_match)
        if not payload_match:
            return False
        payload_raw = payload_match.group(1).strip()
        if not payload_raw:
            return False

        json_candidate = Agent._strip_leading_json_fence(payload_raw)
        if json_candidate.startswith("{"):
            # JSON-shaped payload (SPAWN/TOOL) -- only complete once the
            # object actually balances; mirrors decide()'s own parser so
            # this never stops mid-object.
            return self.extract_balanced_object(json_candidate) is not None

        # Plain-text payload (REPORT/THINK/DIE) -- no structural closer to
        # wait for, so a blank line after real content is treated as "the
        # model considers this done" (matches how format_example_str's own
        # examples are paragraph-separated).
        #
        # PATCH 47. The model has started a SECOND block ("...\n\nACTION:")
        # after a complete plain-text one: stop now. A bare "ACTION:" stub
        # has no action word, so it does not match _ACTION_LINE_RE and
        # action_match is still the complete earlier block; decide() cuts
        # the stub off. Plain-text payloads only -- a JSON payload is
        # governed by extract_balanced_object above.
        stub = self._TRAILING_ACTION_STUB_RE.search(text)
        if stub is not None:
            before_stub = text[payload_match.start(1):stub.start()].strip()
            if before_stub:
                return True

        # PATCH 47. Not for a REPORT that is plainly unfinished: a lead-in
        # ("Here are the results:" + blank line) or a last line with no
        # sentence end yet. A decomposer's roll-up runs to the REPORT cap or
        # EOS -- it is several paragraphs by design. THINK and DIE keep the
        # blank-line stop unchanged.
        if action == "REPORT":
            if self.role == "decomposer":
                return False
            lines = [ln.strip() for ln in payload_raw.splitlines() if ln.strip()]
            last_line = lines[-1] if lines else ""
            if last_line.endswith(":"):
                return False
            check_line = re.sub(r"^\s*\d+\.\s+", "", last_line)
            check_line = re.sub(
                r"\b(?:Rs|Dr|Mr|Mrs|Ms|Prof|No|Fig|Eq|vs|etc|e\.g|i\.e)\.",
                "",
                check_line,
                flags=re.IGNORECASE,
            )
            if not re.search(r"(?:\d\.\d+|[.!?][\"'\)\]*_`]*)$", check_line.rstrip()):
                return False
        return text.endswith("\n\n")

    def __call__(self, input_ids, scores, **kwargs):
        return self.should_stop_ids(input_ids[0][self.prompt_len:])


class Agent:
    # think()'s sampling profile. think() ran pure-greedy argmax while
    # decide() sampled on retry, which made think() -- the loop that
    # generates 256 tokens per cycle and feeds every one of them into
    # thought_process -- the one place with no escape from a locked-in
    # trajectory. Greedy decoding there is what produces the 256-token
    # repetition loops and the verbatim regurgitation of the prompt's own
    # context back into the agent's reasoning.
    THINK_TEMPERATURE = 0.7
    THINK_TOP_P = 0.9

    # Ported from decide()'s generate() call, where it has been carrying
    # repetition control on its own since no_repeat_ngram_size was
    # reverted. think() got the sampling half of that profile
    # (temperature/top_p above) but not the anti-repetition half, which is
    # the gap that let a room-booking THINK cycle emit the same sentence
    # eight times verbatim at temperature 0.7 -- sampling alone does not
    # break a loop once the model has locked onto a clause, it just picks
    # the same high-probability continuation again from a slightly wider
    # set. Same value as decide() so the two paths degrade identically.
    THINK_REPETITION_PENALTY = 1.15

    # How far back the penalty looks. model.generate() penalizes against
    # the entire context; here the context is a KV cache that survives
    # across cycles and can reach MAX_TOTAL_THINK_TOKENS, and penalizing
    # every token an agent has ever produced would tax the task's own
    # vocabulary (the words it legitimately needs to repeat) as hard as
    # the loop. A sliding window penalizes the loop -- which is local by
    # construction -- and leaves long-range reuse alone. Prompt tokens are
    # deliberately excluded for the same reason.
    THINK_REPETITION_WINDOW = 256

    # Degeneracy check cadence for think()'s early stop. _looks_degenerate
    # re-splits the whole chunk on sentence boundaries, so it is not worth
    # running per-token; every 16 tokens bounds the wasted generation at
    # 15 tokens past the repeat while keeping the regex work off the hot
    # path. The minimum exists because two sentences have to EXIST before
    # one can repeat.
    THINK_DEGEN_CHECK_EVERY = 16
    THINK_DEGEN_MIN_TOKENS = 48

    MAX_TOTAL_THINK_TOKENS = 4096
    # PATCH 46. Was 1: think() returned "THINK" on an agent's first cycle, so
    # the first run() skipped decide() and spent a whole tick (one extra
    # think generation, ~2-5 energy, counted toward MAX_NON_TERMINAL_CYCLES)
    # before the agent could act. At 0 think() always returns FORCE_DECIDE,
    # so every run() is think -> decide.
    THINK_CYCLES_BEFORE_DECIDE = 0

    # Hard ceiling on run() cycles that end without finishing or handing off.
    # Every run() spends a full think() generation AND a decide() generation
    # (PATCH 46: the first one included), so an agent whose decide() keeps answering THINK
    # never ends -- one executor looped THINK seven-plus times without a
    # REPORT or DIE and was most of that run's think_tick spend on its own.
    # MAX_TOTAL_THINK_TOKENS does not catch it: it only stops think() from
    # generating, and decide() still offers THINK every cycle.
    #
    # Counts any cycle whose action is not REPORT/DIE and that left
    # `awaiting` unset -- not only THINK. A SPAWN or TOOL the agent itself
    # rejects (malformed JSON, missing keys) returns without setting
    # `awaiting`, so the next tick is another think()+decide() on the same
    # task: the same loop, and counting THINK alone never saw it. Once
    # reached, run() skips think() and decide() is offered only
    # final_actions.
    #
    # PATCH 46: 4 -> 3. There is no automatic first THINK cycle any more
    # (THINK_CYCLES_BEFORE_DECIDE = 0), so every counted cycle was chosen by
    # decide(). 3 keeps the worst case (3 thinks, 4 decides) below the old
    # one (4 thinks, 4 decides).
    MAX_NON_TERMINAL_CYCLES = 3

    def __init__(self, tokeniser, model, message: Messenger, node: AgentNode,
                 KV_Cache=None, last_hidden_state=None):
        self.node = node
        self.latent_mem = None
        self.latent_pool = None
        self.pending_latent_task_ids = []
        self._consumed_latent_task_ids = set()
        self._latent_last_h = None
        self._latent_last_logits = None
        self.latent_think_steps = 0
        self.forward_passes = 0
        self.think_forwards = 0
        self.decide_forwards = 0
        self.peak_kv_slots = 0
        self.thought_shadow = ""
        self._kv_cache = KV_Cache
        self.last_hidden_state = last_hidden_state
        self.message = message
        self.tokeniser = tokeniser
        self.model = model
        self.thought_process = ""
        self.last_tool_result = None
        self._last_consumed_tool_result = None
        # The args of the call behind last_tool_result, set by the
        # orchestrator with the result (v2: the critique checks its inputs).
        self.last_tool_args = None
        # Bounded history of executed tool calls so a trivial second call
        # cannot hide an earlier calculation script/printout from the judge.
        self.tool_history = deque(maxlen=6)
        # FIX (retry loop): a single-slot `last_tool_call` only ever caught a
        # call identical to the *immediately* preceding one, and compared the
        # args byte-for-byte. Both holes fired together in practice: an agent
        # resubmitting "print(x)" then a newline-prefixed copy of it and
        # then "print(x)" again
        # matched neither the previous slot nor the exact-string compare, so
        # all seven identical-in-substance calls sailed through to the 15-call
        # ceiling. A short window of whitespace-normalized signatures catches
        # that pattern on call two.
        self.recent_tool_calls = deque(maxlen=self.TOOL_CALL_HISTORY)
        # Statuses of the most recent tool results, for the consecutive-failure
        # circuit breaker. A repeated *failing* call is worse than a repeated
        # successful one and gets a much tighter bound than the 15-call ceiling.
        self.recent_tool_errors = deque(maxlen=self.MAX_CONSECUTIVE_TOOL_FAILURES)
        # The error text behind those failures, so the circuit breaker can
        # hand the agent what actually went wrong instead of just a count.
        self.recent_tool_error_text = deque(maxlen=self.MAX_CONSECUTIVE_TOOL_FAILURES)
        # Set when request_tool had to repair a mangled tool_name, so the
        # agent is told what its spelling actually resolved to.
        self.pending_tool_name_correction = None
        # Count of TOOL calls blocked purely because tools are disabled for
        # this run (see MAX_DISABLED_TOOL_ATTEMPTS) -- kept separate from
        # tool_call_count, which a blocked-for-this-reason call never
        # increments (see request_tool()).
        self.disabled_tool_attempts = 0
        # run_code scripts sent back by the pre-run check, free of the tool cap.
        self.static_code_rejects = 0
        self.tool_domain = None   # the run's domain, set by the orchestrator
        self.last_token_id = None
        self._total_generated = 0
        # Sliding window of recently generated token ids, used to apply
        # THINK_REPETITION_PENALTY by hand in think(). Lives on the
        # instance, not the loop, because the KV cache it mirrors survives
        # across think() cycles -- a loop that straddles a cycle boundary
        # has to stay penalized.
        self._think_recent_ids = deque(maxlen=self.THINK_REPETITION_WINDOW)
        # Cycles so far that neither finished nor handed off, against
        # MAX_NON_TERMINAL_CYCLES.
        self.non_terminal_cycles = 0
        # Set by the orchestrator when admission refuses this decomposer's
        # SPAWN for lack of energy after its children have finished. Until
        # then a refusal only left a "Do not SPAWN again" fail_reason, which
        # think() never sees (it continues its KV cache) and decide() still
        # offered SPAWN beside -- so the agent paid a full think()+decide()
        # per refused batch until the cycle cap. Once set it is on the
        # capped path immediately: no think(), REPORT/DIE only.
        self.spawn_closed = False
        self.spawn_closed_why = "no energy"
        # Set by the orchestrator when it creates this agent (spawn_agent):
        # returns this agent's task's DIRECT subtasks, read fresh from the
        # task graph on every call, as [{"task", "status", ...}] with status
        # one of completed / running / pending / abandoned / not started /
        # failed. None -- a bare Agent, as in tests -- means no colony view,
        # and then nothing is claimed about the subtasks at all.
        self.child_status_fn = None
        # Set by decide() when the cap forced a different action than the
        # model chose; the orchestrator reads it after run() to tally it.
        self.cap_coerced_last_run = False
        # Set by the orchestrator when it refuses a tool round (energy
        # ceiling): the next run() goes straight to a forced REPORT/DIE.
        self.forced_report_reason = None
        # actions
        self.action_tokens = ["THINK", "SPAWN", "TOOL", "REPORT", "DIE"]
        # Set by run() to whatever available_tools it was actually called
        # with. None means "no restriction" (direct request_tool() calls,
        # e.g. in tests, bypass run() entirely and keep working against the
        # real registry). run() setting this to [] is what makes an
        # available_tools=[] argument actually block TOOL at execute() time
        # instead of only changing prompt wording -- see request_tool().
        self._run_available_tools = None
        # PATCH 45. What think()'s KV cache last saw of the information that
        # can change between cycles (_think_context_snapshot). None until the
        # first seed.
        self._think_context_key = None
        self._fail_reason_seq = 0

    @property
    def KV_Cache(self):
        return self._kv_cache

    @KV_Cache.setter
    def KV_Cache(self, value):
        self._kv_cache = value
        if value is None:
            self._release_latent_mem()

    def _release_latent_mem(self):
        mem = getattr(self, "latent_mem", None)
        if mem is not None:
            latent_bridge.AgentMemoryBridge.free(mem, empty_cache=True)
        self.latent_mem = None
        self._latent_last_h = None
        self._latent_last_logits = None

    def _record_think_forwards(self, count: int = 1):
        if count > 0:
            self.forward_passes += count
            self.think_forwards += count

    def _record_decide_forwards(self, count: int = 1):
        if count > 0:
            self.forward_passes += count
            self.decide_forwards += count

    def _update_peak_kv_slots(self, extra_slots: int = 0):
        extra = max(0, int(extra_slots or 0))
        mem = getattr(self, "latent_mem", None)
        if mem is not None:
            slots = int(getattr(mem, "slots", 0) or 0)
            if slots + extra > self.peak_kv_slots:
                self.peak_kv_slots = slots + extra
        kv_cache = getattr(self, "KV_Cache", None)
        if kv_cache is not None:
            get_seq = getattr(kv_cache, "get_seq_length", None)
            if callable(get_seq):
                try:
                    slots = int(get_seq() or 0)
                except Exception:
                    slots = 0
                if slots + extra > self.peak_kv_slots:
                    self.peak_kv_slots = slots + extra

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if hasattr(self.tokeniser, "encode"):
            return len(self.tokeniser.encode(text, add_special_tokens=False))
        return len(self.tokeniser(text, add_special_tokens=False)["input_ids"])

    @property
    def agent_id(self):
        return self.node.agent_id

    @property
    def generation(self):
        return self.node.generation

    @property
    def role(self):
        return self.node.role

    @property
    def cycles_capped(self):
        return self.non_terminal_cycles >= self.MAX_NON_TERMINAL_CYCLES

    @property
    def final_only(self):
        """Only final_actions are on the menu: the cycle cap is reached, or
        SPAWN was closed for lack of energy (spawn_closed), or a decomposer's
        subtasks are done (_decomposer_spawn_done)."""
        return self.cycles_capped or self.spawn_closed or self._decomposer_spawn_done

    # Child statuses that mean "closed without a result" -- the only reason a
    # decomposer whose subtasks have run may SPAWN again.
    _FAILED_CHILD_STATUSES = ("failed", "abandoned", "not started")

    @property
    def _decomposer_spawn_done(self):
        """PATCH 36. A decomposer that has spawned, with at least one subtask
        completed and none failed, has nothing left to plan: it REPORTs the
        roll-up. Run dd996f3 had two decomposers re-plan 3 and 4 times after
        their subtasks finished, each batch re-asking for finished work in
        new words. SPAWN stays only while a failed subtask needs redoing
        (a repeat of a completed one is linked by the spawn-time dedup)."""
        if self.role != "decomposer" or not getattr(self.node, "has_spawned", False):
            return False
        children = self._direct_child_statuses()
        if not children:
            return False
        statuses = [c.get("status") for c in children]
        return ("completed" in statuses
                and not any(s in self._FAILED_CHILD_STATUSES + ("running", "pending") for s in statuses))

    @property
    def _decomposer_awaiting_first_spawn(self):
        return (self.role == "decomposer" and not self.spawn_closed
                and not getattr(self.node, "has_spawned", False))

    def _direct_child_statuses(self):
        """child_status_fn's rows, or None when there is no colony view."""
        if self.child_status_fn is None:
            return None
        try:
            return list(self.child_status_fn() or [])
        except Exception:
            return None

    @property
    def _decomposer_without_completed_child(self):
        """A decomposer that has spawned, whose direct subtasks are all
        closed with not one completed. Its children were all abandoned or
        never started, so a REPORT from it can only describe work that did
        not happen. False without a colony view."""
        if self.role != "decomposer" or not getattr(self.node, "has_spawned", False):
            return False
        children = self._direct_child_statuses()
        if children is None:
            return False
        return not any(c.get("status") in ("completed", "running", "pending")
                       for c in children)

    @property
    def final_actions(self):
        """The whole menu once final_only. A decomposer that has not
        spawned yet finishes by SPAWNing -- a REPORT from it is either
        structurally rejected (root) or its own planning notes judged as a
        subtask's answer (non-root). Once its children exist the
        orchestrator only runs it after all of them finish, so REPORT is
        then the roll-up -- provided at least one of them completed. If
        none did, there is nothing to roll up, and DIE is the whole menu."""
        if self._decomposer_awaiting_first_spawn:
            return ("SPAWN", "DIE")
        if self._decomposer_without_completed_child:
            return ("DIE",)
        return ("REPORT", "DIE")

    @staticmethod
    def _child_status_block(children):
        """The decomposer's subtasks as the colony recorded them, one line
        each: label, status and, for a completed one, the start of its
        result. Built from child_status_fn at prompt time and rendered
        outside YOUR PREVIOUS THOUGHTS, so it is not subject to that
        section's 500-character window -- where a 64-token think and one
        [earlier choice: SPAWN] record were enough to push run 3's three
        [ABANDONED] child results out of the root's sight."""
        if not children:
            return ""
        lines = []
        for c in children:
            task = " ".join(str(c.get("task") or "").split())
            if len(task) > 70:
                task = task[:67] + "..."
            label = f"{c['label']} " if c.get("label") else ""
            reused = " (reused from elsewhere in the colony)" if c.get("reused") else ""
            line = f'- {label}"{task}"{reused}: {c.get("status")}'
            if c.get("excerpt"):
                line += f" -- {c['excerpt']}"
            lines.append(line)
        # PATCH 35. A decomposer that SPAWNs again (a second batch, or a
        # respawned agent on the same task) re-planned the whole task and
        # re-issued finished subtasks. The orchestrator now links such a
        # repeat to the existing task instead of spawning it; this line
        # tells the planner up front so the batch covers only the gaps.
        covered = ""
        if any(c.get("status") == "completed" for c in children):
            covered = (
                "\n[If you SPAWN again, SPAWN only the parts of your task that "
                "no completed subtask above already covers. A completed "
                "subtask is not redone: a repeat of it is linked to the "
                "existing result instead of being spawned.]"
            )
        return (
            "[YOUR SUBTASKS -- their status as the colony recorded it. This is "
            "a record, not your notes: only a subtask marked completed "
            "produced a result you can report.]\n"
            + "\n".join(lines)
            + covered
            + "\n[END OF YOUR SUBTASKS]\n"
        )

    def _decomposer_final_rule(self, children):
        """The role rule for a decomposer at the end of its run, stating what
        its subtasks actually did. It used to say "your subtasks are finished
        and their results are in your previous thoughts" whatever had
        happened -- run 3's root read that with all three of its subtasks
        abandoned and REPORTed a finished pipeline."""
        tail = ("Do not create new subtasks and do not solve anything your "
                "children did not.\n")
        if children is None:
            return ("CRITICAL RULE: whatever your subtasks produced is in your "
                    "previous thoughts. Your ONLY job now is to combine those "
                    "results for your parent and state plainly what they did "
                    "not cover. " + tail)
        # PATCH 39: a failed subtask a later sibling redid is not missing --
        # telling the root "1 replaced ... state which did not complete"
        # invited it to report the redone part as undone.
        children = [c for c in children if c.get("status") != "replaced"]
        completed = sum(1 for c in children if c.get("status") == "completed")
        others = {}
        for c in children:
            if c.get("status") != "completed":
                others[c.get("status")] = others.get(c.get("status"), 0) + 1
        others_str = ", ".join(f"{n} {status}" for status, n in others.items())
        if not completed:
            return (f"CRITICAL RULE: none of your {len(children)} subtask(s) "
                    f"completed{' (' + others_str + ')' if others_str else ''}, "
                    f"so there are no results to combine and nothing to "
                    f"report. " + tail)
        return (f"CRITICAL RULE: {completed} of your {len(children)} subtask(s) "
                f"completed{'; the rest: ' + others_str if others_str else ''}. "
                f"YOUR SUBTASKS below lists which. Your ONLY job now is to "
                f"combine those results for your parent and state plainly "
                f"which subtasks did not complete. " + tail)

    @property
    def _role_may_tool(self):
        # Decomposers plan and never work the problem themselves, so TOOL
        # is left off their menu entirely -- and the orchestrator refuses
        # their tool requests (Orchestrator.handle_tool_request), both via
        # role_may_use_tools so prompt and enforcement cannot drift apart.
        return role_may_use_tools(self.role)

    @property
    def task(self):
        return self.node.task

    @task.setter
    def task(self, value):
        self.node.task = value

    @property
    def task_id(self):
        return self.node.task_id

    @property
    def requirements(self):
        return self.node.requirements

    @property
    def goal_referent(self):
        """PATCH 8. The project goal, present only on a task the requirements
        filter left with nothing. None on every task that inherited at least
        one constraint -- those already have a project-level referent."""
        return getattr(self.node, "goal_referent", None)

    @property
    def request_text(self):
        """PATCH 29. The user's request verbatim, on every agent."""
        return getattr(self.node, "request_text", None)

    @property
    def shared_plan(self):
        """THINK_FIRST.md P3. The thinker's best plan, or None."""
        return getattr(self.node, "shared_plan", None)

    @property
    def parent_id(self):
        return self.node.parent_id

    @property
    def ghost_context(self):
        return self.node.ghost_context

    @ghost_context.setter
    def ghost_context(self, value):
        self.node.ghost_context = value

    @property
    def fail_reason(self):
        return self.node.fail_reason

    @fail_reason.setter
    def fail_reason(self, value):
        self.node.fail_reason = value
        if value and "_fail_reason_seq" not in getattr(self.node, "__dict__", {}):
            self._fail_reason_seq = getattr(self, "_fail_reason_seq", 0) + 1

    @property
    def think_cycle(self):
        return self.node.think_cycle

    @think_cycle.setter
    def think_cycle(self, value):
        self.node.think_cycle = value

    @property
    def warning_count(self):
        return self.node.warning_count

    @warning_count.setter
    def warning_count(self, value):
        self.node.warning_count = value

    @property
    def awaiting(self):
        return self.node.awaiting

    @awaiting.setter
    def awaiting(self, value):
        self.node.awaiting = value


    def _get_role_cap(self):
        """Per-role ceiling on think()'s generation....add more when ever

        Halved (decomposer 128->64, executor 256->128, verifier 128->64).
        These were sized as "how long may a reasoning cycle run", but
        think() has no natural stop -- it is a hand-rolled forward-pass
        loop with no EOS check, so it ALWAYS runs the full cap, every
        cycle, for every agent. The budget was therefore not a ceiling
        that occasionally bound; it was the exact length of every single
        generation, and the back half of it was filler: restatement of
        the seed prompt, then the same sentence looping until the counter
        ran out.

        The cap truncates mid-sentence either way (nothing here waits for
        a sentence boundary), so spending fewer tokens to reach the same
        truncation is strictly cheaper. The degeneracy check in think()
        now usually stops the loop before even this lower cap is reached.
        """
        return think_token_cap(self.role)

    def _default_available_tools(self):
        try:
            return ToolRegistry.list_tools()
        except Exception:
            return []

    def _get_format_example(self, available_tools=None, final_only=False, die_only=False):
        examples = {
            "decomposer": (
                'ACTION: SPAWN\n'
                'PAYLOAD: {"role": "executor", "task": "' + _EX_ONE_PIECE + '"}'
            ),
            # Not "The implementation is correct and handles edge cases."
            # That was the ONLY worked REPORT in the prompt, and every
            # executor saw it once tools were off -- the one example of a
            # finished answer it had was a code review. Plain wording, no
            # subject, so it says nothing about what kind of answer to give.
            "verifier": (
                'ACTION: REPORT\n'
                'PAYLOAD: ' + _EX_WORKED_REPORT
            ),
            # PATCH 51. Was ACTION: TOOL with run_code print('hello'): an
            # executor's only worked example taught a pointless tool call,
            # against its own role rule ("If the task did not ask for a
            # program, answer in plain sentences -- no code"). The same
            # worked REPORT as the verifier now; how to call a tool stays in
            # the tool argument reference below. (This also retires the old
            # "swap the TOOL example out when tools are blocked" branch --
            # no example is a TOOL any more.)
            "executor": (
                'ACTION: REPORT\n'
                'PAYLOAD: ' + _EX_WORKED_REPORT
            ),
        }
        tools_blocked = self._tools_blocked(available_tools)

        positive = examples.get(self.role, examples["executor"])

        if final_only:
            # Cycle cap reached with a REPORT/DIE menu, so the only worked
            # example is a REPORT -- no SPAWN batches, no tool reference. A
            # decomposer none of whose subtasks completed has DIE alone, and
            # a worked REPORT would contradict that menu.
            valid = (
                'ACTION: DIE\nPAYLOAD: None of my subtasks completed, so there '
                'is no result to report.'
                if die_only else examples['verifier']
            )
            return (
                f"Example of a VALID response:\n{valid}\n\n"
                f"Example of an INVALID response (do NOT do this -- free-form "
                f"reasoning with no ACTION: line is never an acceptable output):\n"
                f"<free-form reasoning with no ACTION: line -- placeholder, not a task>\n\n"
            )

        decomposer_batch_example = (
            'Every subtask you SPAWN in a batch MUST include an explicit '
            '"dependencies" field -- treat this as producing a topological '
            'sort of the work, not a flat list of ideas. There is no '
            '"leave it out for independent tasks" option: independent '
            'tasks get "dependencies": [] explicitly, not an omitted key. '
            'Use "label" on every subtask so later ones can reference it.\n\n'
            'Example of a batch with two INDEPENDENT subtasks (neither '
            'needs the other\'s result, so both get an explicit empty '
            'list, not a missing field):\n'
            'ACTION: SPAWN\n'
            'PAYLOAD: {"subtasks": [\n'
            '  {"label": "a", "role": "executor", "task": "' + _EX_PART_A + '", "dependencies": []},\n'
            '  {"label": "b", "role": "executor", "task": "' + _EX_PART_B + '", "dependencies": []}\n'
            ']}\n\n'
            'Example of a batch with a real SEQUENTIAL dependency (one '
            'piece genuinely cannot start until another\'s result exists) '
            '-- give the piece being depended on a "label" and list that '
            'label in the dependent piece\'s "dependencies":\n'
            'ACTION: SPAWN\n'
            'PAYLOAD: {"subtasks": [\n'
            '  {"label": "a", "role": "executor", "task": "' + _EX_PART_A + '", "dependencies": []},\n'
            '  {"label": "b", "role": "executor", "task": "' + _EX_NEEDS_A + '", "dependencies": ["a"]}\n'
            ']}\n\n'
            'Example combining all three shapes in ONE batch -- some '
            'subtasks start immediately (empty dependencies), one needs '
            'another\'s result (sequential), and one final subtask needs '
            'several earlier ones done first (terminal):\n'
            'ACTION: SPAWN\n'
            'PAYLOAD: {"subtasks": [\n'
            '  {"label": "a", "role": "executor", "task": "' + _EX_PART_A + '", "dependencies": []},\n'
            '  {"label": "b", "role": "executor", "task": "' + _EX_PART_B + '", "dependencies": []},\n'
            '  {"label": "c", "role": "executor", "task": "' + _EX_NEEDS_A + '", "dependencies": ["a"]},\n'
            '  {"label": "d", "role": "executor", "task": "' + _EX_FINAL_ABC + '", "dependencies": ["a", "b", "c"]}\n'
            ']}\n\n'
            'Watch for this mistake: a subtask worded "the proposed/chosen/'
            'selected X" implies another subtask produces X first -- make '
            'sure that producing subtask exists in this batch AND is listed '
            'in the dependent one\'s "dependencies".\n\n'
            'SAFETY NET (do not rely on this -- it exists only for a subtask '
            'you genuinely forgot to annotate): if "dependencies" is missing '
            'entirely from one subtask, the system will default it to '
            'depending on the subtask listed immediately before it, which is '
            'almost always the WRONG choice for independent work and wastes '
            'real parallel execution time. Declaring "dependencies" '
            'explicitly on every subtask, every time, avoids this.\n\n'
        )


        # This string is shown to the model as an example of BAD output.
        # It must not contain anything that can be lifted out and read as
        # a task: a real-sounding sentence here gets copied verbatim into
        # a SPAWN payload (confirmed -- one agent spawned "Implement the
        # binomial probability mass function..." into an unrelated
        # engineering colony straight out of the previous wording here,
        # killing four downstream agents on the contradiction). The
        # example only has to demonstrate SHAPE, so it carries no domain
        # content at all.
        negative = "<free-form reasoning with no ACTION: line -- placeholder, not a task>"

        # Dropped wholesale when TOOL cannot fire. This table is five
        # lines of exact-key JSON for tools the agent is not permitted to
        # call -- it is both the largest tool-shaped block in the prompt
        # and an implicit claim that calling them is on the table.
        # PATCH 50: run_code and verify_math only. The file tools
        # (safe_read_file, write_file, query_dataframe) are off the menu
        # (ToolRegistry.list_tools) because they cannot work in a run, so
        # they are not advertised here either.
        tool_arg_reference = "" if tools_blocked or not self._role_may_tool else (
            "Tool argument reference (use the EXACT keys shown for each "
            "tool -- they are NOT interchangeable):\n"
            '- run_code: {"tool_name": "run_code", "args": {"code_string": "..."}}\n'
            '- verify_math: {"tool_name": "verify_math", "args": {"expression": "...", "mode": "computational"}}\n'
        )

        # SPAWN examples go to decomposers only. A SPAWN from any other role
        # is refused by orchestrator._reject_spawn_from_non_decomposer, so
        # showing executors a worked SPAWN (they used to get a single-child
        # example AND the whole batch set) only taught a move that bounces.
        batch_alternative = decomposer_batch_example if self.role == "decomposer" else ""

        return (
            f"Example of a VALID response:\n{positive}\n\n"
            f"{batch_alternative}"
            f"Example of an INVALID response (do NOT do this -- free-form "
            f"reasoning with no ACTION: line is never an acceptable output):\n"
            f"{negative}\n\n"
            f"{tool_arg_reference}"
        )

    def _get_role_constraint_str(self, available_tools=None, has_requirements=None):
        # Same gate as the prompt builders, taking the caller's
        # effective tool set rather than re-deriving one from
        # _run_available_tools, which a direct decide()/think() call
        # that skipped run() would never have set.
        tools_blocked = self._tools_blocked(available_tools)
        # PATCH 8. Both branches below used to open by referring the agent to
        # "the constraints listed below" unconditionally. When
        # _filter_requirements_for_task returned [] there was no list below --
        # the prompt pointed at nothing, and several run-4 subtasks
        # (agent_9ebe196a among them) ran against a dangling reference. The
        # callers resolve the effective list first and pass the answer here,
        # since they may have been handed an override that differs from
        # self.requirements.
        if has_requirements is None:
            has_requirements = bool(self.requirements)
        if self.role == "decomposer":
            base_rule = (
                "CRITICAL RULE: You are FORBIDDEN from solving the problem "
                "directly. Your ONLY job is to break this into subtasks and "
                "SPAWN specialized agents. If you find yourself working out "
                "the solution, STOP and SPAWN instead.\n"
                "Word every subtask in plain language from the task's own "
                "subject (decide, choose, list, agree on, calculate, write). "
                "Only describe a subtask as building a program if the "
                "original request asked for a program.\n"
                + ("IMPORTANT: any constraints listed below apply to the "
                   "PROJECT as a whole, not to you individually -- they will "
                   "be satisfied collectively by the different sub-agents you "
                   "spawn (e.g. a cost constraint goes to one child, a "
                   "timing constraint goes to another). Seeing "
                   "constraints that look incompatible with EACH OTHER is "
                   "normal and expected -- that is a reason to split the work "
                   "across multiple specialized children, not a reason to "
                   "DIE. Only DIE if the task itself is impossible regardless "
                   "of how it's decomposed.\n" if has_requirements else
                   "IMPORTANT: no explicit project constraints were recorded "
                   "for this task, so there is no constraint list in this "
                   "prompt. Decompose the task as written. A missing "
                   "constraint list is not a reason to DIE, and not licence "
                   "to widen the task -- every subtask you spawn must be a "
                   "piece of THIS task.\n") +
                "IMPORTANT: if you can already identify SEVERAL independent "
                "pieces of work up front (parts of the task that can each "
                "be worked out without waiting for another's result), "
                "SPAWN all of them in ONE action "
                "using the \"subtasks\" list format shown below, instead of "
                "spawning one, waiting for it to finish, then spawning the "
                "next. Independent work should run in parallel, not "
                "queued one at a time. Only spawn a single child at a time "
                "when the next piece of work genuinely depends on the "
                "previous one's result.\n"
            )
            if self.generation == 0:
                tier_rule = (
                    "You are the ROOT decomposer (generation 0). SPAWN one "
                    "child per independent part of the problem. Give a part "
                    "the role \"executor\" when one agent can answer it "
                    "directly (one calculation, one decision, one schedule). "
                    "Give it the role \"decomposer\" only when that part is "
                    "itself several separate pieces of work; a decomposer "
                    "child breaks ONLY its own part down, never the whole "
                    "request again.\n"
                    "STAGE your children as a real dependency graph, not one "
                    "flat independent batch and not one single linear chain. "
                    "EVERY child you list MUST have an explicit "
                    "\"dependencies\" field -- never omit it, even for a "
                    "chunk with no prerequisites (give it \"dependencies\": "
                    "[] explicitly instead of leaving the key out). A "
                    "typical problem has THREE kinds of "
                    "structure, and you should use whichever apply:\n"
                    "  1. PARALLEL stage: chunks with no dependency on each "
                    "other (they can all start immediately) -- give these "
                    "\"dependencies\": [] explicitly.\n"
                    "  2. SEQUENTIAL stage: a chunk that genuinely needs "
                    "another chunk's actual computed result as an input "
                    "(it cannot even start without that value) -- give "
                    "it \"dependencies\": [\"<the label of the chunk it "
                    "needs>\"]. Its agent will automatically receive that "
                    "prerequisite's real result once it's done -- do not "
                    "invent placeholder numbers for something a dependency "
                    "will actually compute.\n"
                    "  3. TERMINAL stage: a final chunk that can only run "
                    "once several earlier chunks are ALL done (it combines "
                    "or checks their results) -- "
                    "list every one of those chunks in its \"dependencies\".\n"
                    "Use \"label\" on every chunk so later chunks can "
                    "reference it by name in their own \"dependencies\".\n"
                )
            elif may_spawn_decomposers(self.generation):
                # D4. A mid-level decomposer may nest one more decomposer, but
                # only for a piece that is itself several pieces of work --
                # over-decomposing single pieces is the failure run 24 showed.
                tier_rule = (
                    f"You are a MID-LEVEL decomposer (generation "
                    f"{self.generation}). Break down ONLY your own task -- "
                    "never the whole request again. SPAWN one child per "
                    "separate piece of your task. Give a piece the role "
                    "\"executor\" when one agent can answer it directly (one "
                    "calculation, one decision, one list). Give it the role "
                    "\"decomposer\" only when that piece is itself several "
                    "separate pieces of work. Make each executor's task "
                    "GRANULAR -- small enough that it should take an executor "
                    "no more "
                    + ("than 2-3 think cycles to "
                       if tools_blocked else
                       "than 2-3 think cycles and at most one TOOL call to ") +
                    "finish -- never a whole sub-project.\n"
                )
            else:
                tier_rule = (
                    "You are a NON-ROOT decomposer. SPAWN ONLY \"executor\" "
                    "children here, and make each one's task GRANULAR -- "
                    "small enough that it should take an executor no more "
                    + ("than 2-3 think cycles to "
                       if tools_blocked else
                       "than 2-3 think cycles and at most one TOOL call to ") +
                    "finish (e.g. \"list the options for X\", "
                    "\"choose between A and B given constraint Y\", "
                    "\"calculate X given these inputs\") -- never a whole "
                    "sub-project. If you "
                    "can't picture an "
                    "executor finishing it almost immediately, break it "
                    "down further into more, smaller pieces instead.\n"
                )
            return base_rule + tier_rule
        # Executors only. handle_failure re-plans a "TASK TOO LARGE:" DIE as
        # a decomposer only when it comes from an executor, so offering the
        # move to a verifier taught it a DIE that just fails its task.
        too_large_rule = (
            "IMPORTANT: your task may be larger than a single agent should "
            "handle directly. If it genuinely contains multiple substantial, "
            "independent pieces of work, you cannot split it yourself. "
            "Instead, ACTION: DIE with a PAYLOAD "
            "that starts with the exact phrase \"TASK TOO LARGE:\" followed "
            "by why. You will be replaced by a decomposer that breaks your "
            "task down properly. "
            + ("Use REPORT when you can produce the answer yourself in one "
               "pass" if tools_blocked else
               "Use TOOL/REPORT when you can produce the answer yourself in "
               "one pass") +
            " -- reserve this DIE for when the "
            "task is genuinely several tasks wearing one description.\n"
            # D4: not offered at the depth cap, where the orchestrator
            # refuses the conversion (may_convert_to_decomposer).
        # Generation 0 is an executor ROOT (Orchestrator root_role="executor",
        # gate G4): it answers in one pass and is never converted.
        ) if (self.role == "executor" and self.generation >= 1
              and may_convert_to_decomposer(self.generation)) else ""
        return (
            ("IMPORTANT: the constraints listed below apply to the PROJECT "
             "as a whole -- not every constraint necessarily applies to "
             "YOUR specific task. If a constraint is clearly outside what "
             "you were asked to do (e.g. a budget constraint on a task that "
             "only asks for a schedule), it belongs to a different specialized "
             "agent. Do your best on what's relevant to your task, and note "
             "any out-of-scope constraints as open items in your REPORT "
             "rather than treating them as a reason to DIE.\n"
             if has_requirements else
             "IMPORTANT: no project constraints were recorded for this task, "
             "so this prompt contains no constraint list. Answer the task "
             "exactly as written and no wider. Having no constraints is not "
             "a reason to DIE, and not permission to redefine, generalise or "
             "expand what you were asked for.\n")
            + too_large_rule +
            "IMPORTANT: give your answer in the form the task asks for. If "
            "the task did not ask for a program, answer in plain sentences "
            "-- no code, file names or function names.\n"
            "IMPORTANT: if a task asks you to estimate, specify, or "
            "calculate a real-world value (a typical cost, duration, "
            "quantity, or physical property) and you don't have an "
            "exact lookup available, use your general knowledge to give a "
            "reasonable, clearly labeled ESTIMATE or typical reference "
            "value instead. This is normal, expected practice, not a "
            "reason to DIE -- "
            "reserve DIE for tasks that are conceptually impossible given "
            "your role, not for 'I don't have an exact measured number.'\n"
        )

    def _goal_referent_str(self):
        """
        PATCH 8. What stands in the constraints slot when this task inherited
        no constraints: the project goal, labelled as background.

        A task that reached the tier-3 floor of the requirements filter had
        no project-level referent anywhere -- not in its prompt, not at tier
        2 (scored against its own description embedding), not at tier 3
        (critiqued against agent.task alone). All three of run 4's
        zero-requirement subtasks were in the ISBN subtree, and each one was
        judged entirely self-consistent because nothing it was measured
        against knew what the project was.

        Deliberately NOT worded as a constraint. The inverted-fallback bug
        this whole filter exists to fix was caused by handing subtasks
        obligations that were not theirs; re-attaching the goal as something
        to satisfy would walk straight back into it. This says "here is what
        the project is, stay inside your own task" and nothing more.
        """
        goal = self.goal_referent
        if not goal:
            return ""
        return (
            "Project context (background only -- NOT a constraint to "
            "satisfy, and NOT your scope): this task is one piece of the "
            f"project \"{goal}\". Your task above is the only thing you "
            "answer. Do not widen it to cover the project, and do not "
            "answer something the project never asked for.\n"
        )

    def _request_str(self):
        """
        PATCH 29. The user's request, verbatim, as its own labelled block
        above "Your Task" -- in the thinking seed and the decide prompt
        both, for every role.

        Run 10: the request said 9,000 rupees; the phaser's only fee
        constraint said 9,067 and was dropped, the root decomposer's fee
        subtask carried no figure, and no fee agent ever saw 9,000 -- the
        root then wrote "12 * $80/month = $960/year". The goal and
        constraints are the phaser's paraphrase and can lose or bend any
        figure; this block is the one place the figures cannot drift.

        Quoted rather than fenced with an END marker: agents have echoed
        this prompt's bracketed delimiters back into REPORTs ("[END OF
        PREVIOUS THOUGHTS]"), and a quote has no closing phrase to recite.
        The second line keeps it from widening the task: the person's
        request is where figures and names come from, not the scope.
        """
        text = self.request_text
        if not text:
            return ""
        return (
            "THE REQUEST (the person's own words):\n"
            f"\"{text}\"\n"
            "Take figures and names from the request exactly as written "
            "there. Your task below is the part of it you answer.\n"
            + self._request_part_str() + "\n"
        )

    def _request_part_str(self):
        """On a retry only: which words of the request this task came from. The
        planner's wording can bend a rule; the piece it asks for stays as is."""
        part = getattr(self.node, "request_part", None)
        if not part:
            return ""
        return (
            f"Your task was split off from this part of the request: \"{part}\" "
            "Where the two disagree on a rule or a figure, the request is "
            "right. Still answer only your own task.\n"
        )

    def _shared_plan_str(self):
        """
        THINK_FIRST.md P3. The thinker's plan, as background in the think()
        seed only -- never in a decide() prompt: the adapter was trained
        without it, and a 6-step plan in a decomposer's decide() invites a
        6-way split. Its runs disagreed on the answer (or the colony would
        not be running), so it is labelled as possibly wrong.
        """
        plan = self.shared_plan
        if not plan:
            return ""
        return (
            "SHARED PLAN (from a first full solve of the request -- it may "
            "contain mistakes; background only, your task above is the only "
            "thing you answer):\n"
            f"{plan}\n\n"
        )

    _EARLIER_ATTEMPTS_HEADER = (
        "[EARLIER ATTEMPTS AT THIS TASK FAILED -- do not repeat these]\n")
    # PATCH 55 (review): per-reason ceiling, same figure ColonyState uses
    # for earlier_failures.
    GHOST_REASON_MAX_CHARS = 300
    # PATCH 55: the latest reason when a respawn's predecessor left none.
    _NO_STATED_REASON = "previous attempt ended without a stated reason"

    def _ghost_context_str(self):
        """
        PATCH 55. The ghost context as prompt text, for the thinking
        seed and the decide prompt both.

        A respawned agent's ghost_context is a dict (ColonyState.
        extract_agent_ghost): "base_context" (the project-goal line and the
        prerequisite results the task was first given), "earlier_failures"
        (oldest first) and "fail_reason" (why the previous agent died), plus
        last_task / energy_spent / role, which are never shown. Printed as
        f"Ghost Context: {dict}" it was a raw Python repr with newlines shown
        as backslash-n and energy_spent visible. A plain string renders
        exactly as before.
        """
        value = self.ghost_context
        if not value:
            return ""
        if not isinstance(value, dict):
            return f"Ghost Context: {value}\n"
        parts = []
        base = value.get("base_context")
        if base:
            # PATCH 55 (review): no blank line between base and the header.
            parts.append(str(base).rstrip("\n") + "\n")
        raw = [r for r in (value.get("earlier_failures") or []) if r]
        if value.get("fail_reason"):
            raw.append(value["fail_reason"])
        else:
            # PATCH 55: a dict ghost always means a respawn, so the previous
            # attempt died even when it left no reason -- say so now rather
            # than one respawn later (ColonyState's placeholder text).
            raw.append(self._NO_STATED_REASON)
        # PATCH 55 (review): every reason -- the current fail_reason too --
        # capped like ColonyState caps earlier_failures, then hard-cut, and
        # flattened to one line so an embedded "[END VERDICT]" or newline
        # cannot break out of its bullet.
        reasons = []
        for r in raw:
            r = " ".join(str(r).split())
            r = _dedupe_repeated_sentences(r, max_chars=self.GHOST_REASON_MAX_CHARS)
            if len(r) > self.GHOST_REASON_MAX_CHARS:
                r = r[:self.GHOST_REASON_MAX_CHARS - 3].rstrip() + "..."
            if r:
                reasons.append(r)
        if reasons:
            parts.append(self._EARLIER_ATTEMPTS_HEADER
                         + "".join(f"- {r}\n" for r in reasons))
        return "".join(parts)

    def _build_thinking_seed(self, requirements=None, available_tools=None):
        if requirements is None:
            requirements = self.requirements or []
        if available_tools is None:
            available_tools = self._default_available_tools()
        role_constraint_str = self._get_role_constraint_str(
            available_tools, has_requirements=bool(requirements))
        requirements_str = (
            "Constraints you must satisfy:\n" + "\n".join(f"- {r}" for r in requirements) + "\n"
            if requirements else self._goal_referent_str()
        )
        tools_blocked = self._tools_blocked(available_tools)
        tools_str = (
            f"Tools actually available to you: {available_tools}\n"
            if available_tools and not tools_blocked and self._role_may_tool else ""
        )
        if self.role == "decomposer":
            # Role-scoped menu: a decomposer plans and never runs tools
            # (its role rule forbids working the problem itself), so the
            # tool-state branches below do not apply to it at all.
            actions_str = "Real actions that exist for your role: THINK, SPAWN, REPORT, DIE (no others exist).\n"
        elif self.tool_circuit_open:
            actions_str = (
                "Real actions that exist for your role: THINK, REPORT, DIE "
                "(TOOL is closed to you after repeated tool failures -- do "
                "not attempt it).\n"
            )
        elif self.tool_budget_exhausted:
            actions_str = (
                "Real actions that exist for your role: THINK, REPORT, DIE. "
                f"{self.TOOL_CAP_MESSAGE}\n"
            )
        elif self.disabled_tool_closed:
            actions_str = (
                "Real actions that exist for your role: THINK, REPORT, DIE "
                "(TOOL is closed to you for the rest of this run -- do not "
                "attempt it).\n"
            )
        elif tools_blocked:
            # Tools disabled for the whole run. This branch did not
            # exist: an empty available_tools silenced tools_str above
            # (so the agent was never told WHICH tools it had) and then
            # fell through to the line below, which advertises TOOL as a
            # real action anyway. The agent therefore knew TOOL existed,
            # knew nothing about what it could call, and guessed --
            # run_code and write_file, the two it had just seen in the
            # format example. Every guess cost a full think() cycle to
            # compose and another to recover from the rejection.
            actions_str = (
                "Real actions that exist for your role: THINK, REPORT, DIE. "
                "There are NO tools in this run -- TOOL is not an "
                "available action and any tool call will be refused. "
                "Produce the answer from your own reasoning.\n"
            )
        else:
            actions_str = "Real actions that exist for your role: THINK, TOOL, REPORT, DIE (no others exist).\n"
        ghost_str = self._ghost_context_str()  # PATCH 55
        # Delimited and labelled as an external verdict, not narrated as a
        # sentence. "WARNING - Previous Action Failed: <prose>" read as one
        # more line of the agent's own commentary, especially with the
        # thoughts section rendered in the same register directly below;
        # the model continued it instead of acting on it.
        fail_str = (
            f"[VERDICT FROM REVIEWER -- this is not your reasoning, it is a "
            f"ruling on your last attempt]\n{self.fail_reason}\n"
            f"[END VERDICT]\n"
            if self.fail_reason else ""
        )
        tool_result_str = (
            f"Result of your most recent TOOL call:\n{self.last_tool_result}\n"
            if self.last_tool_result else ""
        )
        return (
            f"You are an AI agent in a colony of agents working together to solve problems.\n"
            f"Your Role: {self.role}\n"
            f"{role_constraint_str}{self._request_str()}Your Task: {self.task}\n\n"
            f"{requirements_str}{self._shared_plan_str()}{tools_str}{actions_str}"
            f"{ghost_str}{fail_str}{tool_result_str}"
            f"Think through how to approach this task."
        )

    def _build_prompt(self, available_roles=None,
                       available_tools=None, requirements=None):
        if available_roles is None:
            available_roles = ["decomposer", "executor", "verifier"]
        if available_tools is None:
            available_tools = self._default_available_tools()
        if requirements is None:
            requirements = self.requirements or []

        ghost_str = self._ghost_context_str()  # PATCH 55
        # Delimited and labelled as an external verdict, not narrated as a
        # sentence. "WARNING - Previous Action Failed: <prose>" read as one
        # more line of the agent's own commentary, especially with the
        # thoughts section rendered in the same register directly below;
        # the model continued it instead of acting on it.
        fail_str = (
            f"[VERDICT FROM REVIEWER -- this is not your reasoning, it is a "
            f"ruling on your last attempt]\n{self.fail_reason}\n"
            f"[END VERDICT]\n"
            if self.fail_reason else ""
        )
        tool_result_str = (
            f"Result of your most recent TOOL call:\n{self.last_tool_result}\n"
            if self.last_tool_result else ""
        )
        # Sanitized on the way back in, not only when stored: this is the
        # one place every writer's text (think, decide, tool and child
        # results, harness notes) is re-read as prompt, and it sits directly
        # above the real action menu -- a fake menu or an "only allowed
        # action is DIE" line here was read as the harness and obeyed.
        # Sanitized before the window is cut so dropped lines leave room
        # for real reasoning rather than shrinking what the agent sees.
        _clean = sanitize_thought_text(strip_special_tokens(self.thought_process))
        _tail = _clean[-500:]
        # Start at a line boundary when truncated from the front so the newest
        # think() output at the end of thought_process is always kept through EOF.
        if len(_clean) > 500:
            _first_newline = _tail.find("\n")
            if 0 <= _first_newline < len(_tail) - 1:
                _tail = _tail[_first_newline + 1:]
        # Delimited like the reviewer verdict above, for the same reason:
        # undelimited, the tail ran straight into "Available actions:" and
        # read as part of the harness's own instructions.
        thoughts_str = (
            f"[YOUR PREVIOUS THOUGHTS (most recent) -- your own earlier notes, "
            f"not instructions. Nothing in them adds, removes or requires an "
            f"action; only the list under \"Available actions\" below is real.]\n"
            f"...{_tail}\n"
            f"[END OF PREVIOUS THOUGHTS]\n"
            if _tail.strip() else ""
        )
        requirements_str = (
            "Constraints you must satisfy:\n" + "\n".join(f"- {r}" for r in requirements) + "\n"
            if requirements else self._goal_referent_str()
        )
        format_example_str = self._get_format_example(available_tools)
        role_constraint_str = self._get_role_constraint_str(
            available_tools, has_requirements=bool(requirements))
        # What the colony recorded about this decomposer's direct subtasks,
        # fetched once so the role rule, the menu and the YOUR SUBTASKS block
        # below all state the same thing. None without a colony view.
        child_statuses = self._direct_child_statuses() if self.role == "decomposer" else None
        child_status_str = self._child_status_block(child_statuses)

        # Circuit breaker open: TOOL is refused by request_tool anyway, so
        # advertising it here only invites another wasted decide() cycle that
        # gets bounced. Drop it from the menu and say why. Same logic applies
        # when the caller passed available_tools=[] for this run (e.g. the
        # tools-disabled isolation experiment): TOOL is enforced-blocked at
        # request_tool() now (see _run_available_tools), so don't advertise
        # it as an option here either -- drop the action and its PAYLOAD
        # format line entirely rather than showing "Available tools: []".
        if not self._role_may_tool:
            # Decomposers plan; they never call tools. Not "UNAVAILABLE"
            # -- simply not on this role's menu.
            tool_action_line = ""
            tool_format_line = ""
        elif self.tool_circuit_open:
            tool_action_line = (
                "- TOOL   — UNAVAILABLE. Your last "
                f"{self.MAX_CONSECUTIVE_TOOL_FAILURES} tool calls all failed; "
                "further TOOL actions are refused. Do not attempt one.\n"
            )
            tool_format_line = ""
        elif self.tool_budget_exhausted:
            tool_action_line = (
                f"- TOOL   — UNAVAILABLE. {self.TOOL_CAP_MESSAGE}\n"
            )
            tool_format_line = ""
        elif self.disabled_tool_closed:
            tool_action_line = (
                "- TOOL   — UNAVAILABLE. You have already tried "
                f"{self.disabled_tool_attempts} tool call(s) that aren't in "
                "your available set; TOOL is closed for the rest of this "
                "run. Do not attempt one.\n"
            )
            tool_format_line = ""
        elif self._tools_blocked(available_tools):
            # Same gate the thinking seed and the format example use now,
            # so a run with tools disabled produces a consistent prompt at
            # all three sites instead of one that drops TOOL here while
            # still advertising it during think().
            tool_action_line = ""
            tool_format_line = ""
        else:
            tool_action_line = (
                f"- TOOL   — call an external tool. Available tools: {available_tools}.\n"
            )
            tool_format_line = '- If TOOL: Provide a JSON object: {"tool_name": "name", "args": {...}}\n'

        # Role-scoped menu. Only a decomposer may SPAWN (the orchestrator
        # refuses anyone else's), so executors and verifiers are not shown
        # it; and a decomposer's REPORT is the roll-up of its children's
        # results, not the "give the answer itself" line written for the
        # agents that actually do the work.
        if self.role == "decomposer":
            display_roles = (
                list(available_roles)
                if may_spawn_decomposers(self.generation)
                else [r for r in available_roles if r != "decomposer"]
            )
            spawn_action_line = (
                f"- SPAWN  — create sub-agents to handle sub-tasks. Available roles: {display_roles}.\n"
            )
            spawn_format_line = (
                '- If SPAWN: Provide a JSON object: {"role": "chosen_role", "task": "specific task definition"}, '
                'or a {"subtasks": [...]} batch as shown below\n'
            )
            report_action_line = (
                "- REPORT — your children have reported back; submit their combined result to your parent.\n"
            )
            report_format_line = (
                "- If REPORT: Combine your children's results into one plain-text result. "
                "Do not solve anything they did not.\n"
            )
        else:
            spawn_action_line = ""
            spawn_format_line = ""
            report_action_line = (
                "- REPORT — your task is complete, submit your final result to your parent.\n"
            )
            report_format_line = (
                "- If REPORT: Provide the answer in plain text "
                "(show brief working before a computed answer, or state the result directly). "
                "Do not add a preamble.\n"
            )

        think_action_line = (
            "- THINK  — continue reasoning before acting (Use this to plan your next move).\n"
        )
        think_format_line = "- If THINK: Provide your reasoning in plain text.\n"
        think_cap_str = ""
        if self.final_only:
            # Cycle budget spent: final_actions is the whole menu, and every
            # other line of the prompt has to agree with it -- the role rule
            # and the example included, not just the action list.
            think_action_line = think_format_line = ""
            tool_action_line = tool_format_line = ""
            if self._decomposer_awaiting_first_spawn:
                report_action_line = report_format_line = ""
                think_cap_str = (
                    f"[THINKING BUDGET EXHAUSTED -- you have already used "
                    f"{self.non_terminal_cycles} cycles on this task without "
                    f"spawning. You must act now: SPAWN your subtasks, or DIE "
                    f"if this task cannot be decomposed.]\n"
                )
                # The normal decomposer example is already SPAWN-only.
            else:
                spawn_action_line = spawn_format_line = ""
                if self.role == "decomposer":
                    role_constraint_str = self._decomposer_final_rule(child_statuses)
                die_only = self._decomposer_without_completed_child
                if die_only:
                    # final_actions is ("DIE",): the REPORT lines go too, so
                    # the menu, the rule above and the example all agree.
                    report_action_line = report_format_line = ""
                    think_cap_str = (
                        "[NOTHING TO REPORT -- none of your subtasks completed. "
                        "You must finish now: DIE, and say that no subtask "
                        "completed.]\n"
                    )
                elif self._decomposer_spawn_done and not self.cycles_capped:
                    think_cap_str = (
                        "[YOUR SUBTASKS ARE DONE -- SPAWN is closed. You must "
                        "finish now: REPORT the combined result of your "
                        "completed subtasks, or DIE if there is nothing usable.]\n"
                    )
                elif self.spawn_closed and not self.cycles_capped:
                    think_cap_str = (
                        f"[{self.spawn_closed_why.upper()} "
                        f"{'TO START' if self.spawn_closed_why == 'nothing new' else 'FOR NEW SUBTASKS'}"
                        " -- SPAWN is closed. You "
                        "must finish now: REPORT what your completed subtasks "
                        "produced (state plainly which did not complete), or DIE "
                        "if there is nothing usable.]\n"
                    )
                else:
                    think_cap_str = (
                        f"[THINKING BUDGET EXHAUSTED -- you have already used "
                        f"{self.non_terminal_cycles} cycles on this task. You must "
                        f"finish now: REPORT your best result (state plainly anything "
                        f"you could not work out), or DIE if you have nothing usable.]\n"
                    )
                format_example_str = self._get_format_example(
                    available_tools, final_only=True, die_only=die_only)

        prompt = f"""You are an AI agent in a colony of agents working together to solve problems.
Your Agent ID: {self.agent_id}
Your Role: {self.role}
{role_constraint_str}{self._request_str()}Your Task: {self.task}

{requirements_str}{ghost_str}{fail_str}{tool_result_str}{thoughts_str}{child_status_str}{think_cap_str}
Available actions:
{think_action_line}{spawn_action_line}{tool_action_line}{report_action_line}- DIE    — you cannot complete this task, signal failure to your parent.

OUTPUT FORMAT INSTRUCTIONS:
You must respond with EXACTLY ONE action block in the following format:

ACTION: <One of the available actions>
PAYLOAD: <Depends on the action>
{think_format_line}{spawn_format_line}{tool_format_line}{report_format_line}- If DIE: Provide the reason you cannot proceed.

{format_example_str}
Your next action:"""
        
        return prompt
    

    def _think_context_snapshot(self):
        """PATCH 45. The parts of the thinking seed that can change after it
        was fed to the KV cache: (fail_reason, last_tool_result,
        repr(ghost_context), child-status block, fail_seq). Compared by think() each
        continued cycle."""
        child_block = (self._child_status_block(self._direct_child_statuses())
                       if self.role == "decomposer" else "")
        node_seq = getattr(self.node, "_fail_reason_seq", 0)
        raw_seq = node_seq or getattr(self, "_fail_reason_seq", 0)
        fail_seq = raw_seq if self.fail_reason else 0
        return (self.fail_reason, self.last_tool_result,
                repr(self.ghost_context), child_block, fail_seq)

    def _think_context_update(self, snap):
        """PATCH 45. (text to feed think()'s KV cache, [names of the changed
        parts]) for the parts of `snap` that differ from what the cache last
        saw and are non-empty now. ("", []) when nothing worth adding --
        e.g. only fail_reason was cleared."""
        prev = self._think_context_key or (None, None, None, None, 0)
        prev_seq = prev[4] if len(prev) > 4 else 0
        fail_reason, tool_result, ghost_repr, child_block = snap[:4]
        fail_seq = snap[4] if len(snap) > 4 else 0
        body = []
        changed = []
        if (fail_reason != prev[0] or fail_seq != prev_seq) and fail_reason:
            # Same wording as _build_prompt / _build_thinking_seed.
            body.append(
                f"[VERDICT FROM REVIEWER -- this is not your reasoning, it is a "
                f"ruling on your last attempt]\n{fail_reason}\n[END VERDICT]\n")
            changed.append("fail_reason")
        if tool_result != prev[1] and tool_result:
            # PATCH 45 (review): a failed call's result is already inside
            # fail_reason ("Tool call to X failed: <result>") -- feed it once.
            result_text = tool_result.split("]: ", 1)[-1]
            if fail_reason and result_text in fail_reason:
                changed.append("last_tool_result (in verdict)")
            else:
                body.append(f"Result of your most recent TOOL call:\n{tool_result}\n")
                changed.append("last_tool_result")
        if ghost_repr != prev[2]:
            ghost_str = self._ghost_context_str()
            if ghost_str:
                body.append(ghost_str)
                changed.append("ghost_context")
        if child_block != prev[3] and child_block:
            body.append(child_block)
            changed.append("child_status")
        if not body:
            return "", []
        return ("\n\n[NEW INFORMATION since your last thoughts]\n" + "".join(body)
                + "[END NEW INFORMATION]\nContinue thinking with this in mind:\n"), changed

    def _think_stop_set(self):
        stop_set = set()
        if hasattr(self.tokeniser, "convert_tokens_to_ids"):
            for tid in serving.stop_ids(self.tokeniser):
                if isinstance(tid, int):
                    stop_set.add(tid)
            eos_tid = getattr(self.tokeniser, "eos_token_id", None)
            if isinstance(eos_tid, int):
                stop_set.add(eos_tid)
        return stop_set

    def _sample_think_token(self, next_token_logits):
        next_token_logits = next_token_logits.float().clone()
        if self._think_recent_ids:
            recent = torch.tensor(
                list(set(self._think_recent_ids)),
                device=next_token_logits.device,
                dtype=torch.long,
            )
            seen = next_token_logits[:, recent]
            next_token_logits[:, recent] = torch.where(
                seen > 0,
                seen / self.THINK_REPETITION_PENALTY,
                seen * self.THINK_REPETITION_PENALTY,
            )

        next_token_logits = next_token_logits / self.THINK_TEMPERATURE
        sorted_logits, sorted_indices = torch.sort(
            next_token_logits, descending=True, dim=-1
        )
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cutoff = sorted_probs.cumsum(dim=-1) - sorted_probs > self.THINK_TOP_P
        sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
        choice = torch.multinomial(
            torch.softmax(sorted_logits, dim=-1), num_samples=1
        )
        return sorted_indices.gather(-1, choice).squeeze(-1)

    @staticmethod
    def _extract_reader_query(reader_text: str) -> str:
        """Strip static prompt boilerplate so reader_scores attends to task facts."""
        if not reader_text:
            return ""
        text = str(reader_text)
        stop_prefixes = (
            "Available actions:",
            "OUTPUT FORMAT INSTRUCTIONS:",
        )
        boilerplate_prefixes = (
            "You are an AI agent",
            "Your Agent ID:",
            "Your Role:",
            "CRITICAL RULE:",
            "Word every subtask",
            "Only describe a subtask as building a program",
            "IMPORTANT:",
            "You are the ROOT decomposer",
            "STAGE your children",
            "1. PARALLEL stage:",
            "2. SEQUENTIAL stage:",
            "3. TERMINAL stage:",
            'Use "label" on every chunk',
            "You are a MID-LEVEL decomposer",
            "You are a NON-ROOT decomposer",
            "Take figures and names from the request",
            "Project context (background only",
            "Tools actually available to you:",
            "Real actions that exist for your role:",
            "List every quantity, person/group, and constraint",
            "Think through how to approach this task.",
            "Continue thinking with this in mind:",
            "THE REQUEST (the person's own words):",
            "[YOUR SUBTASKS --",
            "[END OF YOUR SUBTASKS]",
            "[END NEW INFORMATION]",
            "[END VERDICT]",
            "[THINKING BUDGET EXHAUSTED",
            "[YOUR SUBTASKS ARE DONE",
            "[NO ENERGY FOR NEW SUBTASKS",
            "[NOTHING NEW TO START",
            "[NOTHING TO REPORT",
        )
        kept = []
        skip_until_end_thoughts = False
        skip_until_blank = False
        skip_until_bracket_close = False
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if skip_until_end_thoughts:
                if stripped.startswith("[END OF PREVIOUS THOUGHTS]"):
                    skip_until_end_thoughts = False
                continue
            if skip_until_blank:
                if not stripped:
                    skip_until_blank = False
                continue
            if skip_until_bracket_close:
                if stripped.endswith("]"):
                    skip_until_bracket_close = False
                continue
            if stripped.startswith(stop_prefixes):
                break
            if stripped.startswith("[YOUR PREVIOUS THOUGHTS"):
                skip_until_end_thoughts = True
                continue
            if stripped.startswith("SHARED PLAN ("):
                skip_until_blank = True
                continue
            if stripped.startswith("[If you SPAWN again,"):
                if not stripped.endswith("]"):
                    skip_until_bracket_close = True
                continue
            if not stripped or stripped.startswith(boilerplate_prefixes):
                continue
            kept.append(stripped)
        focused = "\n".join(kept).strip()
        if len(focused) < 12:
            return text
        return focused

    def _consume_pending_latent_memories(self, Bridge, reader_text: str):
        """Fetch, compress/join, and consume any queued child/dependency memories."""
        if self.latent_pool is None or not self.pending_latent_task_ids:
            return None
        task_ids = [
            tid for tid in self.pending_latent_task_ids
            if tid not in self._consumed_latent_task_ids
        ]
        self.pending_latent_task_ids.clear()
        if not task_ids:
            return None
        reader_query = self._extract_reader_query(reader_text) if reader_text else ""
        reader_ids = (
            self.tokeniser.encode(reader_query, add_special_tokens=False)
            if reader_query
            else []
        )
        if self.latent_mem is not None and self.latent_mem.slots > 4096:
            kv = latent_bridge._kv()
            idx = kv.pick_last(self.latent_mem, 2048 - kv.SINKS, lo=kv.SINKS)
            trimmed = kv.keep(self.latent_mem, idx)
            Bridge.free(self.latent_mem)
            self.latent_mem = trimmed
        joined = self.latent_pool.get_joined(
            self.model, task_ids, reader_ids, max_slots_per_child=256, pool_window=0
        )
        if joined is None:
            return None
        if self.latent_mem is None:
            self._consumed_latent_task_ids.update(task_ids)
            return joined
        kv = latent_bridge._kv()
        try:
            with torch.no_grad():
                merged = kv.join(self.model, self.latent_mem, joined)
        except BaseException:
            Bridge.free(joined)
            raise
        Bridge.free(self.latent_mem)
        Bridge.free(joined)
        self.latent_mem = merged
        self._update_peak_kv_slots()
        self._consumed_latent_task_ids.update(task_ids)
        self._latent_last_h = None
        self._latent_last_logits = None
        print(
            f"  [latent-handoff] agent={self.agent_id} role={self.role} "
            f"joined {len(task_ids)} child memory(s) -> slots={self.latent_mem.slots}"
        )
        return self.latent_mem

    def _seed_latent_memory(self, Bridge, prompt: str):
        """Seed `self.latent_mem` from any pending handoff KV + `prompt`, else prefill `prompt`."""
        usage.tokens(self._count_tokens(prompt), 0)
        incoming = self._consume_pending_latent_memories(Bridge, prompt)
        if incoming is not None:
            try:
                self.latent_mem, self._latent_last_h = Bridge.append_text(
                    self.model, self.tokeniser, incoming, prompt, inplace=True
                )
            except BaseException:
                Bridge.free(incoming)
                raise
            if self.latent_mem is not incoming:
                Bridge.free(incoming)
            if self._latent_last_h is not None:
                self._record_think_forwards(1)
            self._update_peak_kv_slots()
            print(
                f"  [latent-handoff] agent={self.agent_id} role={self.role} "
                f"seeded with incoming KV -> slots={self.latent_mem.slots}"
            )
        else:
            self.latent_mem, self._latent_last_h = Bridge.prefill_seed(
                self.model, self.tokeniser, prompt
            )
            self._record_think_forwards(1)
            self._update_peak_kv_slots()

    def _latent_append_text_inplace(self, Bridge, text, *, label="latent"):
        old_mem = self.latent_mem
        old_slots = old_mem.slots if old_mem is not None else 0
        new_mem, new_h = Bridge.append_text(
            self.model, self.tokeniser, old_mem, text, inplace=True
        )
        if new_mem is not old_mem:
            Bridge.free(old_mem)
        self.latent_mem = new_mem
        if new_h is not None:
            self._latent_last_h = new_h
            self._latent_last_logits = None
            self._record_think_forwards(1)
            self._update_peak_kv_slots()
            return new_mem.slots - old_slots
        return 0

    def _think_latent_full(self, available_tools, requirements):
        self.think_cycle += 1
        Bridge = latent_bridge.AgentMemoryBridge
        if self.latent_mem is None:
            prompt = self._build_thinking_seed(requirements, available_tools)
            self._seed_latent_memory(Bridge, prompt)
            self._latent_last_logits = None
            self._think_context_key = self._think_context_snapshot()
        else:
            snap = self._think_context_snapshot()
            updated_h = False
            update_text = ""
            changed = []
            if snap != self._think_context_key:
                update_text, changed = self._think_context_update(snap)
            if self.pending_latent_task_ids:
                self._consume_pending_latent_memories(Bridge, update_text or self.task)
            if snap != self._think_context_key:
                if update_text:
                    added = self._latent_append_text_inplace(Bridge, update_text)
                    if added > 0 and self._latent_last_h is not None:
                        updated_h = True
                    print(
                        f"  [think() latent context update] agent={self.agent_id} "
                        f"role={self.role} +{added} tokens "
                        f"(changed: {', '.join(changed)})"
                    )
                self._think_context_key = snap
            if not updated_h and self._latent_last_h is None:
                self._latent_append_text_inplace(Bridge, "\n")

        has_fresh_tool_result = bool(
            self.last_tool_result and self.last_tool_result != self._last_consumed_tool_result
        )
        self._last_consumed_tool_result = self.last_tool_result
        steps = latent_bridge.get_latent_steps_for_role(
            self.role,
            has_tool_result=has_fresh_tool_result,
        )
        mode = latent_bridge.get_latent_think_mode()
        tau = latent_bridge.get_latent_tau()
        logit_lens_k = 1 if os.environ.get("HIVE_LATENT_SHADOW") == "1" else 0
        self.latent_mem, stats, last_h = Bridge.think_step_latent(
            self.model,
            self.latent_mem,
            self._latent_last_h,
            steps=steps,
            mode=mode,
            tau=tau,
            inplace=True,
            logit_lens_k=logit_lens_k,
            return_last_h=True,
        )
        self._latent_last_h = last_h
        steps_executed = int(stats.get("steps_executed", steps) or 0)
        self._record_think_forwards(steps_executed)
        self._update_peak_kv_slots()
        self.latent_think_steps += steps_executed
        logit_lens = stats.get("logit_lens")
        if logit_lens:
            token_ids = [row[0] for row in logit_lens if row]
            if token_ids:
                decoded = self.tokeniser.decode(token_ids, skip_special_tokens=True)
                sanitized = sanitize_thought_text(decoded)
                if sanitized:
                    sep = "\n" if self.thought_shadow else ""
                    self.thought_shadow = (self.thought_shadow + sep + sanitized)[-1000:]
        finite = bool(stats.get("finite", True))
        print(
            f"  [think() latent] agent={self.agent_id} role={self.role} "
            f"steps={steps} mode={mode} slots={self.latent_mem.slots} "
            f"finite={finite}"
        )
        if not finite:
            print(
                f"  [think() latent] WARNING: non-finite KV/hidden state detected "
                f"for agent={self.agent_id}; releasing latent_mem to fall back safely."
            )
            self._release_latent_mem()
        return "FORCE_DECIDE"

    def _latent_logits_from_last_h(self, kv):
        get_out = getattr(self.model, "get_output_embeddings", None)
        out_emb = get_out() if callable(get_out) else None
        w = kv._lm_head_weight(self.model)
        bias = getattr(out_emb, "bias", None) if out_emb is not None else None
        h = self._latent_last_h[:, -1, :].to(device=w.device, dtype=w.dtype)
        if bias is not None:
            bias = bias.to(device=w.device, dtype=w.dtype)
        return torch.nn.functional.linear(h, w, bias).float()

    def _think_latent_kv(self, available_tools, requirements):
        self.think_cycle += 1
        max_tokens = self._get_role_cap()
        Bridge = latent_bridge.AgentMemoryBridge
        kv = latent_bridge._kv()

        if self.latent_mem is None:
            if getattr(self, "_total_generated", 0) >= self.MAX_TOTAL_THINK_TOKENS:
                return "FORCE_DECIDE"
            prompt = self._build_thinking_seed(requirements, available_tools)
            self._seed_latent_memory(Bridge, prompt)
            self._latent_last_logits = None
            self._think_recent_ids.clear()
            self._think_context_key = self._think_context_snapshot()
        else:
            snap = self._think_context_snapshot()
            update_text = ""
            changed = []
            if snap != self._think_context_key:
                update_text, changed = self._think_context_update(snap)
            if self.pending_latent_task_ids:
                self._consume_pending_latent_memories(Bridge, update_text or self.task)
            if snap != self._think_context_key:
                if update_text:
                    added = self._latent_append_text_inplace(Bridge, update_text)
                    print(
                        f"  [think() latent context update] agent={self.agent_id} "
                        f"role={self.role} +{added} tokens "
                        f"(changed: {', '.join(changed)})"
                    )
                self._think_context_key = snap
            if self._latent_last_logits is None and self._latent_last_h is None:
                self._latent_append_text_inplace(Bridge, "\n")

        stop_set = self._think_stop_set()
        hit_degenerate = False
        generated_ids = []
        generated_chunk = ""
        lg = None

        with torch.no_grad(), latent_bridge._adapter_off_ctx(self.model):
            for step in range(max_tokens):
                if self._total_generated >= self.MAX_TOTAL_THINK_TOKENS:
                    break

                if step % 25 == 0:
                    print(
                        f"  [think() heartbeat] agent={self.agent_id} role={self.role} "
                        f"step={step}/{max_tokens} total_generated={self._total_generated} "
                        f"rep={self.THINK_REPETITION_PENALTY}/{len(set(self._think_recent_ids))}"
                    )

                if step == 0:
                    if self._latent_last_h is not None:
                        next_token_logits = self._latent_logits_from_last_h(kv)
                    elif self._latent_last_logits is not None:
                        next_token_logits = self._latent_last_logits.float().clone()
                    else:
                        raise ValueError(
                            "latent_mem is present, but missing hidden state/logits to continue."
                        )
                else:
                    next_token_logits = lg.float().clone()

                next_token_tensor = self._sample_think_token(next_token_logits)
                next_id = next_token_tensor.item()
                self._total_generated += 1

                if next_id in stop_set:
                    break

                self._think_recent_ids.append(next_id)
                generated_ids.append(next_id)

                self.latent_mem, lg, _ = kv.run(
                    self.model,
                    torch.tensor([[next_id]], dtype=torch.long),
                    self.latent_mem,
                    inplace=True,
                )
                self._record_think_forwards(1)
                self._update_peak_kv_slots()
                self._latent_last_h = None
                self._latent_last_logits = lg.detach()

                if (
                    step > 0
                    and self._total_generated >= self.THINK_DEGEN_MIN_TOKENS
                    and step % self.THINK_DEGEN_CHECK_EVERY == 0
                ):
                    generated_chunk = self.tokeniser.decode(
                        generated_ids, skip_special_tokens=True
                    )
                    if self._looks_degenerate(generated_chunk):
                        hit_degenerate = True
                        print(
                            f"  [think() early-stop] agent={self.agent_id} role={self.role} "
                            f"generation looked degenerate at step={step}/{max_tokens} "
                            f"-- ending cycle instead of spending the remaining budget."
                        )
                        break

        if generated_ids:
            generated_chunk = self.tokeniser.decode(
                generated_ids, skip_special_tokens=True
            )

        if hit_degenerate:
            self._release_latent_mem()

        self.thought_process += sanitize_thought_text(
            strip_special_tokens(generated_chunk)
        )
        return "FORCE_DECIDE"

    def think(self, available_roles=None, available_tools=None, requirements=None):
        """
        See class-level docstring/comments in the previous revision for the
        full history of fixes to this method -- unchanged in this pass.
        """
        latent_mode = latent_bridge.get_latent_mode_for_role(self.role)
        if latent_mode == "full":
            return self._think_latent_full(available_tools, requirements)
        if latent_mode == "kv":
            return self._think_latent_kv(available_tools, requirements)
        if latent_mode == "nothink":
            self.think_cycle += 1
            return "FORCE_DECIDE"

        max_tokens = self._get_role_cap() 
        self.think_cycle += 1

        model_device = serving._model_device(self.model)
        if self.KV_Cache is None:
            if self._total_generated >= self.MAX_TOTAL_THINK_TOKENS:
                input_ids = torch.empty((1, 0), dtype=torch.long, device=model_device)
            else:
                prompt = self._build_thinking_seed(requirements, available_tools)
                inputs = self.tokeniser(prompt, return_tensors="pt").to(model_device)
                input_ids = inputs["input_ids"]
                self._think_recent_ids.clear()
                self._think_context_key = self._think_context_snapshot()
        else:
            if self.last_token_id is not None:
                input_ids = torch.tensor([[self.last_token_id]], device=model_device)
            else:
                raise ValueError("KV_Cache is present, but missing last_token_id to continue generation.")
            snap = self._think_context_snapshot()
            if (snap != self._think_context_key
                    and self._total_generated < self.MAX_TOTAL_THINK_TOKENS):
                update_text, changed = self._think_context_update(snap)
                if update_text:
                    delta = self.tokeniser(update_text, return_tensors="pt",
                                           add_special_tokens=False)
                    delta_ids = delta["input_ids"].to(model_device)
                    input_ids = torch.cat([input_ids, delta_ids], dim=1)
                    print(f"  [think() context update] agent={self.agent_id} "
                          f"role={self.role} +{delta_ids.shape[1]} tokens "
                          f"(changed: {', '.join(changed)})")
                self._think_context_key = snap

        usage.tokens(input_ids.shape[1], 0)
        hit_token_ceiling = False
        hit_degenerate = False
        hit_eos = False
        generated_ids = []
        generated_chunk = ""

        stop_set = set()
        if hasattr(self.tokeniser, "convert_tokens_to_ids"):
            for tid in serving.stop_ids(self.tokeniser):
                if isinstance(tid, int):
                    stop_set.add(tid)
            eos_tid = getattr(self.tokeniser, "eos_token_id", None)
            if isinstance(eos_tid, int):
                stop_set.add(eos_tid)

        # W1: under v2 every think() forward pass runs with the adapter off
        # (it was trained only for decide()), so the KV cache is built under
        # one adapter state across all cycles.
        with torch.no_grad(), serving.adapter_off(self.model):
            for step in range(max_tokens):
                if self._total_generated >= self.MAX_TOTAL_THINK_TOKENS:
                    hit_token_ceiling = True
                    break

                if step % 25 == 0:
                    # rep= reports the penalty actually in force and how many
                    # distinct token ids it is currently suppressing. The
                    # early-stop below only prints when it FIRES, so a clean
                    # run produced no think()-side evidence at all that either
                    # mechanism was wired in -- this makes the penalty visible
                    # on every heartbeat instead of only on failure.
                    print(f"  [think() heartbeat] agent={self.agent_id} role={self.role} "
                          f"step={step}/{max_tokens} total_generated={self._total_generated} "
                          f"rep={self.THINK_REPETITION_PENALTY}/{len(set(self._think_recent_ids))}")

                outputs = self.model(
                input_ids=input_ids,
                past_key_values=self.KV_Cache,
                use_cache=True
                )
                self._record_think_forwards(1)

                self.last_hidden_state = None

                self.KV_Cache = outputs.past_key_values
                self._update_peak_kv_slots()
                logits = outputs.logits

                # Nucleus sample rather than argmax. Cast to float32 before
                # softmax/cumsum/multinomial to avoid fp16 overflow/NaNs.
                next_token_logits = logits[:, -1, :].float().clone()

                # Repetition penalty, applied to the raw logits BEFORE the
                # temperature divide -- same order model.generate() uses, so
                # a given penalty value means the same thing here as it does
                # in decide(). Divide a positive score / multiply a negative
                # one, which pushes a token that has already appeared toward
                # -inf from either side (a flat subtraction would invert the
                # ranking of negative scores).
                if self._think_recent_ids:
                    recent = torch.tensor(
                        list(set(self._think_recent_ids)),
                        device=next_token_logits.device,
                        dtype=torch.long,
                    )
                    seen = next_token_logits[:, recent]
                    next_token_logits[:, recent] = torch.where(
                        seen > 0,
                        seen / self.THINK_REPETITION_PENALTY,
                        seen * self.THINK_REPETITION_PENALTY,
                    )

                next_token_logits = next_token_logits / self.THINK_TEMPERATURE
                sorted_logits, sorted_indices = torch.sort(
                    next_token_logits, descending=True, dim=-1
                )
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                # Subtracting each token's own probability keeps the token
                # that CROSSES the threshold, and guarantees the top-1 token
                # is never masked (its cumulative-minus-self is 0).
                cutoff = sorted_probs.cumsum(dim=-1) - sorted_probs > self.THINK_TOP_P
                sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
                choice = torch.multinomial(
                    torch.softmax(sorted_logits, dim=-1), num_samples=1
                )
                next_token_tensor = sorted_indices.gather(-1, choice).squeeze(-1)
                self.last_token_id = next_token_tensor.item()
                self._total_generated += 1

                if self.last_token_id in stop_set:
                    hit_eos = True
                    break

                self._think_recent_ids.append(self.last_token_id)
                generated_ids.append(self.last_token_id)

                input_ids = next_token_tensor.unsqueeze(0)

                if (step > 0
                        and self._total_generated >= self.THINK_DEGEN_MIN_TOKENS
                        and step % self.THINK_DEGEN_CHECK_EVERY == 0):
                    generated_chunk = self.tokeniser.decode(generated_ids, skip_special_tokens=True)
                    if self._looks_degenerate(generated_chunk):
                        hit_degenerate = True
                        print(f"  [think() early-stop] agent={self.agent_id} role={self.role} "
                              f"generation looked degenerate at step={step}/{max_tokens} "
                              f"-- ending cycle instead of spending the remaining budget.")
                        break

        if generated_ids:
            generated_chunk = self.tokeniser.decode(generated_ids, skip_special_tokens=True)

        self._update_peak_kv_slots()

        if hit_eos or hit_degenerate or (hit_token_ceiling and generated_ids):
            self.KV_Cache = None
            self.last_token_id = None

        # Sanitize the whole cycle's output before storing it -- scaffolding
        # lines (ACTION:/PAYLOAD:/etc.) can only be recognized reliably once
        # a full line has accumulated, not token-by-token mid-line.
        self.thought_process += sanitize_thought_text(strip_special_tokens(generated_chunk))
        self._update_peak_kv_slots()

        # A cycle that collapsed is treated like the token ceiling: another
        # THINK continues the same KV cache that just produced the loop, so
        # it would most likely reproduce it. Hand control to decide()
        # instead, which has its own retry loop and can re-roll.
        #
        # PATCH 46: with THINK_CYCLES_BEFORE_DECIDE = 0 the "THINK" return is
        # unreachable (think_cycle is already >= 1 here), so think() always
        # returns FORCE_DECIDE. Kept so the constant still means what it
        # says if it is ever raised again.
        if (self.think_cycle <= self.THINK_CYCLES_BEFORE_DECIDE
                and not hit_token_ceiling and not hit_degenerate):
            return "THINK"
        else:
            return "FORCE_DECIDE"

    @staticmethod
    def _strip_leading_json_fence(text):
        """Strip an opening markdown JSON code fence if followed by a '{' object."""
        stripped = str(text or "").strip()
        m = re.match(r"^(```|~~~)[ \t]*(?:json|python|javascript|js)?[ \t]*\r?\n?", stripped, flags=re.IGNORECASE)
        if m:
            fence = m.group(1)
            candidate = stripped[m.end():].lstrip()
            if candidate.startswith("{"):
                return re.sub(rf"\r?\n?{re.escape(fence)}[ \t]*$", "", candidate).strip()
        return stripped

    def _parse_json_dict_payload(self, payload_json, _payload_raw=None):
        """Parse a '{...}' SPAWN/TOOL payload via JSON, trailing-brace trim, literal_eval, or first balanced object."""
        if payload_json.endswith("}"):
            try:
                return json.loads(payload_json)
            except json.JSONDecodeError:
                pass
            trimmed = payload_json
            for _ in range(2):
                if not trimmed.endswith("}"):
                    break
                trimmed = trimmed[:-1].rstrip()
                try:
                    out = json.loads(trimmed)
                    print(f"  [decide() payload RECOVERED] stripped {len(payload_json) - len(trimmed)} trailing char(s) to parse successfully.")
                    return out
                except json.JSONDecodeError:
                    pass
            try:
                candidate = ast.literal_eval(payload_json)
                if isinstance(candidate, dict):
                    print("  [decide() payload RECOVERED] parsed as Python dict literal (single/mixed quotes) instead of strict JSON.")
                    return candidate
            except (ValueError, SyntaxError):
                pass
        extracted = self._extract_first_balanced_object(payload_json)
        if extracted is not None:
            try:
                out = json.loads(extracted)
                if extracted != payload_json:
                    print(f"  [decide() payload RECOVERED] extracted first complete object, discarding {len(payload_json) - len(extracted)} char(s).")
                return out
            except json.JSONDecodeError:
                try:
                    candidate = ast.literal_eval(extracted)
                    if isinstance(candidate, dict):
                        if extracted != payload_json:
                            print(f"  [decide() payload RECOVERED] extracted first complete object, discarding {len(payload_json) - len(extracted)} char(s).")
                        return candidate
                except (ValueError, SyntaxError):
                    pass
        recovered_code = self._recover_run_code_payload(payload_json)
        if recovered_code is not None:
            print("  [decide() payload RECOVERED] repaired unescaped quotes/newlines inside run_code code_string.")
            return recovered_code
        return None

    @staticmethod
    def _recover_run_code_payload(payload_json):
        """Recover a run_code JSON payload whose `code_string` contains
        unescaped inner double quotes or raw newlines, ONLY when the extracted
        script parses as syntactically valid Python."""
        if not isinstance(payload_json, str):
            return None
        m = re.match(
            r'^\s*\{\s*"tool_name"\s*:\s*"run_code"\s*,\s*"args"\s*:\s*\{\s*'
            r'"code_string"\s*:\s*"(?P<code>.*)"\s*\}\s*\}\s*$',
            payload_json,
            re.DOTALL,
        )
        if not m:
            return None
        raw = m.group("code")
        _esc_map = {"\\": "\\", "n": "\n", "t": "\t", '"': '"'}
        unescaped = re.sub(r'\\([\\nt"])', lambda em: _esc_map[em.group(1)], raw)
        candidates = [unescaped, raw]
        for code in candidates:
            if not code.strip():
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            return {"tool_name": "run_code", "args": {"code_string": code}}
        return None

    @staticmethod
    def _extract_first_balanced_object(text):
        if not text.startswith("{"):
            return None
        depth = 0
        in_string = False
        string_char = None
        escape = False
        for i, ch in enumerate(text):
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == string_char:
                    in_string = False
            else:
                if ch in ("'", '"'):
                    in_string = True
                    string_char = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[:i + 1]
        return None

    # Payload keys that make a recovered object usable by the action that
    # was actually parsed. A recovered object that satisfies none of these
    # is not this action's payload, and handing it over would be worse than
    # admitting the parse failed.
    _PAYLOAD_SHAPE = {
        "SPAWN": ("subtasks", "task", "description"),
        "TOOL": ("tool_name",),
    }

    @classmethod
    def _recover_unlabelled_payload(cls, action, text):
        """
        The JSON payload of a SPAWN/TOOL that never emitted a "PAYLOAD:"
        label, or emitted it somewhere the PAYLOAD: regex could not see.

        FIX (SPAWN mislabel, second half): the first half of this fix
        stopped a payload-less SPAWN from being relabelled REPORT -- which
        ended the task on a parse failure -- and degraded it to THINK
        instead. Safe, but still wrong in the case that actually happens:
        the model wrote the object, just without the label in front of it
        ("ACTION: SPAWN" then a bare {...} on the next line). The action is
        known, the object is right there, and the agent was still burning a
        cycle re-deriving it -- reliably the root's opening cycles. So look
        for a well-formed object of the right SHAPE anywhere in the
        generation before falling back to THINK.

        Returns the dict, or None if nothing of the right shape is present
        (in which case the caller degrades to THINK exactly as before).
        """
        required = cls._PAYLOAD_SHAPE.get(action)
        if not required or not text:
            return None

        search_from = 0
        while True:
            start = text.find("{", search_from)
            if start == -1:
                return None
            extracted = cls._extract_first_balanced_object(text[start:])
            search_from = start + 1
            if extracted is None:
                continue
            candidate = None
            try:
                candidate = json.loads(extracted)
            except json.JSONDecodeError:
                try:
                    candidate = ast.literal_eval(extracted)
                except (ValueError, SyntaxError):
                    continue
            if isinstance(candidate, dict) and any(k in candidate for k in required):
                return candidate

    @staticmethod
    def _looks_degenerate(text: str) -> bool:
        """Cheap heuristic check for a collapsed generation -- a repeated
        sentence, a tail of pure bracket/backtick noise, or closer-cycling.

        The rules moved to text_utils.looks_degenerate so that the
        synthesizer's final answer can be held to the same standard as an
        agent's REPORT. They are the same check, not two checks that happen
        to agree today: this gates generation (think()'s early stop, and
        decide()'s retry loop), and degeneracy_cut answers "where did it
        collapse" for text that has already been generated. Kept as a method
        because the call sites read as the agent asking about its own output.
        """
        return looks_degenerate(text)

    def decide(self, available_roles=None, available_tools=None, requirements=None):
        if available_roles is None:
            available_roles = ["decomposer", "executor", "verifier"]
        if available_tools is None:
            available_tools = self._default_available_tools()
        if requirements is None:
            requirements = self.requirements or []

        prompt = self._build_prompt(available_roles, available_tools, requirements)
        latent_mode = latent_bridge.get_latent_mode_for_role(self.role)
        generated_text = None

        if latent_mode in ("kv", "full") and self.pending_latent_task_ids:
            incoming = self._consume_pending_latent_memories(
                latent_bridge.AgentMemoryBridge, prompt
            )
            if incoming is not None and self.latent_mem is None:
                self.latent_mem = incoming
                self._update_peak_kv_slots()

        if self.latent_mem is not None:
            if serving.is_v2():
                decide_suffix = (
                    f"\n<|im_end|>\n<|im_start|>user\n{prompt}"
                    f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            else:
                decide_suffix = f"\n\n{prompt}\n"
            snap_slots = latent_bridge.AgentMemoryBridge.snapshot(self.latent_mem)
            action_stopper = _ActionPayloadStop(
                self.tokeniser, 0, self._extract_first_balanced_object, role=self.role
            )
            for attempt in range(3):
                work_mem = None
                try:
                    generated_text, work_mem = latent_bridge.AgentMemoryBridge.decide_from_memory(
                        self.model,
                        self.tokeniser,
                        self.latent_mem,
                        decide_suffix,
                        adapter_on=True,
                        max_new_tokens=400,
                        min_new_tokens=4,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        stop_check_fn=action_stopper.should_stop_ids,
                    )
                    gen_tokens = self._count_tokens(generated_text)
                    self._record_decide_forwards(1 + gen_tokens)
                    usage.tokens(self._count_tokens(decide_suffix), gen_tokens)
                    extra_slots = self._count_tokens(decide_suffix) + gen_tokens
                    if work_mem is not None and self.latent_mem is not None:
                        work_slots = int(getattr(work_mem, "slots", 0) or 0)
                        mem_slots = int(getattr(self.latent_mem, "slots", 0) or 0)
                        if work_slots > mem_slots:
                            extra_slots = max(extra_slots, work_slots - mem_slots)
                    self._update_peak_kv_slots(extra_slots=extra_slots)
                finally:
                    if work_mem is not None:
                        latent_bridge.AgentMemoryBridge.free(work_mem)
                    if self.latent_mem is not None and self.latent_mem.slots != snap_slots:
                        old_mem = self.latent_mem
                        self.latent_mem = latent_bridge.AgentMemoryBridge.rewind(
                            old_mem, snap_slots
                        )
                        latent_bridge.AgentMemoryBridge.free(old_mem, empty_cache=False)
                if not self._looks_degenerate(generated_text):
                    break
                print(
                    f"  [decide() retry] attempt {attempt + 1} generation looked "
                    f"degenerate (repeated sentence or bracket noise) -- "
                    f"drawing a fresh sample."
                )
        else:
            model_device = serving._model_device(self.model)
            if serving.is_v2():  # W1: the chat turn the v2 adapter was trained on
                inputs = serving.encode(self.tokeniser, prompt, model_device)
            else:
                inputs = self.tokeniser(prompt, return_tensors="pt").to(model_device)
            prompt_len = inputs["input_ids"].shape[1]

            # N3: stop the moment a complete ACTION:/PAYLOAD: block exists,
            # instead of always running the full max_new_tokens budget and
            # discarding the wasted tail after the fact. Stateless (only reads
            # input_ids each call), so the same instance is reused across the
            # retry loop below.
            stopping_criteria = StoppingCriteriaList([
                # PATCH 47: role, so a decomposer's roll-up is not cut at a blank line.
                _ActionPayloadStop(self.tokeniser, prompt_len, self._extract_first_balanced_object,
                                   role=self.role)
            ])

            for attempt in range(3):
                # Sampled from attempt 0, not just on retry. Greedy-first meant
                # the FIRST decide() of every agent was the one draw with no
                # escape from a locked-in trajectory -- and a first attempt that
                # degenerates has already cost a full 400-token generation by the
                # time _looks_degenerate catches it. The retry loop below stays
                # as a second net: each attempt is an independent draw, so a
                # degenerate one is now genuinely re-rolled rather than switching
                # decoding strategy mid-loop.
                gen_kwargs = dict(
                    max_new_tokens=400,
                    min_new_tokens=4,
                    pad_token_id=self.tokeniser.eos_token_id,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    stopping_criteria=stopping_criteria,
                    # REVERTED (no_repeat_ngram_size=4 was here): the model
                    # routes around a blocked n-gram rather than obeying it --
                    # a blocked 4-gram comes back as a misspelling of itself
                    # ("thermodynamicaly" -> "thermodynamally" ->
                    # "thermodynamilly"), which is a fresh 4-gram every time, and
                    # one agent degenerated all the way into Cyrillic symbol-soup
                    # ("декор / деформа / деоторон"). Same failure mode as the
                    # original revert, and the sampling retry below did not
                    # rescue it. Repetition control is repetition_penalty alone
                    # again; clause-level repeats get cleaned downstream in
                    # _dedupe_repeated_sentences instead of by narrowing the
                    # vocabulary the model is allowed to spell correctly.
                )
                if serving.is_v2():
                    # W1 (S2, S3): no prompt-wide penalty -- it pushed the model
                    # off the request's own figures -- and an explicit stop on
                    # both end-of-turn ids.
                    del gen_kwargs["repetition_penalty"]
                    gen_kwargs["eos_token_id"] = serving.stop_ids(self.tokeniser)
                with torch.no_grad():
                    outputs = self.model.generate(**inputs, **gen_kwargs)
                generated_tokens = outputs[0][prompt_len:]
                self._record_decide_forwards(1 + int(len(generated_tokens)))
                usage.tokens(prompt_len, len(generated_tokens))
                decide_slots = int(prompt_len) + int(len(generated_tokens))
                if decide_slots > self.peak_kv_slots:
                    self.peak_kv_slots = decide_slots
                generated_text = self.tokeniser.decode(generated_tokens, skip_special_tokens=True).strip()

                if not self._looks_degenerate(generated_text):
                    break
                print(
                    f"  [decide() retry] attempt {attempt + 1} generation looked "
                    f"degenerate (repeated sentence or bracket noise) -- "
                    f"drawing a fresh sample."
                )

        self.thought_process += f"\n{record_decision_text(strip_special_tokens(generated_text))}\n"

        action = "REPORT"  # Safe default fallback
        recovered_spawn = None  # PATCH 48 (review): unlabelled decomposer SPAWN
        # Last block wins -- see _last_action_match.
        action_match = _last_action_match(generated_text)

        if action_match is not None and action_match.re is _ACTION_LINE_RE:
            print(f"  [decide() action-match] raw='{action_match.group(1)}' "
                  f"parsed='{action_match.group(1).strip().upper()}'")
            if action_match.group(1).strip().upper() == "DIE":
                print("  [decide() DIE DEBUG] Full prompt that produced this DIE:")
                print("  " + "-" * 60)
                print(prompt)
                print("  " + "-" * 60)
        else:
            print(f"  [decide() action-match] NO 'ACTION:' LINE FOUND. "
                  f"Tail of generated_text: {generated_text[-200:]!r}")
            if action_match is not None:
                print(
                    f"  [decide() action-match RECOVERED] no 'ACTION:' label, "
                    f"but generated_text has a line opening with bare keyword "
                    f"'{action_match.group(1).upper()}' -- treating the last "
                    f"such line as the intended action."
                )

        if action_match:
            parsed_action = action_match.group(1).strip().upper()
            if parsed_action in self.action_tokens:
                action = parsed_action
            else:
                # Minimum-length guard before fuzzy matching. difflib at
                # cutoff 0.75 happily turns a 3-character fragment into a
                # full action token -- 'SPA' matched 'SPAWN', and the
                # resulting spawn carried whatever half-formed text followed
                # it. A token this short is evidence the generation was cut
                # off or garbled, not evidence of which action was meant, so
                # it is not fuzzy-matched at all.
                normalized_action = None
                if len(parsed_action) >= 4:
                    normalized_action = normalize_identifier(
                        parsed_action, self.action_tokens, cutoff=0.75
                    )
                else:
                    print(
                        f"  [decide() action-match] action token "
                        f"'{parsed_action}' is shorter than 4 characters -- "
                        f"too short to fuzzy-match safely, not attempting."
                    )

                if normalized_action:
                    action = normalized_action
                else:
                    # Falls back to THINK, NOT REPORT. A parse failure is the
                    # one moment we know least about what the agent intended,
                    # and REPORT is the single action that ENDS the task --
                    # a garbled 'SPAWNSUBTASKS' becoming a REPORT is what
                    # triggered a root structural reject on a live run.
                    # THINK costs one cycle and discards nothing.
                    action = "THINK"
                    print(
                        f"  [decide() action-match] unrecognized action "
                        f"'{parsed_action}' -- no exact or fuzzy match against "
                        f"{self.action_tokens}; defaulting to THINK (one wasted "
                        f"cycle) rather than REPORT (ends the task on a parse "
                        f"failure)."
                    )
        else:
            _pm = _payload_match_for(generated_text, None)
            recovered_try = (
                self._recover_unlabelled_payload("SPAWN", generated_text)
                if self.role == "decomposer" else None
            )
            if not generated_text.strip():
                pass
            elif self.role != "decomposer" and _pm and _pm.group(1).strip():
                pass
            elif isinstance(recovered_try, dict):
                recovered_spawn = recovered_try
                action = "SPAWN"
                self.fail_reason = None
                print(f"  [decide() payload RECOVERED] agent={self.agent_id} "
                      f"-- no ACTION line, but a well-formed SPAWN object was "
                      f"found; running the SPAWN.")
            else:
                action = "THINK"
                self.fail_reason = (
                    "No ACTION: line was found in your last response, so "
                    "nothing was done. Reply with exactly one ACTION: line "
                    "followed by one PAYLOAD: line."
                )
                print(f"  [decide() NO ACTION] agent={self.agent_id} role={self.role} "
                      f"-- unlabelled text treated as THINK, not REPORT.")

        # Past the tool cap a TOOL (from habit, or copied from earlier
        # context) is turned into a REPORT here, before the payload parser:
        # it never runs, and never becomes a "no PAYLOAD" format error that
        # sends the agent round a retry.
        if action == "TOOL" and self.tool_budget_exhausted:
            return self._coerce_final_action(action, "", forced_by=(
                f"Tool limit reached ({self.node.tool_call_count}/"
                f"{self.MAX_TOOL_ATTEMPTS_PER_AGENT} tool calls)"))

        payload = ""
        payload_match = _payload_match_for(generated_text, action_match)
        if recovered_spawn is not None:
            # PATCH 48 (review): the unlabelled SPAWN object found above.
            payload, payload_match = recovered_spawn, None

        if payload_match:
            payload_raw = payload_match.group(1).strip()
            if action in ("SPAWN", "TOOL"):
                payload_json = self._strip_leading_json_fence(payload_raw)
                if payload_json.startswith("{"):
                    parsed = self._parse_json_dict_payload(payload_json, payload_raw)
                    if parsed is not None:
                        payload = parsed
                    elif payload_json.endswith("}"):
                        self.fail_reason = "JSONDecodeError: Payload was malformed."
                        print(f"  [decide() payload JSONDecodeError] raw={payload_raw[-200:]!r}")
                        payload = payload_raw
                    else:
                        self.fail_reason = (
                            "Payload appears TRUNCATED (starts with '{' but never "
                            "reaches a balanced closing '}') -- likely ran out of "
                            "generation budget before finishing."
                        )
                        print(f"  [decide() payload TRUNCATED] raw={payload_raw[-200:]!r}")
                        payload = payload_raw
                else:
                    recovered_obj = self._recover_unlabelled_payload(action, payload_raw)
                    if recovered_obj is not None:
                        payload = recovered_obj
                        self.fail_reason = None
                    else:
                        payload = payload_raw
            else:
                payload_raw = _NEXT_ACTION_LINE_RE.split(payload_raw, maxsplit=1)[0].rstrip()
                payload = _dedupe_repeated_sentences(
                    trim_closer_tail(payload_raw), max_chars=2000
                )

        if not payload and not (isinstance(payload, dict)):
            if (generated_text.strip() and action_match is not None
                    and action in ("REPORT", "THINK", "DIE")):
                # PATCH 48 (b). A labelled plain-text action with no PAYLOAD:
                # used to take the WHOLE generation as its payload -- the
                # "ACTION: REPORT" line and any abandoned draft above it
                # included -- and scrub_result does not remove label lines,
                # so they reached the judge and the parent. Only what follows
                # the chosen ACTION line is the body.
                body = strip_scaffolding_lines(
                    strip_special_tokens(generated_text[action_match.end():])).strip()
                # PATCH 48 (review): the closing "**" of "**ACTION: REPORT**"
                # -- only a run of emphasis that ends its line, so a body
                # opening with "*Option B*" or a "* item" bullet keeps it.
                body = re.sub(r"^[*_`]+(?=[ \t]*(?:\n|$))", "", body).strip()
                if body:
                    payload = _dedupe_repeated_sentences(
                        trim_closer_tail(body), max_chars=2000)
                elif action == "REPORT":
                    action = "THINK"
                    self.fail_reason = (
                        "Your REPORT had no content after the ACTION line. "
                        "Put the answer after PAYLOAD:."
                    )
                    payload = generated_text.strip()
                    print(f"  [decide() EMPTY REPORT] agent={self.agent_id} "
                          f"-- no body after 'ACTION: REPORT'; treated as THINK.")
                else:
                    payload = generated_text.strip()
            elif generated_text.strip():
                payload = generated_text.strip()
                if action in ("SPAWN", "TOOL"):
                    # FIX (SPAWN/TOOL -> REPORT mislabel): this used to
                    # silently relabel action as REPORT here, handing the
                    # parent a "final result" that was actually just the raw
                    # ACTION:/PAYLOAD scaffolding of a decomposition the
                    # agent never got to make -- the task branch ends right
                    # there with that scaffolding text as its answer, and it
                    # can ride all the way into the synthesized final answer.
                    #
                    # Second half of the same fix: before degrading at all,
                    # try to find the object the model actually wrote but
                    # failed to label (see _recover_unlabelled_payload). Only
                    # if there is nothing of the right shape to recover is
                    # this a real parse failure -- same category as the
                    # unrecognized-action case above, and it gets the same
                    # treatment: THINK (one wasted cycle, discards nothing),
                    # not REPORT (which ends the task on a parse failure).
                    # Searched only after the chosen block, so an object
                    # from an earlier, abandoned draft is never recovered.
                    recovered_payload = self._recover_unlabelled_payload(
                        action,
                        generated_text[action_match.end():] if action_match else generated_text,
                    )
                    if recovered_payload is not None:
                        print(
                            f"  [decide() payload RECOVERED] no 'PAYLOAD:' "
                            f"label after 'ACTION: {action}', but a "
                            f"well-formed {action} payload object was found "
                            f"in the generation -- running the {action} "
                            f"instead of burning a THINK cycle."
                        )
                        payload = recovered_payload
                        self.fail_reason = None
                    else:
                        self.fail_reason = (
                            f"{action} Action Failed: no PAYLOAD was found after "
                            f"'ACTION: {action}'. Provide the required JSON "
                            f"payload on your next attempt."
                        )
                        action = "THINK"
            else:
                payload = EMPTY_DECISION_PLACEHOLDER

        if action == "REPORT" and isinstance(payload, str):
            payload = self._strip_exemplar_echo(payload)

        self.cap_coerced_last_run = False
        if self.final_only:
            final = self.final_actions
            if action not in final or (action == "SPAWN" and not self._is_spawn_payload(payload)):
                action, payload = self._coerce_final_action(action, payload)
                self.cap_coerced_last_run = True

        return action, payload

    @staticmethod
    def _strip_exemplar_echo(text):
        """
        PATCH 51 (review). Every executor now sees _EX_WORKED_REPORT as its
        worked example. A REPORT that copies it and then answers ("<example
        sentence> The answer is 42 because ...") reached promotion, where
        text_utils.degeneracy_cut cuts from the example to the END -- the
        real answer went with it. Each copy of an EXEMPLAR_REPORT_TEXTS string
        is removed here -- case-insensitive, final punctuation optional, any
        whitespace between its words, on word boundaries, together with a
        matching pair of quotes wrapped round it (_exemplar_pattern).

        The text is returned UNCHANGED (so the orchestrator's whole-echo
        reject still fires) when what is left is a label or a word or two:
        at most EXEMPLAR_ONLY_MAX_EXTRA_WORDS normalized words, the same
        residue rule text_utils.is_exemplar_echo uses, or nothing
        alphanumeric. Text with no copy in it is returned untouched.
        """
        stripped, hits = text, 0
        for pattern in _EXEMPLAR_REPORT_PATTERNS:
            stripped, n = pattern.subn(" ", stripped)
            hits += n
        if not hits:
            return text
        stripped = re.sub(r"[ \t]+", " ", stripped)
        stripped = re.sub(r" *\n *", "\n", stripped)
        stripped = re.sub(r"\n{3,}", "\n\n", stripped).strip()
        if (not re.search(r"[A-Za-z0-9]", stripped)
                or len(normalize_words(stripped).split()) <= EXEMPLAR_ONLY_MAX_EXTRA_WORDS
                # A looped copy cut off mid-way: what is left is still the
                # example, only shorter.
                or any(_is_example_fragment(stripped, ex) for ex in EXEMPLAR_REPORT_TEXTS)):
            return text
        print(f"  [decide() EXEMPLAR ECHO] removed a copy of the prompt's worked "
              f"REPORT; kept {len(stripped)} chars of the agent's own text.")
        return stripped

    @staticmethod
    def _is_spawn_payload(payload):
        """True only if the orchestrator would start at least one subtask
        from this payload. Shape alone is not enough at the cap: a subtasks
        list of strings or task-less dicts passes a shape check, starts
        nothing, and would be this agent's last action. Key spelling is not
        checked: the orchestrator fuzzy-repairs keys like "taask", and if
        nothing starts anyway it routes a capped spawner to failure
        (_release_spawner_if_nothing_started)."""
        def has_task(item):
            return isinstance(item, dict) and any(
                isinstance(value, str) and value.strip()
                for key, value in item.items() if key not in ("role", "label")
            )

        if not isinstance(payload, dict):
            return False
        subtasks = payload.get("subtasks")
        if isinstance(subtasks, list):
            return any(has_task(sub) for sub in subtasks)
        return "role" in payload and has_task(payload)

    def _coerce_final_action(self, action, payload, forced_by=None):
        """
        Cycle cap reached but decide() still produced an action outside
        final_actions (or a parse failure, which lands on THINK above).
        Leaving the menu out of the prompt does not stop the model writing
        the word, and every fallback in decide() degrades to THINK -- so
        without this the cap is advisory and the loop continues.

        REPORT/DIE menu: converted to a REPORT of whatever prose there is,
        so the tier checks judge it; DIE only when there is no text at all.
        SPAWN/DIE menu (decomposer, no children yet): anything but a usable
        SPAWN is a DIE. Its prose is planning notes, never an answer.
        """
        # Whatever decide() said about the action it just discarded ("SPAWN
        # Action Failed ... on your next attempt") no longer applies, and a
        # WARN that keeps this agent running would otherwise show it a
        # verdict telling it to retry an action it does not have.
        self.fail_reason = None

        if "REPORT" in self.final_actions:
            text = payload if isinstance(payload, str) else ""
            text = strip_scaffolding_lines(strip_special_tokens(text)).strip()
            if not text:
                # Without decide()'s own records: an earlier SPAWN payload
                # kept as "[earlier choice: SPAWN] {...}" is not an answer.
                text = sanitize_thought_text(without_decision_records(
                    strip_special_tokens(self.thought_process[-2000:])
                )).strip()
        else:
            text = ""
        forced = "REPORT" if text else "DIE"
        if forced_by:
            # A TOOL refused for a reason other than the cycle cap (tool
            # limit, energy ceiling): same REPORT-what-you-have outcome.
            print(f"  [TOOL NOT RUN] agent={self.agent_id} -- {forced_by}; forcing {forced}.")
            if text:
                cleaned = self._strip_exemplar_echo(_dedupe_repeated_sentences(trim_closer_tail(text), max_chars=2000))
                return "REPORT", cleaned
            return "DIE", f"{forced_by} with no usable result to report."
        print(
            f"  [decide() CYCLE CAP] agent={self.agent_id} role={self.role} "
            f"cycles={self.non_terminal_cycles} menu={self.final_actions} -- "
            f"decide() chose {action}, which is closed or unusable; forcing {forced}."
        )
        if text:
            cleaned = self._strip_exemplar_echo(_dedupe_repeated_sentences(trim_closer_tail(text), max_chars=2000))
            return "REPORT", cleaned
        if self._decomposer_awaiting_first_spawn:
            reason = "without producing a usable SPAWN"
        elif self._decomposer_without_completed_child:
            reason = "with none of its subtasks completed"
        else:
            reason = "with no usable result to report"
        if self.spawn_closed and not self.cycles_capped:
            why = ("Nothing new left to start" if self.spawn_closed_why == "nothing new"
                   else "No energy left for new subtasks")
            return "DIE", f"{why}, {reason}."
        if self._decomposer_spawn_done and not self.cycles_capped:
            return "DIE", f"Subtasks done, {reason}."
        return "DIE", (
            f"Cycle cap reached ({self.non_terminal_cycles} cycles) {reason}."
        )
        
    def execute(self, action, payload):
        '''just makes it to teh handler methods'''
        if action == "THINK":
            print(f"  [execute()] agent={self.agent_id} role={self.role} action=THINK "
                  f"(thought_process len={len(payload) if payload else 0}, not printed in full)")
        else:
            print(f"  [execute()] agent={self.agent_id} role={self.role} action={action!r} payload={payload!r}")
        if action == "THINK":
            pass
        elif action == "SPAWN":
            self.request_spawn(payload)
        elif action == "TOOL":
            self.request_tool(payload)
        elif action == "REPORT":
            self.report(payload)
        elif action == "DIE":
            self.die(payload)
        else:
            self.fail_reason = f"Execution failed: Unknown action '{action}'"

    def request_spawn(self, payload):
        """Creates a sub-agent to handle a sub-task, or several at once via
        a "subtasks" list."""
        if not isinstance(payload, dict):
            self.fail_reason = "SPAWN Action Failed: Payload must be a JSON object."
            print(f"  [request_spawn() REJECTED] payload={payload!r}")
            return

        subtasks = payload.get("subtasks")
        if "subtasks" in payload and subtasks is not None:
            if not isinstance(subtasks, list) or len(subtasks) == 0:
                self.fail_reason = (
                    "SPAWN Action Failed: 'subtasks' must be a non-empty list of subtask objects."
                )
                print(f"  [request_spawn() REJECTED] invalid subtasks={subtasks!r}")
                return

        task_val = payload["task"] if "task" in payload else payload.get("description")
        has_single = "role" in payload and (
            "task" in payload or (isinstance(task_val, str) and bool(task_val.strip()))
        )

        if not subtasks and not has_single:
            self.fail_reason = (
                "SPAWN Action Failed: Payload must be a JSON object with "
                "'role' and 'task', OR a 'subtasks' list of such objects."
            )
            print(f"  [request_spawn() REJECTED] payload={payload!r}")
            return

        self.fail_reason = None

        event = Event(type="spawn_request", from_agent=self.agent_id)
        event.payload.update({
            "parent_id": self.agent_id,
            "role": payload.get("role"),
            "task_id": task_val,
            "subtasks": subtasks,
        })
        
        self.message.push(event)

        self.awaiting = "children"

    # Hard per-agent tool budget. Once spent, TOOL leaves the prompt menu
    # (see tool_budget_exhausted) and the agent must REPORT or DIE.
    MAX_TOOL_ATTEMPTS_PER_AGENT = 4
    # Short on purpose: it lands in the next think round as well as decide().
    TOOL_CAP_MESSAGE = "Tool limit reached. REPORT your result now using what you have."
    # How many recent tool-call signatures to remember for duplicate
    # detection. Long enough to catch an A -> B -> A alternation, short
    # enough that a genuinely iterative agent (edit, run, edit, run) is
    # not blocked from revisiting a call several steps later.
    TOOL_CALL_HISTORY = 5
    # Consecutive error-returning tool calls tolerated before TOOL is
    # refused outright. Deliberately far below MAX_TOOL_ATTEMPTS_PER_AGENT:
    # a call that keeps failing is not converging, and letting it run to the cap
    # just burns energy producing the same SyntaxError over and over.
    MAX_CONSECUTIVE_TOOL_FAILURES = 3
    # Blocked-because-tools-are-disabled-this-run calls tolerated before TOOL
    # is refused outright. This is not a failing call -- it's a call that
    # was never going to reach a tool at all, so it needs its own, much
    # tighter bound rather than sharing MAX_TOOL_ATTEMPTS_PER_AGENT. Nothing
    # changes between attempt 1 and attempt 15 of the same deterministically
    # blocked call; two is enough to establish the agent is repeating it.
    MAX_DISABLED_TOOL_ATTEMPTS = 2
    # A script the pre-run check stops is not charged; after this many, scripts
    # run (and are charged) whatever the check says.
    MAX_STATIC_CODE_REJECTS = 2
    # PATCH 49. Ceiling on one tool result as it enters this agent's
    # context (receive_tool_result): longer results keep the first
    # TOOL_RESULT_HEAD_CHARS and the last TOOL_RESULT_TAIL_CHARS around a
    # "characters cut" marker.
    TOOL_RESULT_MAX_CHARS = 1500
    TOOL_RESULT_HEAD_CHARS = 1000
    TOOL_RESULT_TAIL_CHARS = 400

    @staticmethod
    def _normalize_args_for_signature(value):
        r"""
        Whitespace-insensitive view of a tool's args, for duplicate detection.

        The model regenerates the *same* call with cosmetically different
        whitespace constantly -- a leading newline, a trailing one, an extra
        blank line between statements. Byte-comparing the JSON treats those
        as distinct calls; normalizing them away treats them as what they
        are: the same call again.

        LEADING INDENTATION IS PRESERVED, deliberately. The obvious
        implementation -- re.sub(r"\s+", " ", value) -- collapses
        indentation too, and in Python indentation *is* the program:

            "if x:\n    print(1)\n    print(2)"   (both prints in the branch)
            "if x:\n    print(1)\nprint(2)"       (second print unconditional)

        both flatten to "if x: print(1) print(2)". Those are two different
        programs, and an agent that just fixed an IndentationError by
        re-indenting a block would have its corrected call rejected as a
        duplicate of the broken one -- turning this guard into the very
        loop it exists to break. So: per line, expand tabs, collapse runs
        of intra-line whitespace, drop trailing whitespace and blank lines,
        keep the indent.
        """
        if isinstance(value, str):
            normalized_lines = []
            for line in value.expandtabs(4).splitlines():
                stripped = line.strip()
                if not stripped:
                    continue  # blank lines never change a call's meaning
                indent = line[:len(line) - len(line.lstrip())]
                normalized_lines.append(indent + re.sub(r"\s+", " ", stripped))
            return "\n".join(normalized_lines)
        if isinstance(value, dict):
            return {k: Agent._normalize_args_for_signature(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Agent._normalize_args_for_signature(v) for v in value]
        return value

    @classmethod
    def _tool_call_signature(cls, tool_name, args):
        """(canonical_tool_name, whitespace-normalized args) as a hashable key."""
        normalized_args = cls._normalize_args_for_signature(args)
        try:
            args_key = json.dumps(normalized_args, sort_keys=True, default=str)
        except TypeError:
            args_key = str(normalized_args)
        return (tool_name, args_key)

    def _canonicalize_tool_name(self, raw_name):
        """
        Resolve a possibly-mangled tool name to its canonical spelling HERE,
        at the agent, rather than only inside ToolRegistry.execute().

        ToolRegistry already repairs "__run_code__" -> "run_code" before
        dispatch, but it repairs it privately: the agent's own duplicate
        history, the orchestrator's log line and the echoed result all kept
        carrying whatever the agent typed. So an agent alternating between
        two spellings of one tool saw two "different" calls both succeed,
        with nothing anywhere telling it its spelling was wrong. Canonical
        name in, canonical name stored/logged/echoed back out.

        Returns (canonical_name, correction_note_or_None).
        """
        available = self._default_available_tools()
        canonical = normalize_identifier(raw_name, available, cutoff=0.75)
        if canonical and canonical != raw_name:
            return canonical, (
                f"NOTE: you wrote the tool name as {raw_name!r}; it was "
                f"interpreted as '{canonical}'. Use '{canonical}' exactly "
                f"from now on."
            )
        # No confident match: leave it alone and let ToolRegistry.execute()
        # produce its "not found / did you mean" error, which is more
        # informative than anything that can be said here.
        return (canonical or raw_name), None

    @property
    def tool_circuit_open(self):
        """
        True once MAX_CONSECUTIVE_TOOL_FAILURES tool calls in a row have come
        back with an error. While open, no further TOOL action is accepted --
        the agent's only remaining moves are REPORT (with whatever it has) or
        DIE.
        """
        return (
            len(self.recent_tool_errors) >= self.MAX_CONSECUTIVE_TOOL_FAILURES
            and all(self.recent_tool_errors)
        )

    @property
    def disabled_tool_closed(self):
        """
        True once MAX_DISABLED_TOOL_ATTEMPTS TOOL calls in a row have been
        blocked because the requested tool wasn't in this run's available
        set. FIX (unwired cap): request_tool() used to count these and, on
        reaching the cap, tell the agent TOOL was "closed to you for the
        rest of this run" -- but nothing actually closed it. The prompt
        kept advertising TOOL every cycle exactly like tool_circuit_open's
        case does when it's wired in, so the agent kept re-selecting TOOL,
        the counter kept climbing past the cap, and the agent just re-read
        the same "closed" verdict forever. Mirrors tool_circuit_open so the
        cap is enforced the same way: once True, the prompt stops offering
        TOOL at all.
        """
        return self.disabled_tool_attempts >= self.MAX_DISABLED_TOOL_ATTEMPTS

    @property
    def tool_budget_exhausted(self):
        """True once this agent has used all MAX_TOOL_ATTEMPTS_PER_AGENT tool calls."""
        return getattr(self.node, "tool_call_count", 0) >= self.MAX_TOOL_ATTEMPTS_PER_AGENT

    def _tools_blocked(self, available_tools=None):
        """True when no TOOL call this agent makes can possibly succeed.

        Three separate gates all end in the same place -- request_tool()
        refusing the call -- and every one of them used to be handled at a
        different subset of the prompt-building sites:

          - tool_circuit_open      (too many consecutive tool errors)
          - disabled_tool_closed   (too many out-of-set tool attempts)
          - run(available_tools=[])  tools disabled for the whole run

        The third was the one nothing checked consistently. An empty list
        is enforced at request_tool() via _run_available_tools, but the
        thinking seed still listed TOOL among "real actions that exist",
        and the format example still handed every executor a run_code
        call to copy. So agents did exactly what the prompt showed them:
        spend a full think() cycle composing a run_code/write_file call,
        get it bounced, then spend another full cycle recovering from the
        rejection. At least five agents did this in one run and one did it
        three times -- pure dead weight in the loop that is 85% of spend.

        Note the None/[] distinction, which is load-bearing: `None` means
        "no restriction" (the default, and what direct decide()/think()
        calls fall back to), `[]` means "explicitly nothing". Only the
        latter blocks.
        """
        if self.tool_circuit_open or self.disabled_tool_closed or self.tool_budget_exhausted:
            return True
        if available_tools is None:
            available_tools = self._run_available_tools
        return available_tools is not None and len(available_tools) == 0

    def _accumulated_tool_errors_text(self):
        """The error text behind an open circuit, oldest first."""
        if not self.recent_tool_error_text:
            return "  (no error text was captured)"
        return "\n".join(
            f"  ({i}) {err}" for i, err in enumerate(self.recent_tool_error_text, 1)
        )

    def _push_tool_budget_failure(self):
        # Fallback only: decide() already turns a TOOL past the cap into a
        # REPORT, so reaching this means that check is broken. Failing the
        # agent is safer than inventing a result.
        print(f"  [TOOL CAP FALLBACK HIT] agent={self.agent_id} task={self.task_id} "
              f"tool_calls={self.node.tool_call_count}/{self.MAX_TOOL_ATTEMPTS_PER_AGENT} "
              f"-- the early tool-cap check in decide() did not catch this; failing the agent.")
        event = Event(type="failure_request", from_agent=self.agent_id)
        event.payload.update({
            "agent_id": self.agent_id,
            "parent_id": self.parent_id,
            "task_id": self.task_id,
            "role": self.role,
            "result": str(self.fail_reason),
            # Counted as tool_cap_fallback_hit in the end-of-run summary.
            "tool_cap_fallback": True,
        })
        self.message.push(event)

    @staticmethod
    def _call_was_cut_off(text) -> bool:
        """True for a JSON call that stops before its closing brace, also when
        the cut fell on a "}" inside the script."""
        if not text.startswith("{"):
            return False
        if not text.endswith("}"):
            return True
        try:
            json.loads(text, strict=False)
        except json.JSONDecodeError as e:
            return e.msg.startswith("Unterminated string")
        return False

    def request_tool(self, payload):
        """Calls an external tool."""
        if not self._role_may_tool:
            self.fail_reason = f"TOOL Action Failed: role '{self.role}' is not allowed to call tools."
            print(f"  [request_tool() REJECTED - role {self.role!r} may not call tools]")
            return

        if (not isinstance(payload, dict)
                or not isinstance(payload.get("tool_name"), str)
                or not payload["tool_name"].strip()
                or not isinstance(payload.get("args"), dict)):
            text = payload.strip() if isinstance(payload, str) else ""
            if text.startswith("```"):
                text = self._strip_leading_json_fence(text)
            if self._call_was_cut_off(text):
                self.fail_reason = (
                    "TOOL Action Failed: your call was TRUNCATED -- it hit the length "
                    "limit before the closing braces, so nothing ran. The format was "
                    "fine; the code was too long. Send a shorter script: under 25 "
                    "lines, no comments, only the calculation."
                )
            elif '"run_code"' in text and '"code_string"' in text:
                self.fail_reason = (
                    "TOOL Action Failed: your run_code JSON had broken quotes or "
                    "invalid syntax inside 'code_string', so nothing ran. Keep using "
                    "run_code -- send a short, valid Python script using single quotes "
                    "inside 'code_string' (avoid inner double quotes or .format() "
                    "outside the JSON string)."
                )
            else:
                self.fail_reason = (
                    "TOOL Action Failed: Payload must be a JSON object with non-empty "
                    "string 'tool_name' and dict 'args'."
                )
            print(f"  [request_tool() REJECTED] payload={payload!r}")
            return

        tool_name, correction_note = self._canonicalize_tool_name(payload["tool_name"])
        args = payload["args"]

        # Checked, and returned from, BEFORE tool_call_count is touched: this
        # call was never going to reach a tool -- no tools exist for this run
        # at all -- so it costs the agent nothing toward
        # MAX_TOOL_ATTEMPTS_PER_AGENT. Closes TOOL itself after
        # MAX_DISABLED_TOOL_ATTEMPTS identical-in-kind blocks instead of
        # letting the agent grind all the way to the per-agent tool cap
        # re-discovering the same "no tools available" fact each time.
        # PATCH 50: split. Only an EMPTY available set means "tools are
        # disabled for this run" (and counts toward closing TOOL). A name
        # outside a non-empty set is a wrong choice of tool: say which tools
        # exist, and leave TOOL open -- before, two such calls closed TOOL
        # entirely, run_code included.
        if (self._run_available_tools is not None and len(self._run_available_tools) > 0
                and tool_name not in self._run_available_tools):
            self.fail_reason = (
                f"Tool '{tool_name}' is not available. Available tools: "
                f"{list(self._run_available_tools)}. Use one of those, or REPORT."
            )
            print(f"  [request_tool() BLOCKED - not an available tool] {tool_name} "
                  f"(available: {list(self._run_available_tools)})")
            return

        if self._run_available_tools is not None and tool_name not in self._run_available_tools:
            self.disabled_tool_attempts += 1
            if self.disabled_tool_attempts >= self.MAX_DISABLED_TOOL_ATTEMPTS:
                self.fail_reason = (
                    f"TOOL is closed to you for the rest of this run: tools "
                    f"are disabled for this run and you have already tried "
                    f"{self.disabled_tool_attempts} times. Choose REPORT "
                    f"(submit your best result) or DIE (explain why this "
                    f"task cannot be completed without a tool)."
                )
            else:
                self.fail_reason = (
                    "TOOL is disabled for this run (no tools were made available "
                    f"to you). Requested tool: '{tool_name}'. Choose REPORT "
                    "(submit your best result) or DIE (explain why this task "
                    "cannot be completed without a tool)."
                )
            print(f"  [request_tool() BLOCKED - tools disabled for this run] "
                  f"{tool_name} (attempt {self.disabled_tool_attempts}/"
                  f"{self.MAX_DISABLED_TOOL_ATTEMPTS})")
            return

        if self.tool_circuit_open:
            self.fail_reason = (
                f"TOOL is no longer available to you: your last "
                f"{self.MAX_CONSECUTIVE_TOOL_FAILURES} tool calls ALL failed:\n"
                f"{self._accumulated_tool_errors_text()}\n"
                f"Stop calling tools. Choose REPORT (submit your best "
                f"partial result and state plainly what you could not "
                f"verify) or DIE (explain why this task cannot be "
                f"completed). Those are your only two options now."
            )
            print(f"  [request_tool() BLOCKED - circuit breaker after "
                  f"{self.MAX_CONSECUTIVE_TOOL_FAILURES} consecutive failures] {tool_name}")
            return

        if tool_name == "run_code" and isinstance(args.get("code_string"), str):
            code, problem = check_script(args["code_string"], self.tool_domain)
            if code != args["code_string"]:
                print("  [request_tool() CODE REPAIRED] typographic minus signs replaced")
                args = {**args, "code_string": code}
            if problem and self.static_code_rejects < self.MAX_STATIC_CODE_REJECTS:
                self.static_code_rejects += 1
                self.fail_reason = (
                    f"Your script was not run: {problem} Fix that and send the whole "
                    f"script again. This did not use up a tool call."
                )
                print(f"  [request_tool() NOT RUN - pre-run check "
                      f"{self.static_code_rejects}/{self.MAX_STATIC_CODE_REJECTS}] {problem}")
                return

        self.node.tool_call_count = getattr(self.node, "tool_call_count", 0) + 1

        call_signature = self._tool_call_signature(tool_name, args)

        if call_signature in self.recent_tool_calls:
            self.fail_reason = (
                f"You already submitted this exact '{tool_name}' call -- same "
                f"arguments, ignoring whitespace -- within your last "
                f"{self.TOOL_CALL_HISTORY} tool calls, and already have its "
                f"result above (see 'Result of your most recent TOOL call'). "
                f"Reformatting the same call (adding a newline, re-indenting) "
                f"does not make it a new call. Use that result, try genuinely "
                f"different arguments, or move to REPORT/DIE."
            )
            print(f"  [request_tool() BLOCKED - duplicate within last "
                  f"{self.TOOL_CALL_HISTORY}] {call_signature}")
            if self.node.tool_call_count > self.MAX_TOOL_ATTEMPTS_PER_AGENT:
                self.fail_reason = (
                    f"Exceeded {self.MAX_TOOL_ATTEMPTS_PER_AGENT} TOOL attempts "
                    f"(including blocked duplicate ones) without "
                    f"converging to REPORT. Stop iterating and report your "
                    f"best result so far."
                )
                self._push_tool_budget_failure()
            return

        if self.node.tool_call_count > self.MAX_TOOL_ATTEMPTS_PER_AGENT:
            self.fail_reason = (
                f"Exceeded {self.MAX_TOOL_ATTEMPTS_PER_AGENT} TOOL attempts "
                f"(including malformed ones) without converging to REPORT. "
                f"Stop iterating and report your best result so far."
            )
            self._push_tool_budget_failure()
            return

        self.fail_reason = None
        self.recent_tool_calls.append(call_signature)
        self.pending_tool_name_correction = correction_note
        if correction_note:
            print(f"  [request_tool() NAME REPAIRED] {payload['tool_name']!r} -> {tool_name!r}")

        event = Event(type="tool_request", from_agent=self.agent_id)
        event.payload.update({
            "agent_id": self.agent_id,
            # Canonical name, so the orchestrator logs it, ToolRegistry sees
            # it already-resolved, and receive_tool_result echoes it back.
            "tool_name": tool_name,
            "args": args
        })

        self.message.push(event)

    def report(self, payload):
        """Submits the final result to the parent agent."""
        if getattr(self, "latent_pool", None) is None:
            self.KV_Cache = None
        else:
            # Keep latent_mem alive for orchestrator.handle_completion() to pool on promotion.
            self._kv_cache = None
        self.last_hidden_state = None

        if isinstance(payload, (dict, list)):
            result_str = json.dumps(payload, ensure_ascii=False)
        else:
            result_str = self._strip_exemplar_echo(str(payload))

        event = Event(type="completion_request", from_agent=self.agent_id)
        event.payload.update({
            "agent_id": self.agent_id,
            "parent_id": self.parent_id,
            "task_id": self.task_id,
            "result": result_str,
        })
        
        self.message.push(event)

    def die(self, payload):
        """Signals catastrophic failure to the parent."""
        self.KV_Cache = None
        self.last_hidden_state = None

        # fail_reason becomes the respawn's ghost context, so a DIE reason
        # written in the harness's voice ("Your only allowed action is DIE")
        # would be handed to the replacement agent as if it were a ruling.
        reason = sanitize_thought_text(str(payload)).strip() or (
            "[reason withheld: it repeated the prompt's own action "
            "instructions rather than explaining the failure]")
        clean_reason = _dedupe_repeated_sentences(reason, max_chars=300)
        self.fail_reason = f"Previous attempt DIED with reason: {clean_reason}"

        event = Event(type="failure_request", from_agent=self.agent_id)
        event.payload.update({
            "agent_id": self.agent_id,
            "parent_id": self.parent_id,
            "task_id": self.task_id,
            "role": self.role,
            "result": clean_reason,  # Sanitized & deduped death reason
        })
        
        self.message.push(event)

    def receive_tool_result(self, tool_name: str, result_summary: str, success: bool):
        """
        Injects a TOOL action's outcome back into this agent's own context so
        its next think()/decide() cycle actually sees what happened.

        `tool_name` is the canonical name request_tool resolved and sent --
        not whatever the agent originally typed -- so a mangled spelling is
        visibly corrected here rather than silently accepted.

        Also feeds the consecutive-failure circuit breaker: this is the only
        place that learns whether a call actually worked.
        """
        result_summary = str(result_summary)
        # PATCH 49. Cap before anything stores it: run_code can return up to
        # 1 MB of stdout, and this string is re-printed (via last_tool_result
        # and thought_process) in every later think seed and decide() prompt.
        # Head + tail, so both the first values and a trailing error or
        # final print survive.
        if len(result_summary) > self.TOOL_RESULT_MAX_CHARS:
            head = result_summary[:self.TOOL_RESULT_HEAD_CHARS]
            tail = result_summary[-self.TOOL_RESULT_TAIL_CHARS:]
            cut = len(result_summary) - len(head) - len(tail)
            # PATCH 49 (review): the "print less" advice only fits a call
            # that worked; a failure's long text is a traceback or error.
            advice = " -- print only the values you need" if success else ""
            result_summary = f"{head}\n[... {cut} characters cut{advice} ...]\n{tail}"
        if self.pending_tool_name_correction:
            result_summary = f"{self.pending_tool_name_correction}\n{result_summary}"
            self.pending_tool_name_correction = None

        self.thought_process += f"\n[TOOL RESULT - {tool_name}]: {result_summary}\n"
        self.last_tool_result = f"[TOOL RESULT - {tool_name}]: {result_summary}"

        self.recent_tool_errors.append(not success)

        if not success:
            self.recent_tool_error_text.append(
                _dedupe_repeated_sentences(f"{tool_name}: {result_summary}", max_chars=300)
            )
            self.fail_reason = f"Tool call to '{tool_name}' failed: {result_summary}"
            if self.tool_circuit_open:
                # Nth consecutive failure: say so now, in the same context the
                # agent reads before its next decide(), rather than waiting for
                # it to attempt an (N+1)th call and get bounced by request_tool.
                self.fail_reason = (
                    f"{self.MAX_CONSECUTIVE_TOOL_FAILURES} tool calls in a row "
                    f"have now failed:\n{self._accumulated_tool_errors_text()}\n"
                    f"TOOL is closed to you. REPORT your best partial result "
                    f"(saying what you could not verify) or DIE."
                )
                print(f"  [receive_tool_result() CIRCUIT OPEN] agent={self.agent_id} "
                      f"after {self.MAX_CONSECUTIVE_TOOL_FAILURES} consecutive tool failures")
        else:
            self.recent_tool_error_text.clear()
            self.fail_reason = None

        if self.tool_budget_exhausted:
            self.fail_reason = (f"{self.fail_reason}\n{self.TOOL_CAP_MESSAGE}"
                                if self.fail_reason else self.TOOL_CAP_MESSAGE)
            print(f"  [TOOL CAP REACHED] agent={self.agent_id} used "
                  f"{self.node.tool_call_count}/{self.MAX_TOOL_ATTEMPTS_PER_AGENT} "
                  f"tool calls -- {self.TOOL_CAP_MESSAGE}")

    def run(self, available_roles=None, available_tools=None, requirements=None):
        """The core heartbeat coordinator for a single execution cycle."""
        # Record what this cycle was actually told is available so
        # request_tool() can enforce it below, not just advertise it in the
        # prompt. `None` here (the default) means "unrestricted" -- decide()
        # and think() already fall back to _default_available_tools() in
        # that case, so leave enforcement off to match.
        self._run_available_tools = available_tools

        self.cap_coerced_last_run = False
        if self.forced_report_reason:
            # No think(): generating would spend the very round the
            # orchestrator refused the tool to save.
            reason, self.forced_report_reason = self.forced_report_reason, None
            action, payload = self._coerce_final_action("TOOL", "", forced_by=reason)
            self.execute(action, payload)
            return action

        if self.final_only:
            # No think() once the cap is hit (or SPAWN is closed): its
            # generation is the bulk of a tick's think_tick cost, and it can
            # only feed a THINK that decide() is no longer allowed to return.
            with usage.call("decide"):
                action, payload = self.decide(available_roles, available_tools, requirements)
        else:
            with usage.call("think"):
                before = self._total_generated + self.latent_think_steps
                action = self.think(available_roles, available_tools, requirements)
                usage.tokens(0, self._total_generated + self.latent_think_steps - before)

            if action == "FORCE_DECIDE" or (action in self.action_tokens and action != "THINK"):
                with usage.call("decide"):
                    action, payload = self.decide(available_roles, available_tools, requirements)
            else:
                payload = self.thought_process

        self.execute(action, payload)

        # After execute(), not before: whether a SPAWN/TOOL actually handed
        # off is only known once its handler has accepted or rejected it. A
        # dispatched TOOL sets no `awaiting` (its result arrives before the
        # next tick) but clears fail_reason, while every refusal sets one; it
        # is not charged here because MAX_TOOL_ATTEMPTS_PER_AGENT and the
        # duplicate-call window already bound it, and charging it would
        # leave an executor three real tool calls.
        handed_off = self.awaiting is not None or (action == "TOOL" and self.fail_reason is None)
        if action not in ("REPORT", "DIE") and not handed_off:
            self.non_terminal_cycles += 1
        
        return action