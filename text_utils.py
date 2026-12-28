"""
text_utils.py

Shared text-cleanup helpers for degenerate LLM output -- greedy decoding
occasionally locks onto a conclusion and repeats it verbatim, or loops
through short filler sentences once it runs out of real content.

agent_node.py, judge.py, and ghost_extractor.py each independently grew
a byte-identical dedupe_and_cap implementation (see their docstrings --
each argued for staying self-contained rather than importing another
file's copy). That discipline is reasonable per-file, but it's also
exactly how the three copies drifted into existing at all. Centralizing
the logic here -- while leaving max_chars as a per-call-site parameter --
keeps each caller's own tuning (300 for in-run fail_reason, 500 for a
persistent ghost record, 400 for a problem-spec goal) without requiring
every new caller to re-derive the fix from scratch.

Deliberately depends on nothing but re -- no torch, no tools, no
colony_state -- so problem_phaser.py (which must not drag in agent_node's
transitive dependencies just to clean a string) can import it too.
"""

import re
import difflib


def normalize_identifier(raw, candidates, cutoff: float = 0.75, strip_chars: str = "_*-/."):
    """
    Best-effort match of a possibly mistyped/mis-formatted LLM-generated
    identifier (an action token, tool name, role, dict key, dependency
    label, ...) against a known set of valid ones.

    Pipeline, applied identically to `raw` AND to every candidate (so
    "normalize both sides" holds even when a candidate itself came from
    another noisy LLM payload rather than a hardcoded constant):
        1. strip ALL whitespace, not just leading/trailing -- catches a
           decode artifact like "rol e" -> "role".
        2. strip leading/trailing characters in `strip_chars` -- the
           dashes/asterisks/bullets/underscores a model tends to wrap an
           identifier in (e.g. "__run_code__" -> "run_code"). Pass
           strip_chars="" for identifiers where such characters are
           semantically part of the value rather than decoration -- a
           dependency label like "__coating_thickness__" would collapse
           into a different, wrong label if its underscores were
           stripped instead of compared as-is.
        3. casefold.
        4. exact match against the cleaned candidates.
        5. else difflib.get_close_matches (n=1) as a fuzzy fallback.

    Returns None on no match (including empty/non-string raw, or an
    empty candidates collection) so the caller keeps its own fallback --
    this never silently guesses past the cutoff. Logs whenever step 5 is
    what actually produced the match (an exact hit after cleanup doesn't
    log -- that's normal formatting noise, not a typo worth tracking),
    so the fuzzy-match rate is visible in the log.
    """
    if not raw or not isinstance(raw, str) or not candidates:
        return None

    def _clean(s):
        s = re.sub(r"\s+", "", s)
        if strip_chars:
            s = s.strip(strip_chars)
        return s.casefold()

    cleaned_raw = _clean(raw)
    if not cleaned_raw:
        return None

    folded_map = {}
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        folded_map.setdefault(_clean(candidate), candidate)

    if cleaned_raw in folded_map:
        return folded_map[cleaned_raw]

    close = difflib.get_close_matches(cleaned_raw, list(folded_map.keys()), n=1, cutoff=cutoff)
    if close:
        matched = folded_map[close[0]]
        print(f"[normalize_identifier] fuzzy match: {raw!r} -> {matched!r} (cutoff={cutoff})")
        return matched

    return None


def _join_within_budget(sentences, max_chars, separators=None):
    """
    Joins sentences, keeping only as many WHOLE sentences as fit within
    max_chars -- never slices into the middle of the last one.

    `separators[i]` is the whitespace that followed sentences[i] in the
    original text. Passed, it is put back verbatim, so a bulleted or
    multi-line answer keeps its line breaks and indentation; omitted,
    sentences are joined with a single space, which flattens the text to
    one paragraph. Flattening is the right default for everything that
    goes back into a prompt as one line -- a goal, a fail_reason, a DIE
    line -- and wrong only for text a person reads as a document. See
    dedupe_global_and_cap's keep_line_breaks.

    The previous approach (in both callers below) joined everything
    first, then hard-sliced the joined string at max_chars and backed up
    to the nearest space. That still routinely landed mid-sentence (e.g.
    a goal cut off at "...Minimize" with the rest of the clause gone),
    and the leftover fragment reads as a near-duplicate of whatever
    sentence it was chopped out of -- confirmed against a real goal
    string. Sentences are already split out for the dedupe pass in each
    caller; reusing that boundary here instead of re-deriving one from
    raw character offsets is what actually fixes it.

    A single sentence longer than max_chars on its own is kept whole
    rather than dropped or truncated -- an over-budget complete thought
    is still better than a truncated fragment, and max_chars is a soft
    target everywhere it's used here, not a hard wire limit.
    """
    if not sentences:
        return ""
    kept = [sentences[0]]
    total = len(sentences[0])
    joins = []
    for i, s in enumerate(sentences[1:], start=1):
        # What separated this sentence from the one before it. Budgeted at
        # its real length rather than at 1, so a cap means the same number
        # of characters whether or not the layout was kept.
        sep = separators[i - 1] if separators else " "
        if total + len(sep) + len(s) > max_chars:
            break
        joins.append(sep)
        kept.append(s)
        total += len(sep) + len(s)
    result = kept[0] + "".join(sep + s for sep, s in zip(joins, kept[1:]))
    if len(kept) < len(sentences):
        result += "..."
    return result


def dedupe_and_cap(text, max_chars: int = 500):
    """
    Collapses consecutive repeated sentences and caps overall length.

    Catches a degenerate generation that loops the same sentence
    back-to-back (e.g. "The task is impossible." x5) -- a known failure
    mode of greedy decoding once a model locks onto a conclusion. Only
    collapses ADJACENT duplicates; a repeat separated by other content
    survives. See dedupe_global_and_cap for the non-adjacent case.
    """
    if not text:
        return text
    # PATCH 38: abbreviation-aware, so the 300-char "[Project goal]" ghost
    # line and the judge's project_goal keep "Rs. 9,000" whole.
    sentences = split_sentences(text) or [text.strip()]
    deduped = []
    for s in sentences:
        if not deduped or s.strip() != deduped[-1].strip():
            deduped.append(s)
    return _join_within_budget(deduped, max_chars)


def _split_keeping_separators(text):
    """[(sentence, the whitespace that followed it), ...].

    The same boundary every other split in this module uses, with the
    whitespace kept instead of discarded -- which is the whole of what
    separates a bulleted answer from the same answer flattened into one
    paragraph. The last sentence's separator is "".
    """
    parts = re.split(r'(?<=[.!?])(\s+)', text.strip())
    pairs = [(parts[i], parts[i + 1] if i + 1 < len(parts) else "")
             for i in range(0, len(parts), 2)]
    # PATCH 38: "Rs. 9,000" is one sentence here too. This split feeds the
    # 300-char goal cap (ghost "[Project goal]" line, the judge's
    # project_goal), which cut a raw-text goal to "...set a fee of Rs.".
    merged = []
    for sentence, sep in pairs:
        if merged and _abbreviation_joins(merged[-1][0], sentence):
            prev, prev_sep = merged[-1]
            merged[-1] = (prev + prev_sep + sentence, sep)
        else:
            merged.append((sentence, sep))
    return merged


def dedupe_global_and_cap(text, max_chars: int = 400, keep_line_breaks: bool = False):
    """
    Collapses ANY repeated sentence (first occurrence wins), not just
    consecutive ones, then caps overall length.

    dedupe_and_cap only catches immediate back-to-back repeats -- that
    matches the failure shapes it was built for (a DIE reason or a
    critique looping one sentence in place), but a degenerate short-form
    extraction (e.g. a one-sentence goal) can interleave a repeated
    clause with other generated content, which an adjacent-only pass
    would miss entirely. Case-insensitive comparison so trivial
    capitalization drift doesn't defeat the dedupe.

    keep_line_breaks puts each sentence back behind the whitespace that
    originally followed the one before it, instead of behind a single
    space. Off by default and deliberately not the only behaviour: most
    callers here are cleaning a string that goes back into a prompt as
    one line, where a preserved newline is noise. It exists for the one
    caller whose output is a document somebody reads -- the synthesizer's
    final answer, which was arriving as a flattened paragraph however
    carefully the decode had laid it out in bullets. Nothing upstream put
    those breaks back, because nothing upstream had them any more.
    """
    if not text:
        return text
    pieces = _split_keeping_separators(text)
    seen = set()
    deduped = []
    for sentence, separator in pieces:
        key = sentence.strip().lower()
        if not key or key not in seen:
            if key:
                seen.add(key)
            deduped.append((sentence, separator))
        elif keep_line_breaks and "\n" in separator and deduped and "\n" not in deduped[-1][1]:
            deduped[-1] = (deduped[-1][0], separator)
    return _join_within_budget(
        [s for s, _ in deduped], max_chars,
        # The separator that followed each KEPT sentence, so a dropped
        # duplicate takes its own trailing whitespace with it rather than
        # leaving a gap where it used to be.
        separators=[sep for _, sep in deduped] if keep_line_breaks else None,
    )


# A Markdown fence marker, and the small set of info strings worth
# treating as one. The info string is matched against a list rather than
# as \w+ because both "```python Generate a parser." (info string) and
# "```Generate a parser." (no info string) occur, and a greedy \w+ cannot
# tell them apart -- it ate the first real word of the goal.
_FENCE = r"(?:`{3,}|~{3,})"
_FENCE_INFO_MULTI = (
    r"(?:python|py|json|markdown|md|text|txt|plaintext|bash|sh|shell|yaml|yml|"
    r"xml|html|latex|tex|sql|cpp|java|javascript|js|typescript|ts|go|rust|"
    r"matlab|pseudocode|code)"
)
_FENCE_INFO = rf"(?:{_FENCE_INFO_MULTI}|[cr](?=[ \t]*(?:\r?\n|$)))"
# A line that is nothing but a fence, with or without an info string. Any
# word is allowed here -- alone on its line there is no real text to eat.
# Takes its newline with it, or stripping leaves a blank line in the
# middle of what should be one sentence.
_FENCE_LINE_RE = re.compile(
    rf"^[ \t]*{_FENCE}[ \t]*\w*[ \t]*$\r?\n?", re.MULTILINE
)
# An opening fence welded onto the front of the text...
_LEADING_FENCE_RE = re.compile(
    rf"^[ \t]*{_FENCE}[ \t]*(?:{_FENCE_INFO}\b[ \t]*)?", re.IGNORECASE
)
# ...and one welded onto the END of it. This is the shape the generation
# cap produces most often: the model finishes the sentence, opens a code
# block to elaborate, and the cap fires on the fence line itself.
_TRAILING_FENCE_RE = re.compile(
    rf"[ \t]*{_FENCE}[ \t]*(?:{_FENCE_INFO}\b[ \t]*)?$", re.IGNORECASE
)
# A single dangling backtick -- only ever stripped when the text's
# backticks are unbalanced, so an inline `code span` at the end of a
# sentence keeps its closing tick and 3 ticks don't collapse to 1.
_DANGLING_TICKS_RE = re.compile(r"[ \t]*`[ \t]*$")


def strip_code_fences(text):
    """
    Removes Markdown code-fence markers -- whole fence lines, an opening
    fence welded to the front or the end of the text, and an unbalanced
    dangling backtick -- while leaving the text between them alone.

    Written for the problem phaser's goal extraction, which is sampled
    rather than greedy precisely because greedy decoding on a code-shaped
    user input continues the input as code. Sampling stops it emitting a
    whole function body, but it still occasionally dresses the one
    sentence it does produce as a code block, and the generation cap then
    cuts the block before its closing fence -- so the fences arrive
    unbalanced and a symmetric ```...``` match would not catch them. The
    goal string is the root TaskNode.description and (via goal_vector)
    the tier-2 similarity target every child is scored against, so a
    stray fence is both printed to the user and embedded into the target.
    """
    if not text:
        return text
    text = _FENCE_LINE_RE.sub("", text)
    text = _LEADING_FENCE_RE.sub("", text)
    text = _TRAILING_FENCE_RE.sub("", text)
    if text.count("`") % 2 == 1:
        text = _DANGLING_TICKS_RE.sub("", text)
    return text.strip()


_OPENING_FENCE_RE = re.compile(
    rf"{_FENCE}[ \t]*(?:{_FENCE_INFO}\b)?", re.IGNORECASE
)
_ANY_FENCE_RE = re.compile(_FENCE)


def cut_at_code_block(text):
    """
    Keeps only the prose of a one-sentence generation, discarding any code
    block the model opened alongside it.

    strip_code_fences removes fence MARKERS at line/text edges, and so
    misses the shape that actually leaked into the goal string: the model
    finishes its sentence and opens a block on the same line --
    "Generate a parser. ```python def extract(text): ..." -- with a
    newline and a code body after. The fence is mid-line and not at the
    end of the text, so no edge pattern matches; both the fence and the
    code behind it survived into the root task description and goal_vector.

    If the text OPENS with a fence, the sentence is inside the block: the
    opener (and its info string) is dropped and the text is cut at the next
    fence. Otherwise it is cut at the first fence. Run strip_code_fences
    afterwards for any leftover edge markers.
    """
    if not text:
        return text
    stripped = text.lstrip()
    opener = _OPENING_FENCE_RE.match(stripped)
    if opener:
        stripped = stripped[opener.end():]
    closer = _ANY_FENCE_RE.search(stripped)
    if closer:
        stripped = stripped[:closer.start()]
    return stripped.strip()


# Connectives that separate the reasoning from the constraint it
# produced. Everything before the LAST one is derivation; what follows is
# the constraint itself.
_DERIVATION_JOIN_RE = re.compile(
    r"(?:,\s*|\s+)(?:\b(?:therefore|thus|hence|so(?!\s+that\b)|meaning|which means|implying that|"
    r"so the constraint is|the constraint is|this means(?: that)?)\b|"
    r"=>|->)\s*[:,]?\s+",
    re.IGNORECASE,
)
# A leading subordinate clause -- "Since the alloy melts at 1400C, the
# blade must be cooled" -- whose main clause is the actual constraint.
_DERIVATION_PREFIX_RE = re.compile(
    r"^(?:since|because|as|given(?: that)?|seeing(?: that)?|"
    r"in order to|to satisfy|due to|owing to)\b[^,]{0,200},\s*",
    re.IGNORECASE,
)
# Normative vocabulary. A line with none of it is a statement about the
# problem, not a bound on the solution.
_NORMATIVE_RE = re.compile(
    r"\b(?:must|shall|should|needs? to|has to|have to|required?|requires?|"
    r"cannot|can't|may not|must not|no more than|at least|at most|under|"
    r"below|above|within|limited to|prohibited|forbidden|avoid|only|"
    r"minimum|maximum|target|budget|not exceed|exceed)\b",
    re.IGNORECASE,
)


def final_derived_constraint(line):
    """
    Reduces one extracted constraint bullet to the constraint itself,
    dropping the reasoning that produced it.

    The phaser's constraint prompt asks for bare bullets, but the test
    prompts it runs on end with "Show reasoning and calculations, not
    just a final answer" -- and the extractor, reading the same text,
    writes the derivation out alongside the bound: "The base alloy cannot
    survive 1400C alone, therefore an internal cooling scheme is
    required." Those strings are not just displayed; each is embedded
    into requirement_vectors, counted by _estimate_by_constraints (so
    derivation prose inflates num_reqs and the budget), and threaded down
    the task graph into every child agent's "Constraints you must
    satisfy" block, where a sentence of reasoning reads as context to
    continue rather than as a bound to meet.

    Returns "" for a line that is pure derivation with no bound in it,
    for the caller to drop.
    """
    if not line:
        return ""
    flat = re.sub(r"\s+", " ", str(line)).strip()
    if not flat:
        return ""

    # Take the text after the LAST derivation connective: a bullet can
    # chain them ("X, so Y, therefore Z") and only the tail is the bound.
    tail = flat
    while True:
        match = None
        for candidate in _DERIVATION_JOIN_RE.finditer(tail):
            match = candidate
        if not match or not tail[match.end():].strip():
            break
        tail = tail[match.end():].strip()

    # Then peel a leading "Since ..., " style subordinate clause.
    peeled = _DERIVATION_PREFIX_RE.sub("", tail).strip()
    if peeled:
        tail = peeled

    if not _NORMATIVE_RE.search(tail):
        # Nothing was derived here -- it is a restatement of the problem.
        # Keep it only if the original had no derivation structure at all,
        # since a plain noun-phrase bullet ("Python 3.11") is still a
        # constraint.
        if tail != flat:
            return ""

    return tail[:1].upper() + tail[1:]


# Self-correction markers that never occur in a constraint, wherever they
# sit in the line. "wait" only counts as an interjection ("Wait," / "wait...")
# so "Wait time must be under 2 s" is not self-talk.
_STRONG_REASONING_RE = re.compile(
    r"(?:^|[^\w])(?:wait\s*(?:[,!]|\.{2,}|…)|hmm+\b|let me\b|on second thought\b|"
    r"fix this\b|we need to check\b)",
    re.IGNORECASE,
)
# First-person / filler openers. These DO occur mid-sentence in real
# constraints ("..., okay, and throughput above 1k rps", "the API I can
# call"), so they only count when they open a clause: start of the line or
# right after a sentence terminator.
_CLAUSE_OPENER_REASONING_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:let's\b|i need to\b|i should\b|i think\b|i'll\b|"
    r"i will\b|i'm\b|i am\b|i must\b|i can\b|actually,|okay,|ok,)",
    re.IGNORECASE,
)
# First-person anywhere in the line: not enough on its own, but together
# with excessive length it marks narrated reasoning rather than a clause.
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i'll|i've|me|my|let's)\b", re.IGNORECASE)
# A numeric range written with an ellipsis ("1...10", "0 … 255").
_NUMERIC_RANGE_RE = re.compile(r"\d\s*(?:\.{3}|…)\s*[-+]?\d")
REASONING_MAX_WORDS = 40


def reasoning_reason(line):
    """
    Why an extracted "constraint" looks like the model thinking out loud,
    or None if it reads as a constraint. See looks_like_model_reasoning.
    """
    if not line:
        return None
    flat = re.sub(r"\s+", " ", str(line)).strip()
    if _STRONG_REASONING_RE.search(flat):
        return "self-correction marker"
    if _CLAUSE_OPENER_REASONING_RE.search(flat):
        return "first-person/filler clause opener"
    if flat.endswith("?"):
        return "phrased as a question"
    if "..." in _NUMERIC_RANGE_RE.sub("", flat).replace("…", "..."):
        return "trailing-off ellipsis"
    if len(flat.split()) > REASONING_MAX_WORDS and _FIRST_PERSON_RE.search(flat):
        return f"over {REASONING_MAX_WORDS} words of first-person narration"
    return None


def looks_like_model_reasoning(line):
    """
    True when an extracted "constraint" is really a line of the model
    thinking out loud, not a constraint.

    Observed: "Wait, I need to check if there's an explicit constraint on
    scheduling... Let me fix this." came out of the phaser's extractor as a
    bullet, survived final_derived_constraint (it contains "need to", which
    reads as normative), and was threaded into child agents' "Constraints
    you must satisfy" block -- where it could never be satisfied and cost
    the run a hard task abandonment.

    Rejected: self-correction markers anywhere; first-person or filler
    words only where they OPEN a clause (mid-sentence "okay," / "I can" is
    ordinary constraint prose); a question; an ellipsis that is not a
    numeric range; and long lines only when they are also first-person --
    length alone never drops a constraint. Callers log every rejection
    (reasoning_reason gives the why), so a wrongly dropped constraint is
    visible in the run log.
    """
    return reasoning_reason(line) is not None


# Lines that can only be source code: a definition/import statement.
_CODE_STATEMENT_RE = re.compile(
    r"^[ \t]*(?:def\s+\w+\s*\(|class\s+\w+\s*[:(]|import\s+[\w.]+\s*$|"
    r"from\s+[\w.]+\s+import\s+\w|#include\s*<|function\s+\w+\s*\(|"
    r"(?:const|let|var)\s+\w+\s*=)",
    re.MULTILINE,
)
# Weaker signals: each can show up in a goal sentence on its own ("compute
# f(x) = x + 1"), so it takes two of them.
_CODE_SIGNAL_RES = (
    re.compile(r"\breturn\s+[\w\[\(\{\"'-]"),        # return <expr>
    re.compile(r"\w\([^()]*\)\s*:"),                  # f(x):
    re.compile(r"[=!<>]=|:=|->|=>"),                  # comparison / arrows
    re.compile(r";\s*$", re.MULTILINE),               # statement terminator
    re.compile(r"[{}]"),                              # braces
    re.compile(r"\bself\.\w"),                        # attribute access on self
    re.compile(r"^(?: {4}|\t)\S", re.MULTILINE),      # indented body line
    re.compile(r"\b\w+\s*=\s*[\w\[\{\(\"']"),         # assignment
)


# ---------------------------------------------------------------------------
# PATCH 25 -- LaTeX is not code.
#
# Run 8 rejected agent_f9d44dd2's arithmetic as software: "The average
# monthly water usage per applicant is $ \frac{9567}{12} = 832.25 $". The
# braces of \frac{..}{..} were one code signal and "20*417=Rs." another, and
# two signals is the bar. Math notation is removed before any code check
# reads the text; what is left is judged exactly as before -- run 8's other
# reject, "charge_per_plot, watering_cost = round(9600/12/20) => (480, 224)",
# has no math span and is still code.
#
# A $...$ span only counts as math when it contains a LaTeX command or a
# braced super/subscript. Currency is written with dollar signs too: "$9,600
# total expense divided into six equal payments of $1,600" is one $...$ span
# of plain prose, and removing it could hide real code between two prices.
# An escaped "\$" (the same REPORT wrote "\$9600") is a literal dollar sign,
# never a delimiter.
# ---------------------------------------------------------------------------

_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+")
_MATH_SPAN_RE = re.compile(
    r"(?<!\\)\$\$(?P<display>.{1,600}?)(?<!\\)\$\$"
    r"|(?<!\\)\$(?P<body>[^$\n]{1,300}?)(?<!\\)\$"
    r"|\\\((?P<paren>.{1,300}?)\\\)"
    r"|\\\[(?P<bracket>.{1,300}?)\\\]",
    re.DOTALL,
)
_BRACE_GROUP = r"\{(?:[^{}]|\{[^{}]*\})*\}"
_BARE_LATEX_RE = re.compile(
    rf"\\[dt]?frac\s*{_BRACE_GROUP}\s*{_BRACE_GROUP}"
    rf"|\\sqrt(?:\s*\[[^\[\]]*\])?\s*{_BRACE_GROUP}"
    rf"|\\(?:text|mathrm|mathbf|mathit|operatorname)\s*{_BRACE_GROUP}"
    r"|\\(?:times|cdot|div|pm|approx|leq|geq|neq|le|ge|sqrt|sum|prod|left|right)\b"
)


def strip_math(text):
    """`text` with math notation replaced by a neutral word, as
    (text, how many spans/commands were removed)."""
    if not text:
        return text, 0
    count = 0

    def _span(m):
        nonlocal count
        body = m.group("body")
        display = m.group("display")
        if body is not None and not (_LATEX_COMMAND_RE.search(body)
                                     or re.search(r"[\^_]\{", body)):
            return m.group(0)          # currency, not math
        if display is not None and not (_LATEX_COMMAND_RE.search(display)
                                        or re.search(r"[\^_=]", display)):
            return m.group(0)
        count += 1
        return " MATH "

    out = _MATH_SPAN_RE.sub(_span, str(text))
    out, bare = _BARE_LATEX_RE.subn(" MATH ", out)
    return out, count + bare


def looks_like_source_code(text):
    """
    True when a generated goal "sentence" is actually code.

    cut_at_code_block/strip_code_fences remove fence MARKERS; when the model
    put code (not prose) inside the fence -- "```python def extract(text):
    return 1" -- stripping leaves the code itself as the root task
    description and goal_vector target. A definition/import statement is
    decisive; otherwise two independent code signals are required, so a
    goal that merely mentions "f(x) = x + 1" is not rejected.
    """
    if not text:
        return False
    text, _ = strip_math(text)      # PATCH 25
    if _CODE_STATEMENT_RE.search(text):
        return True
    return sum(1 for r in _CODE_SIGNAL_RES if r.search(text)) >= 2


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^\s>]{0,40}\|>")
# Split into its two halves so degeneracy_cut can take one without the
# other, and so neither is written down twice.
#
# The LABEL half is the ambiguous one. Under IGNORECASE, "Action: Book the
# venue by Friday." -- an ordinary labelled line in a finished plan -- is
# indistinguishable from the harness's own "ACTION:" protocol line. That is
# harmless where this pattern started: strip_scaffolding_lines REMOVES the
# matching line and keeps everything around it, so a false positive costs
# one line. It is not harmless in degeneracy_cut, which TRUNCATES from the
# match onward -- there a false positive costs the whole rest of the
# answer, and a plan written with "Action:"/"Payload:" labels lost
# everything after its first bullet. degeneracy_cut uses
# _PROTOCOL_SHOUT_RE instead, which is case-SENSITIVE for exactly this
# reason.
_SCAFFOLD_LABEL_RE = re.compile(
    r"^[ \t]*(?:ACTION|PAYLOAD)\s*:.*$",
    re.MULTILINE,
)
_SCAFFOLD_LINE_RE = re.compile(
    r"^[ \t]*Your next action\s*:?.*$"
    r"|^[ \t]*Available actions\s*:?.*$"
    r"|^[ \t]*Your output must be.*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_special_tokens(text):
    """
    Removes any literal "<|...|>" special-token marker from text.

    Guards two distinct leak paths into a stored transcript: a decode
    call that (unlike a sibling call elsewhere that passes
    skip_special_tokens=True) leaves special tokens like <|endoftext|>
    in the decoded string, and a model that has learned to emit a
    special token's string form as ordinary text even when the decoder
    would have suppressed the real token. Matches any <|...|> shape,
    not just tokens seen so far, since a future tokenizer/adapter can
    define different ones.
    """
    if not text:
        return text
    return _SPECIAL_TOKEN_RE.sub("", text)


def strip_scaffolding_lines(text):
    """
    Drops lines that are re-emitted harness formatting -- an "ACTION:"
    or "PAYLOAD:" label, "Your next action", "Available actions", or
    "Your output must be..." -- rather than actual reasoning.

    Free-form reasoning generation is meant to produce prose, but its
    own prompt (and, across a multi-cycle KV-cache continuation, its
    prior output) contains that formatting as instructional text, and
    unconstrained decoding can echo it back verbatim instead of
    reasoning in prose. A stored thought/reasoning transcript should
    only ever contain the latter.
    """
    if not text:
        return text
    text = _SCAFFOLD_LABEL_RE.sub("", text)
    return _SCAFFOLD_LINE_RE.sub("", text)


# Action words the prompt has ever offered, plus the ones agents invent when
# they imitate a menu (RESTART/EXIT/RETRY/ABORT appear nowhere in the real
# prompt). Matched case-SENSITIVELY below: the shouted form is the protocol
# register, so "you must report the result" in ordinary reasoning is left
# alone while "You must RESTART to fix this violation" is not.
_THOUGHT_ACTION_WORDS = r"(?:THINK|SPAWN|TOOL|REPORT|DIE|RESTART|EXIT|RETRY|ABORT)"
# Scaffold-mimicking lines in stored reasoning, found anywhere on the line
# rather than only at its start: a DIE DEBUG dump showed the agent reading
# its own "Your only allowed action is DIE" and "Your next action: RESTART or
# EXIT?" back as if the harness had said them, and obeying.
_THOUGHT_SCAFFOLD_RES = (
    # Case-sensitive ACTION:/PAYLOAD: labels, including markdown-decorated ones
    # ("**ACTION:** DIE", "- PAYLOAD: ...") while preserving prose like "Payload: 1500 kg".
    re.compile(r"^[ \t]*[*_#>`\-]*[ \t]*(?:ACTION|PAYLOAD)[*_`]*[ \t]*:", re.MULTILINE),
    # Headings and sentences lifted from the agent prompt itself.
    re.compile(
        r"^.*(?:"
        r"OUTPUT FORMAT INSTRUCTIONS"
        r"|Your next action"
        r"|Available actions"
        r"|Real actions that exist"
        r"|Your output must be"
        r"|respond with EXACTLY ONE action block"
        r"|Your Previous Thoughts"
        r"|END OF PREVIOUS THOUGHTS"
        r"|VERDICT FROM REVIEWER"
        r"|END VERDICT"
        r"|THINKING BUDGET EXHAUSTED"
        r"|NO ENERGY FOR NEW SUBTASKS"
        r"|You are an AI agent in a colony"
        r").*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    # Claims about which actions exist or are allowed (second/first person harness voice).
    re.compile(
        r"^.*\b(?:your|my)\s+(?:only\s+)?(?:allowed|available|permitted|valid|remaining|next)\s+actions?\b.*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    # Orders to take an action, in the protocol's shouted register.
    re.compile(
        r"^.*\b(?i:you|i)\s+(?i:must|should|can only|may only|have to|need to)"
        r"(?:\s+(?i:now|only|immediately))?\s+" + _THOUGHT_ACTION_WORDS + r"\b.*$",
        re.MULTILINE,
    ),
    # A menu: two or more shouted action words in a list ("THINK, REPORT,
    # DIE", "RESTART or EXIT").
    re.compile(
        r"^.*\b" + _THOUGHT_ACTION_WORDS + r"\b\s*(?:,|/|\||\bor\b)\s*\b"
        + _THOUGHT_ACTION_WORDS + r"\b.*$",
        re.MULTILINE,
    ),
)
# Lines the harness itself writes into thought_process. Never dropped: a
# child's result or a budget note is exactly what the agent must see.
_HARNESS_NOTE_RE = re.compile(
    r"^[ \t]*\[(?:CHILD RESULT|TOOL RESULT|BUDGET\]|REVIEW\]|earlier choice)"
)
_EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")


def sanitize_thought_text(text):
    """
    Stored reasoning with every scaffold-mimicking line removed.

    A superset of strip_scaffolding_lines for text that is fed back to the
    agent as "Your Previous Thoughts": that section is rendered directly
    above the real action menu, so a line the model wrote in the harness's
    own voice -- a fake menu, an "only allowed action", an order to DIE --
    reads as the harness talking. Such lines are dropped whole; the
    reasoning around them is kept. Lines the harness wrote (child results,
    tool results, budget notes) -- including multi-line continuations of a
    TOOL/CHILD RESULT block -- are never touched.
    """
    if not text:
        return text
    kept = []
    in_harness_block = False
    for line in text.split("\n"):
        if _HARNESS_NOTE_RE.match(line):
            in_harness_block = line.lstrip().startswith(("[TOOL RESULT", "[CHILD RESULT"))
            kept.append(line)
            continue
        if in_harness_block:
            if not line.strip():
                in_harness_block = False
            elif not (
                _SCAFFOLD_LABEL_RE.search(line)
                or _THOUGHT_SCAFFOLD_RES[0].search(line)
            ):
                kept.append(line)
                continue
            else:
                in_harness_block = False
        if (
            _SCAFFOLD_LABEL_RE.search(line)
            or _SCAFFOLD_LINE_RE.search(line)
            or any(pattern.search(line) for pattern in _THOUGHT_SCAFFOLD_RES)
        ):
            continue
        kept.append(line)
    return _EXTRA_BLANK_LINES_RE.sub("\n\n", "\n".join(kept))


_DECISION_ACTION_LINE_RE = re.compile(
    r"^[ \t]*[*_#>`\-]*[ \t]*(?:ACTION[*_`]*[ \t]*:[*_`]*[ \t]*)+([A-Za-z]+).*$",
    re.IGNORECASE | re.MULTILINE,
)
_DECISION_VALID_ACTIONS = frozenset(("THINK", "SPAWN", "TOOL", "REPORT", "DIE"))
_DECISION_PAYLOAD_LABEL_RE = re.compile(
    r"^[ \t]*[*_#>`\-]*[ \t]*PAYLOAD[*_`]*[ \t]*:[*_`]*[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


def record_decision_text(text):
    """
    decide()'s raw output as it is kept in thought_process.

    decide() generates straight after the prompt's "Your next action:", so
    its output is the most scaffold-shaped text an agent ever writes, and
    it used to be stored raw -- last, so it filled most of the window the
    next decide() reads back. The ACTION: label becomes a past-tense note
    ("[earlier choice: TOOL]") and the PAYLOAD: label is dropped with its
    content kept, so the agent still knows what it tried; everything else
    goes through sanitize_thought_text.

    The choice and its payload are kept on ONE line, capped, so that
    without_decision_records can remove them whole: the cycle-cap
    fallback builds a REPORT out of recent thought_process, and a record
    of an earlier SPAWN payload is not an answer. Only the last valid
    ACTION block (or last ACTION block if none is valid) is recorded --
    the same block decide()'s parser acts on.
    """
    if not text:
        return text
    matches = list(_DECISION_ACTION_LINE_RE.finditer(text))
    if not matches:
        return sanitize_thought_text(text)
    valid = [m for m in matches if m.group(1).upper() in _DECISION_VALID_ACTIONS]
    last = valid[-1] if valid else matches[-1]
    prose = sanitize_thought_text(text[:matches[0].start()]).strip()
    choice = last.group(1).upper()
    payload = _DECISION_PAYLOAD_LABEL_RE.sub("", text[last.end():])
    if choice == "THINK":
        # A THINK payload IS reasoning: kept as prose, uncapped, so the
        # cycle-cap fallback may still use it. Only the choice is a record.
        payload = sanitize_thought_text(payload).strip()
        return "\n".join(part for part in (prose, "[earlier choice: THINK]", payload) if part)
    payload = " ".join(sanitize_thought_text(payload).split())
    if len(payload) > _DECISION_RECORD_MAX_CHARS:
        payload = payload[:_DECISION_RECORD_MAX_CHARS] + "..."
    record = f"[earlier choice: {choice}] {payload}".rstrip()
    return f"{prose}\n{record}" if prose else record


_DECISION_RECORD_MAX_CHARS = 200
_DECISION_RECORD_LINE_RE = re.compile(r"^[ \t]*\[earlier choice:.*(?:\n|$)", re.MULTILINE)


def without_decision_records(text):
    """thought_process with record_decision_text's one-line records removed,
    for callers that treat recent thoughts as answer text."""
    if not text:
        return text
    return _DECISION_RECORD_LINE_RE.sub("", text)


def dedupe_list_exact(items):
    """
    Removes exact (case/whitespace-insensitive) duplicate entries from a
    list, preserving first-occurrence order. List-level analogue of the
    sentence-level dedupe above -- for cases like a requirements list
    where the LLM repeats an entire bullet verbatim rather than a
    sentence within one string.
    """
    seen = set()
    deduped = []
    for item in items:
        key = item.strip().lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


# PATCH 38. Words whose trailing period is part of the word, not the end of
# a sentence. Run 17's root REPORT was cut at "coverage of Rs." -- twice --
# and the judge rejected both for leaving out the fee. Lowercased, without
# the final period. "etc." is left out on purpose: it usually DOES end the
# sentence it closes.
SENTENCE_ABBREVIATIONS = frozenset({
    "rs", "e.g", "i.e", "vs", "dr", "mr", "mrs", "ms",
})
# Words that are an abbreviation in "No. 4" / "approx. 750" but also end real
# sentences ("The answer is no.", "Water for 30 min."). Joined to what follows
# only when that starts with a digit or a lowercase letter.
SENTENCE_ABBREVIATIONS_IF_CONTINUED = frozenset({
    "no", "nos", "approx", "st", "fig", "est", "min", "max", "avg", "dept",
})


def _abbreviation_word(piece):
    """The last word of `piece` without brackets/quotes and its final
    period, lowercased, when `piece` ends on '.'; else None."""
    piece = str(piece).rstrip()
    if not piece.endswith("."):
        return None
    words = piece.split()
    if not words:
        return None
    return words[-1].lstrip("([{\"'").rstrip(".").lower()


def _abbreviation_joins(before, after) -> bool:
    """PATCH 38. True when the period ending `before` belongs to an
    abbreviation, so `before` and `after` are one sentence."""
    word = _abbreviation_word(before)
    if word is None:
        return False
    if word in SENTENCE_ABBREVIATIONS:
        return True
    if word in SENTENCE_ABBREVIATIONS_IF_CONTINUED:
        nxt = str(after).lstrip()[:1]
        return bool(nxt) and (nxt.isdigit() or nxt.islower())
    return False


def _ellipsis_joins(before, after) -> bool:
    """True when `before` ends in '...' and `after` continues the same sentence
    (e.g. '7.777... (70/9), but', '2.333... = 7/3', '2.933... ≈ 3')."""
    if not re.search(r"\.{3,}$", str(before or "").rstrip()):
        return False
    nxt = str(after or "").lstrip()[:1]
    return bool(nxt) and (nxt.islower() or nxt in "(=≈~+-*/×÷<>≤≥0123456789")


def split_sentences(text) -> list:
    """`text` split into sentences on '.', '!' or '?' followed by
    whitespace, except after an abbreviation (PATCH 38) or an inline
    ellipsis continued on the same sentence: "Rs. 750 per plot." and
    "7.777... (70/9), but..." stay one sentence."""
    if not text:
        return []
    pieces = re.split(r'(?<=[.!?])\s+', str(text).strip())
    sentences = []
    for piece in pieces:
        if not piece.strip():
            continue
        if sentences and (_abbreviation_joins(sentences[-1], piece)
                          or _ellipsis_joins(sentences[-1], piece)):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def trim_to_sentences(text, max_sentences: int = 3, max_words: int = 60, marker: bool = True):
    """
    Hard-trims free text to the first few whole sentences.

    Belt-and-braces companion to the REPORT generation budget in
    _ActionPayloadStop: even with generation capped, a REPORT payload has
    no closing token, so what arrives at the judge can still be several
    paragraphs of restatement wrapped around a one-line answer. The judge
    reads the whole thing and rejects it for padding. Trimming to the
    first 2-3 sentences before judging keeps the part that actually
    answers the subtask ("list the waste types" -> the list) and drops
    the trailing self-commentary.

    Two independent bounds, whichever bites first: max_sentences, and
    max_words across the kept sentences. The word bound exists because
    "three sentences" is not a length -- three run-on sentences are
    exactly the output this is meant to catch.

    Never slices mid-sentence: if the first sentence alone already blows
    the word budget it is kept whole, same soft-target contract as
    _join_within_budget.

    marker=False suppresses the trailing "[...]". Callers trimming text
    that a JUDGE will read should pass it: an explicit truncation mark
    is honest about what happened to the string, but it also tells the
    judge the answer is cut off, which is the opposite of the signal a
    trim is trying to produce. Keep the marker where a human or a later
    agent reads the string and needs to know something was dropped.
    """
    if not text:
        return text
    stripped = str(text).strip()
    sentences = split_sentences(stripped)
    if not sentences:
        return stripped

    kept = []
    words = 0
    for s in sentences[:max_sentences]:
        s_words = len(s.split())
        if kept and words + s_words > max_words:
            break
        kept.append(s)
        words += s_words

    if not kept:
        kept = [sentences[0]]

    result = " ".join(kept).strip()
    if marker and len(kept) < len(sentences):
        result += " [...]"
    return result


def first_clause(text, max_chars: int = 120):
    """
    Reduces a block of critique prose to one short clause.

    The judge's tier-3 critique is written as flowing prose, and it used
    to be pasted into the next agent's prompt nearly whole. At that
    length and in that register it is indistinguishable from the agent's
    own "Previous Thoughts" section sitting a few lines below it -- so
    the model does not read it as a verdict to act on, it reads it as
    reasoning it was already producing and simply continues it. Cutting
    it to a single clause removes enough prose texture that it can only
    be read as a label.
    """
    if not text:
        return ""
    flat = re.sub(r"\s+", " ", str(text)).strip()
    if not flat:
        return ""
    # First sentence (abbreviation-aware), then first clause within it.
    sents = split_sentences(flat)
    first = sents[0].strip() if sents else flat
    if len(first) > max_chars:
        clause = re.split(r'\s[-—;:]\s|,\s', first, maxsplit=1)[0].strip()
        first = clause if clause else first
    if len(first) > max_chars:
        first = first[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-") + "..."
    return first.rstrip()


# J-15. Words that say something is wrong, and phrases that use them to say nothing is.
_FAULT_RE = re.compile(
    r"\b(?:in(?:correct|valid|accurate|complete|consistent|sufficient)\w*|un(?:supported|justified|related|verified|grounded)"
    r"|wrong\w*|mis(?:s|ses|sed|sing|takes?|taken|takenly|applie[sd]|apply|calculat\w+|comput\w+|interpret\w*|represent\w*|read\w*|stat\w+)"
    r"|errors?|erroneous\w*|omit\w*|omission|fail(?:s|ed|ing|ure)?|lacks?|lacking|ignor(?:es?|ed|ing)|flaw\w*|contradict\w*"
    r"|leaves? out|left out|forgot(?:ten)?|forgets?|exceed(?:s|ed|ing)?|over(?:stat\w*|estimat\w*|count\w*)|under(?:stat\w*|estimat\w*|count\w*)"
    r"|differs?|discrepanc\w*|mismatch\w*|neglect\w*|disregard\w*|skip(?:s|ped|ping)?|never"
    r"|off-topic|irrelevant|tangent\w*|instead|without|cannot|unclear|fabricat\w*|hallucinat\w*"
    r"|only (?:accounts?|includes?|adds?|covers?|counts?|answers?|provides?|gives?|states?|lists?|addresses|calculates?|considers?)"
    r"|(?:not|n't)(?! only\b))\b|n't\b", re.IGNORECASE)
_NO_FAULT_RE = re.compile(
    r"\b(?:no|without(?: any)?|not (?:contain|have|include|introduce|show|make) any|free (?:of|from)|nor|never)\s+(?:\w+\s+){0,3}?"
    r"(?:errors?|mistakes?|flaws?|omissions?|contradictions?|tangents?|issues?|irrelevant|missing|unsupported|incorrect|invalid|discrepanc\w*|mismatch\w*)(?:\s+\w+)?"
    r"|\bnot (?:a |an )?(?:\w+ )?(?:tangent\w*|wrong|incorrect|off-topic|irrelevant|missing|an? error|required|needed|necessary)\b"
    r"|\bwithout (?:tangents?|unnecessary|needing|any (?:unnecessary|extra))\b"
    r"|\b(?:nor\s+(?:does|did|is|has)\s+(?:it|the\s+output)\s+|(?:does|did)\s+not\s+|doesn't\s+|didn't\s+|never\s+|not\s+)"
    r"(?:mis(?:s|ses|sed|sing|appl\w*|calculat\w*|comput\w*|interpret\w*|represent\w*|read\w*|stat\w*)"
    r"|omit\w*|fail\w*|ignor\w*|contradict\w*|lack\w*|exceed\w*|over(?:stat\w*|estimat\w*|count\w*)|under(?:stat\w*|estimat\w*|count\w*)"
    r"|skip\w*|forgot\w*|forgets?|fabricat\w*|hallucinat\w*|differ\w*|neglect\w*|disregard\w*|leave\s+out)\b", re.IGNORECASE)
_PIVOT_RE = re.compile(r"[,;:.]?\s+(?:but|however|yet|although|though|whereas)\b,?\s+", re.IGNORECASE)
_PIVOT_START_RE = re.compile(r"^(?:but|however|yet|unfortunately|nevertheless|still)\b,?\s*", re.IGNORECASE)
_NEG_PRAISE_LB = (
    r"(?<!not )(?<!n't )(?<!never )(?<!cannot )"
    r"(?<!not fully )(?<!not actually )(?<!not quite )(?<!not entirely )"
    r"(?<!fails to )(?<!failed to )(?<!failing to )"
)
_PRAISE_RE = re.compile(
    _NEG_PRAISE_LB + r"\b(?:correctly|accurately|matches|aligns with)\b"
    r"|\b(?:is|are|was|were|a|looks)\s+(?:(?!not\b|never\b|hardly\b|barely\b|scarcely\b)\w+ly\s+)?(?:correct|accurate|valid|right)\b",
    re.IGNORECASE)
_PRAISE_THAT_RE = re.compile(
    r"(?:" + _NEG_PRAISE_LB + r"\b(?:correctly|accurately)\s+\w+(?:\s+out)?"
    r"|\b(?:is|are|was|were)\s+(?:(?!not\b|never\b|hardly\b|barely\b|scarcely\b)\w+ly\s+)?(?:correct|accurate|valid|right)\b"
    r"(?:\s+in\s+\w+ing)?)\s+that\b[^,;.!?]*",
    re.IGNORECASE)
_BARE_NOT_RE = re.compile(r"\b(?:not|cannot)\b|n't\b", re.IGNORECASE)


# "The agent's output of 3378.63 m/s is incorrect." -- a ruling without its reason.
_BARE_COPULA_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:\w+ly\s+)?(?:incorrect|wrong|invalid|inaccurate|not\s+(?:correct|right|valid|accurate))"
    r"(?:\s+(?:for|based on|given|under|according to)\b[^,;:]*)?[.!]?$", re.IGNORECASE)
_BARE_MISMATCH_RE = re.compile(
    r"\b(?:does|do|did)\s+not\s+(?:match|align\s+with)\s+(?:the\s+)?(?:correct|expected|required|subtask'?s|given|derived)?\s*"
    r"(?:calculation|result|value|answer|parameters?|figures?|requirements?|computation)s?"
    r"(?:\s+(?:derived|based|given|from|for|in)\b[^,;:]*)?[.!]?$", re.IGNORECASE)
_REASON_RE = re.compile(
    r"\b(?:because|since|due to|instead|rather than|exceed\w*|must|should|which means|so\s+(?:the|it|this|that)\b)\b",
    re.IGNORECASE)
_BARE_PREFIX_FAULT_RE = re.compile(
    r"\b(?:not\s+achiev\w*|omit\w*|omission|leaves?\s+out|left\s+out|miss(?:es|ed|ing)?|forgot(?:ten)?|forgets?"
    r"|without\b|only\s+(?:accounts?|includes?|adds?|covers?|counts?)|ignor\w*|fail(?:s|ed|ing)?|contradict\w*|lacks?|lacking)\b",
    re.IGNORECASE)


def _is_bare_fault(sentence) -> bool:
    s = str(sentence or "").strip()
    if not s or len(split_sentences(s)) > 1 or ";" in s or ": " in s:
        return False
    m = _BARE_COPULA_RE.search(s) or _BARE_MISMATCH_RE.search(s)
    if not m or _REASON_RE.search(s):
        return False
    return not _BARE_PREFIX_FAULT_RE.search(s[:m.start()])


def _names_fault(text) -> bool:
    text = _NO_FAULT_RE.sub(" ", text)
    # Strip negation inside reported-fact praise ("correctly states that W is not eligible"),
    # but keep contrasts outside that clause (", not 1,310", ", without ...", ", instead of ...").
    text = _PRAISE_THAT_RE.sub(lambda m: _BARE_NOT_RE.sub(" ", m.group(0)), text)
    return bool(_FAULT_RE.search(text))


def complaint_clause(text, max_chars: int = 160, joined_chars=None) -> str:
    """
    J-15. What a rejecting critique says is WRONG, in one or two short sentences, or "".

    first_clause kept the opening sentence, and the judge often opens with what
    is right: "correctly adds 420 and 380 to get 800, but it misses the third
    number" reached the next agent as "correctly adds 420 and 380 to get 800".
    Here the first sentence naming a fault is taken; too long, it loses the
    praise in front of its "but" first. Word cues only: a critique with no cue
    gives its first clause, unless that is praise, which under a FAILED header
    says the opposite of the ruling.

    "The output of 3378 is incorrect." names the fault and not the reason: 34 of
    154 notes in the GPU run of 26 December stopped there. Such a sentence, or one
    after a "but" that names no fault, brings the next one that says more, up to
    joined_chars together.
    """
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    flat = re.sub(r"[*_`]*\bVERDICT[*_`]*\s*:[\s*_`]*(?:accept|reject)\w*[*_`.]*", " ", flat, flags=re.IGNORECASE)
    flat = re.sub(r"^[\s*_`]*REASONING[*_`]*\s*:[\s*_`]*", "", flat).strip()
    sentences = split_sentences(flat)
    found = None   # (index, sentence, where its complaint starts)
    for i, sentence in enumerate(sentences):
        start = _PIVOT_START_RE.match(sentence)
        body = sentence[start.end():] if start else sentence
        if not re.search(r"\w", body):   # the critique stopped at "However,"
            continue
        cut = _PIVOT_RE.search(body)
        at = cut.end() if cut and body[cut.end():] and not _names_fault(body[:cut.start()]) else 0
        if not (start or at or _names_fault(body)):
            continue
        sure = start or at or not _PRAISE_RE.search(body)
        if sure or found is None:
            found = (i, body, at)
        if sure:
            break
    if found is None:
        first = first_clause(flat, max_chars=max_chars)
        if not re.search(r"\w", _PIVOT_START_RE.sub("", first)):
            return ""
        return "" if _PRAISE_RE.search(first) else first
    i, picked, at = found
    if len(picked) > max_chars and at:
        tail = picked[at:]
        # "but this is incorrect" says nothing without what "this" is.
        room = max_chars - len(tail) - len("... but ")
        if re.match(r"(?:this|that|these|it is)\b", tail, re.IGNORECASE) and room >= 40:
            picked = picked[:room].rsplit(" ", 1)[0].rstrip(" ,;:-(") + "... but " + tail
        else:
            picked = tail
    limit = max_chars
    if len(picked) < 45 or _is_bare_fault(picked) or not _names_fault(picked):
        more = next((s for s in sentences[i + 1:i + 3]
                     if re.search(r"\w", _PIVOT_START_RE.sub("", s))
                     and not _is_bare_fault(s)
                     and (_names_fault(s) or not _PRAISE_RE.search(s))), None)
        if more:
            picked += " " + more
            limit = joined_chars if joined_chars is not None else (240 if max_chars == 160 else max_chars)
    picked = picked[0].upper() + picked[1:]
    if len(picked) > limit:
        picked = picked[:limit - 3].rsplit(" ", 1)[0].rstrip(" ,;:-(") + "..."
    return picked


# A sentence terminator, plus any closing quotes/brackets that belong with
# it -- so 'he said "stop."' walks back to the quote, not to the period.
_SENTENCE_END_RE = re.compile(r'[.!?]["\'\)\]]*')
_SENTENCE_END_AT_END_RE = re.compile(r'[.!?]["\'\)\]]*$')

# Words that make two otherwise equal questions different ones: each group maps
# a meaning to the words for it.
_CONTRASTS = tuple({k: frozenset(v.split()) for k, v in g.items()} for g in (
    {"low": "minimum min minimal minimise minimize minimising minimizing smallest least lowest cheapest fewest shortest",
     "high": "maximum max maximal maximise maximize maximising maximizing largest greatest most highest dearest longest"},
    {"first": "first earliest initial", "last": "last latest final"},
    {"before": "before", "after": "after"},
    {"up": "increase increases gain rise", "down": "decrease decreases loss fall"},
    {"upper": "upper top", "lower": "lower bottom"},
    {"in": "inbound incoming import", "out": "outbound outgoing export"},
    {"mean": "mean average expected expectation", "median": "median", "mode": "mode",
     "variance": "variance", "deviation": "deviation"},
    {"revenue": "revenue income", "cost": "cost costs expense expenses", "profit": "profit margin"},
    {m: m for m in "january february march april june july august september october november december".split()},
    {d: d for d in "monday tuesday wednesday thursday friday saturday sunday".split()},
    {c: c for c in "north south east west".split()},
    {m: m for m in "breakfast lunch dinner".split()},
))
_NEGATION_RE = re.compile(r"\b(?:not|never|without|except|excluding|cannot)\b|n't\b", re.IGNORECASE)
_NAME_TOKEN_RE = re.compile(r"[A-Za-z]+[-_]?\d[\w-]*|\d+[A-Za-z]\w*|(?<![\w'\u2019])[A-Za-z](?![\w'\u2019])")


def _names_in(text) -> set:
    """What a question is about by name: single letters ("record X", "find p"),
    codes ("T3", "R-12") and capitalised words inside a sentence ("Bus 4 to
    Delhi"). The words "a" and "I" are not names; neither is an "A" that opens
    a sentence."""
    out = {m.group(1).lower() for m in re.finditer(r"(?<=[a-z,;] )([A-Z][a-z]{2,})\b", text)}
    for m in _NAME_TOKEN_RE.finditer(text):
        token, before = m.group(0), text[:m.start()].rstrip()
        if token in ("a", "I") or (token == "A" and (not before or before[-1] in ".!?:")):
            continue
        out.add(token)
    return out


def asks_differ(a, b, strict=True):
    """Why two task descriptions ask for different things, or None when nothing
    here tells them apart. A sentence embedding hardly sees one changed number,
    letter or "minimum"/"maximum" ("cutoff 12" / "cutoff 14" score 0.97), so a
    similarity score may link two tasks only when this finds nothing.

    strict: any figure or name in one and not the other counts. Otherwise `b`
    is finished work on the same part and only what `a` asks BEYOND it counts:
    b may say more, but a figure or a question only a has was never worked on
    ("the total cost" was finished; "the total cost, doses at 180 each, and
    the remaining budget" was not)."""
    a, b = str(a or ""), str(b or "")

    def clash(x, y):
        return x != y if strict else bool(x - y)
    if clash(set(figure_values(a)), set(figure_values(b))):
        return "different figures"
    # A capitalised word the other text also has in lower case is no name.
    low_a, low_b = a.lower(), b.lower()
    names_a = {n for n in _names_in(a) if len(n) < 3 or n.lower() not in low_b}
    names_b = {n for n in _names_in(b) if len(n) < 3 or n.lower() not in low_a}
    if clash(names_a, names_b):
        return "different names or labels"
    if bool(_NEGATION_RE.search(a)) != bool(_NEGATION_RE.search(b)):
        return "one is negated"
    words_a, words_b = set(re.findall(r"[a-z]+", low_a)), set(re.findall(r"[a-z]+", low_b))
    for group in _CONTRASTS:
        means_a = {k for k, ws in group.items() if words_a & ws}
        means_b = {k for k, ws in group.items() if words_b & ws}
        if means_a and means_b and (means_a != means_b if strict else not means_a & means_b):
            return f"{'/'.join(sorted(means_a))} against {'/'.join(sorted(means_b))}"
    if not strict:
        for ask, fraction, _ in ask_coverage(request_asks(a), b):
            if fraction == 0:
                return f"also asks to {ask[:40]!r}"
    return None


_REDO_WORDS = frozenset("redo retry rerun repeat again once more please try attempt second another time now "
                        "the this that a sub task subtask step part correctly carefully properly".split())


def redo_key(text) -> str:
    """The words of a task without the ones that only say "do it again", so
    "Find p. Redo the subtask." is the question "Find p"."""
    words = re.findall(r"[a-z0-9.]*[a-z0-9]", str(text or "").lower())
    return " ".join(w for w in words if w not in _REDO_WORDS)


# A stated answer ("Answer: C", "the final answer is 9.5 kg").
_STATED_ANSWER_RE = re.compile(r"\banswer\s*(?:is\b|:|=)\s*(.+)$", re.IGNORECASE | re.DOTALL)
_SHORT_ANSWER_RE = re.compile(
    r"^[\s*`$(\[]*(?:(?:option\s+)?[A-Ha-h](?=[\s`$]*$|[\s`$]*[.,;:)*(])|yes\b|no\b|true\b|false\b|[^\s]*\d)", re.IGNORECASE)


def states_short_answer(sentence) -> bool:
    """True when `sentence` ends on a complete short answer: a label, then an
    option letter, a yes/no or a figure, in at most 5 words, and not stopped
    mid-expression ("Answer: 12 +")."""
    m = _STATED_ANSWER_RE.search(str(sentence or "").strip())
    if not m:
        return False
    value = m.group(1).strip()
    value = value.removesuffix("**").rstrip("`$ ")   # markdown around the answer
    return (bool(value) and bool(_SHORT_ANSWER_RE.match(value)) and len(value.split()) <= 5
            and value[-1] not in "+-*/=,:;(["
            and value.split()[-1].lower() not in ("an", "the", "of", "and", "or", "to", "is", "times", "plus", "minus", "per"))


def trim_report(text, max_sentences: int = 3, max_words: int = 60):
    """trim_to_sentences for a REPORT, never losing the stated answer or key
    later figures/totals while keeping appended sentences bounded."""
    trimmed = trim_to_sentences(text, max_sentences=max_sentences, max_words=max_words, marker=False)
    all_sents = [s.strip() for s in split_sentences(str(text or "").strip()) if s.strip()]
    stated = [s for s in all_sents if states_short_answer(s)]
    tail_answer = stated[-1] if stated and stated[-1] not in trimmed else None

    # Collect later figure-bearing sentences that introduce new values, excluding
    # tail_answer (which is always appended last if present).
    seen_vals = set(figure_values(trimmed))
    extra = []
    for sentence in all_sents:
        if sentence == tail_answer or sentence in trimmed:
            continue
        if re.search(r"\d", sentence):
            vals = set(figure_values(sentence))
            if vals - seen_vals:
                extra.append(sentence)
                seen_vals |= vals

    # Bound appended figure sentences so long tables/lists cannot defeat trimming,
    # always preserving the last new-figure sentence (typically the final total).
    extra_limit = max(3, int(max_sentences))
    word_cap = max(int(max_words) * 3, 180)
    if len(extra) > extra_limit:
        extra = extra[:extra_limit - 1] + [extra[-1]]
    if extra:
        kept_extra = []
        words_used = len(trimmed.split())
        last_extra = extra[-1]
        for s in extra[:-1]:
            w = len(s.split())
            if words_used + w + len(last_extra.split()) <= word_cap:
                kept_extra.append(s)
                words_used += w
        kept_extra.append(last_extra)
        trimmed = f"{trimmed} {' '.join(kept_extra)}".strip()

    if tail_answer and tail_answer not in trimmed:
        trimmed = f"{trimmed} {tail_answer}".strip()
    return trimmed


def drop_incomplete_tail(text):
    """
    Drops a trailing partial sentence, keeping everything up to and
    including the last '.', '!' or '?'.

    This is what a REPORT generation budget produces: the cap fires
    mid-sentence, because a free-text REPORT has no closing token to wait
    for (see _ActionPayloadStop.REPORT_MAX_NEW_TOKENS). A hard cut leaves a
    stump -- "...and the timing guide should allow roughly fifteen min" --
    which reads to the judge as an answer that gave up halfway. Walking
    back to the last complete sentence turns the same generation into a
    shorter but finished answer.

    Runs BEFORE trim_to_sentences rather than replacing it: this decides
    where the text legitimately ends, trim_to_sentences then decides how
    much of it the judge should read.

    Returns the text unchanged when it already ends on a terminator, and
    when it contains no terminator at all -- notably a REPORT that is one
    unfinished throat-clearing clause, or a bare bullet list whose last
    item was cut. Leaving those intact is deliberate: an answer that never
    completed a single sentence is exactly what the judge's empty-answer
    checks exist to catch, and silently emptying it here would hide that.

    Deliberately unguarded against the case where the only complete
    sentence IS the preamble ("The guide is structured as follows. Fifteen
    minutes per rou" -> the preamble alone). Suppressing the walk-back
    there would just hand the judge the stump instead, which it rejects
    anyway; the fix for that shape is the REPORT prompt line telling the
    model to lead with the answer, not a heuristic here.
    """
    if not text:
        return text
    stripped = str(text).rstrip()
    if not stripped:
        return text

    # Already ends on a terminator: unchanged, whatever the last word is
    # ("Water for 30 min." is a finished sentence).
    if _SENTENCE_END_AT_END_RE.search(stripped):
        return text

    last_end = None
    for match in _SENTENCE_END_RE.finditer(stripped):
        end = match.end()
        if end < len(stripped) and not stripped[end].isspace():
            continue
        if _abbreviation_joins(stripped[:end], stripped[end:]):
            continue
        if re.search(r"(?:^|[\n\r]\s*|(?:step|item|part)\s+)\d+\.$", stripped[:end], re.IGNORECASE):
            continue
        last_end = end

    if last_end is None or last_end == len(stripped):
        return text
    tail_after = stripped[last_end:]
    # "...every rule. Answer: C" is a finished answer without its full stop.
    if states_short_answer(tail_after):
        return text
    if "\n" in tail_after:
        last_line = tail_after.rsplit("\n", 1)[-1].strip()
        if last_line and len(last_line) <= 60 and not last_line.endswith((":", ",", ";", "(", "-")):
            return text
        if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+\S|^[A-Za-z0-9 _()/%-]{1,50}[:=]\s*\S", last_line):
            return text
    return stripped[:last_end]


# ---------------------------------------------------------------------------
# Closer-cycling degeneration
#
# A third repetition shape, distinct from the two the dedupe helpers above
# handle and invisible to both. Observed verbatim at the end of a REPORT:
#
#   "...Ready. Finalized. Deploying. Deployment. Done. Ready for review.
#    Submitted. Confirmed. Completed."
#
# No SENTENCE repeats, so dedupe_and_cap and dedupe_global_and_cap both
# pass it through untouched. No TOKEN repeats either, so a token-level
# repetition_penalty has nothing to bite on. The model is cycling
# synonyms for "finished": semantically stuck while lexically novel at
# every step, which is precisely the blind spot between those two
# mechanisms.
#
# DETECTION IS DELIBERATELY NARROW. The first attempt here used prosody
# alone -- a run of N consecutive sub-four-word sentences -- on the theory
# that real prose does not do that. It does: "Here are the steps. 1. Buy
# milk. 2. Buy eggs. 3. Buy flour." splits into exactly that shape (the
# enumerators become their own one-word sentences), and the tail-trimmer
# below cut a real shopping list down to "Here are the steps." A short
# list and a closer-cycle are genuinely indistinguishable by length, so
# length is used only as a gate, and the actual decision is made against
# a vocabulary of completion/status stems.
#
# The cost of that choice, stated plainly: this catches the COMPLETION
# flavour of synonym-cycling and nothing else. A model that cycles
# synonyms in some other register ("Furthermore. Moreover. Additionally.")
# passes straight through. Extending _CLOSER_STEMS is how that gets
# handled; a general semantic-redundancy check needs embeddings, which
# this module deliberately does not depend on (see the module docstring --
# re only). Precision was chosen over recall on purpose: a false negative
# leaves filler in the output, a false positive silently deletes a real
# answer.
# ---------------------------------------------------------------------------

CLOSER_MIN_RUN = 4    # consecutive closer sentences before it counts
CLOSER_MAX_WORDS = 3  # a closer sentence is short; longer ones are real prose

# Matched as PREFIXES, so one entry covers a word's inflections
# ("deploy" -> deploying / deployed / deployment). Over-broad matches are
# possible in principle ("end" also prefixes "endorse") but are gated by
# the all-content-words rule and the length limit below, which together
# require the ENTIRE sentence to be nothing but closers.
_CLOSER_STEMS = (
    "done", "ready", "complet", "finish", "final", "submit", "confirm",
    "deploy", "verif", "approv", "review", "acknowledg", "understood",
    "noted", "ok", "yes", "end", "clos", "sent", "deliver", "ship",
    "resolv", "success", "pending", "process", "execut", "initiat",
    "start", "launch", "accept", "valid", "check", "sign",
)

# Function words that carry no content, so they neither make a sentence a
# closer nor disqualify it ("Ready for review" is still a pure closer).
_CLOSER_STOPWORDS = frozenset((
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "for", "of", "in", "on", "at", "as", "and", "or", "it", "its",
    "this", "that", "these", "those", "all", "we", "i", "you", "now",
    "has", "have", "had", "will", "would", "can", "not", "no", "up",
))

_WORD_CLEAN_RE = re.compile(r"[^a-z]")


def _sentence_list(text):
    """Sentences as split everywhere else in this module (abbreviation-aware), blanks dropped."""
    return split_sentences(text)


def _is_closer_sentence(sentence, max_words=CLOSER_MAX_WORDS):
    """True when a sentence is short AND made of nothing but completion words.

    Both halves are required. "Confirmed." qualifies; "Buy milk."  fails on
    vocabulary (buy/milk are not closers); "The migration completed
    successfully after all four services restarted." fails on length even
    though it is about completion -- it is a real sentence carrying real
    information, and length is the cheapest signal that says so.
    """
    words = [w for w in (_WORD_CLEAN_RE.sub("", w.lower()) for w in sentence.split()) if w]
    if not words or len(words) > max_words:
        return False
    content = [w for w in words if w not in _CLOSER_STOPWORDS]
    if not content:
        return False
    return all(w.startswith(_CLOSER_STEMS) for w in content)


def has_closer_run(text, min_run=CLOSER_MIN_RUN, max_words=CLOSER_MAX_WORDS):
    """True when `text` contains a run of `min_run` consecutive closer sentences.

    Used as a degeneracy SIGNAL (see Agent._looks_degenerate), so it looks
    anywhere rather than only at the tail: during streaming generation the
    run is at the tail by construction, and after the fact a run buried
    mid-answer is just as much evidence that the generation collapsed.
    """
    if not text:
        return False
    run = 0
    for s in _sentence_list(text):
        run = run + 1 if _is_closer_sentence(s, max_words) else 0
        if run >= min_run:
            return True
    return False


def trim_closer_tail(text, min_run=CLOSER_MIN_RUN, max_words=CLOSER_MAX_WORDS):
    """Drop a TRAILING run of closer sentences.

    Trimming is restricted to the tail even though detection is not: a run
    buried mid-text has real content after it that cutting there would
    destroy, whereas a run reaching the end of the text has nothing after
    it to preserve. Returns the text unchanged when the trailing run is
    shorter than min_run, and when trimming would leave nothing behind --
    an answer that is ENTIRELY closers is a failure the judge's own
    emptiness checks should see, not something to silently blank out here
    (same reasoning as drop_incomplete_tail).

    Returns a PREFIX of the input rather than a rejoin of the sentences it
    kept, the same way degeneracy_cut does. Rejoining flattened a bulleted
    answer into one paragraph as the price of removing its trailing
    "Done. Submitted. Confirmed." -- a cut that changes the layout of the
    part it kept is doing more than it says.
    """
    if not text:
        return text
    text = str(text)
    spans = _sentence_spans(text)
    if not spans:
        return text

    cut = len(spans)
    while cut > 0 and _is_closer_sentence(text[spans[cut - 1][0]:spans[cut - 1][1]].strip(),
                                          max_words):
        cut -= 1

    if len(spans) - cut < min_run or cut == 0:
        return text
    return text[:spans[cut - 1][1]].rstrip()


# ---------------------------------------------------------------------------
# Echo tails: closer-cycling's cousin.
#
# Observed at the end of a promoted REPORT:
#
#   "...Nothing else seems necessary at this stage. Exactly five. Done. Five."
#
# Only one of those fragments is a closer, so trim_closer_tail's run never
# starts, and none of them repeats a sentence, so the dedupe helpers pass
# it through. What the others have in common is that they say nothing new:
# "Five." re-uses a word the answer already used. The model has finished
# and is muttering its answer back to itself.
#
# Same precision-first stance as the closer trimmer. A fragment only counts
# when it is at most two words and either opens on a confirmation word
# ("Exactly five.") or has every content word be a closer, a confirmation
# word, or a word used elsewhere in the text. The
# run must include at least one real closer, which is what separates
# "Five. Done." from the tail of a short list. The run is left alone when
# the sentence before it is a question, since a one-word tail there may be
# the answer to it: "Is it feasible? Yes. Done."
#
# min_run is 2, not trim_closer_tail's 4, because this runs after the
# report-trim has cut a REPORT down to three sentences. The observed
# four-fragment tail arrives here as "Exactly five. Done.".
# ---------------------------------------------------------------------------

ECHO_MIN_RUN = 2
ECHO_MAX_WORDS = 2

_ECHO_CONFIRM_STEMS = ("exact", "correct", "indeed")

# A whole sentence that only says the answer is over: "Nothing else seems
# necessary at this stage." It is too long to be a fragment, but it carries
# nothing, so at the tail it joins the run and counts as its closer. A run
# holding one is cut even when it is shorter than min_run, since the
# report-trim can leave the sign-off as the last sentence on its own.
# Whole-sentence matches only, so "Nothing else is needed for the pump to
# start once the valve is open." is real content and stays. "No" needs a
# "further/other/..." after it: "No permit is required." is an answer.
_SIGNOFF_RE = re.compile(
    r"^(?:"
    r"(?:nothing\s+(?:else|more|further)|no\s+(?:further|other|additional|more))"
    r"\s+(?:\w+\s+)?(?:is|are|seems?|appears?)\s+(?:to\s+be\s+)?"
    r"(?:needed|necessary|required)"
    r"|that(?:'s|\s+is)\s+(?:all|it)"
    r"|this\s+(?:completes|concludes)\s+(?:the|this|my)\s+(?:task|answer|report)"
    # PATCH 32 (cont.). Run 10 shipped "...two warnings. Final check passed."
    # "passed" is no closer stem and the sentence is too long for the echo
    # trimmer, so only this whole-sentence match can cut it, and only at the
    # tail. "The final check passed inspection on three plots." is content.
    r"|(?:final\s+checks?|all\s+checks)\s*[:\-]?\s*(?:passed|completed?|ok|done)"
    r")(?:\s+(?:at|for)\s+(?:this|the)\s+(?:stage|point|time|moment))?[.!]?$",
    re.IGNORECASE,
)

_QUESTION_END_RE = re.compile(r"\?[\"'\)\]]*$")


def _letter_words(sentence):
    """Lowercased letters-only words, the same cleaning _is_closer_sentence uses."""
    return [w for w in (_WORD_CLEAN_RE.sub("", w.lower()) for w in sentence.split()) if w]


def trim_echo_tail(text, min_run=ECHO_MIN_RUN, max_words=ECHO_MAX_WORDS):
    """Drop a trailing run of fragments that only restate the answer or sign off.

    Returns a prefix of the input, like trim_closer_tail, so the layout of
    the kept part is unchanged. Returns the text unchanged when the run is
    shorter than min_run (and holds no sign-off sentence), has no closer in
    it, follows a question, or is the whole text.
    """
    if not text:
        return text
    text = str(text)
    spans = _sentence_spans(text)
    if not spans:
        return text

    sentences = [text[start:end].strip() for start, end in spans]
    per_sentence = [_letter_words(s) for s in sentences]
    totals = {}
    for words in per_sentence:
        for w in words:
            totals[w] = totals.get(w, 0) + 1

    cut = len(spans)
    saw_closer = saw_signoff = False
    while cut > 0:
        if _SIGNOFF_RE.match(sentences[cut - 1]):
            saw_closer = saw_signoff = True
            cut -= 1
            continue
        words = per_sentence[cut - 1]
        content = [w for w in words if w not in _CLOSER_STOPWORDS]
        if not content or len(words) > max_words:
            break
        own = {}
        for w in words:
            own[w] = own.get(w, 0) + 1
        # A word counts as an echo when it also appears in another sentence.
        # A fragment that opens on a confirmation word ("Exactly five.") is
        # a restatement whatever follows, which matters once the report-trim
        # has removed the later "Five." that the word would have echoed.
        confirms = content[0].startswith(_ECHO_CONFIRM_STEMS)
        if not confirms and not all(w.startswith(_CLOSER_STEMS + _ECHO_CONFIRM_STEMS)
                                    or totals[w] > own[w]
                                    for w in content):
            break
        if _is_closer_sentence(sentences[cut - 1], max_words):
            saw_closer = True
        cut -= 1

    if cut == 0 or not saw_closer or (len(spans) - cut < min_run and not saw_signoff):
        return text
    if _QUESTION_END_RE.search(sentences[cut - 1]):
        return text
    return text[:spans[cut - 1][1]].rstrip()


# ---------------------------------------------------------------------------
# Degeneracy: one detector, and where to cut.
#
# looks_degenerate is Agent._looks_degenerate, moved here body-and-all.
# agent_node still gates generation with it (think()'s early stop and
# decide()'s retry loop both ask it whether the model has collapsed), and
# now the final synthesis can ask the same question of the same text shape
# without a second copy of the rules -- a copy would be free to drift away
# from the one whose behaviour the run logs describe.
#
# degeneracy_cut answers the other half: not "is this collapsed" but "where
# did it collapse", so a caller holding the last text in the run can keep
# the part written before the wheels came off instead of taking or dropping
# the whole thing.

_DEGENERATE_NOISE_CHARS = "{}[]<>`"
# Whole-text check: brackets/backticks in the last 120 chars, budget 40.
_NOISE_TAIL_WINDOW = 120
_NOISE_TAIL_BUDGET = 40
# Per-sentence check: the same one-third ratio rather than a second
# invented threshold, plus a floor so a short sentence carrying one
# bracketed aside is not read as symbol-soup.
_NOISE_SENTENCE_RATIO = _NOISE_TAIL_BUDGET / _NOISE_TAIL_WINDOW
_NOISE_SENTENCE_FLOOR = 8

# A sentence long enough that one repeat is already a collapse, and the
# shortest sentence worth counting at all.
_REPEAT_LONG_SENTENCE_CHARS = 60
_REPEAT_MIN_SENTENCE_CHARS = 15


def _repeat_threshold(sentence):
    """How many occurrences of `sentence` mean the generation has collapsed.

    A flat threshold of 3 let a long block (e.g. a whole multi-sentence
    "Verified..." paragraph) repeat twice, burn roughly half of a 400-token
    budget on the duplicate, and trail off mid-sentence WITHOUT being
    flagged. A long sentence (>60 chars) repeating even once more is a much
    stronger signal than a short filler phrase repeating -- "Understood."
    three times is probably fine; a 20-word clause twice almost never is.
    """
    return 2 if len(sentence) > _REPEAT_LONG_SENTENCE_CHARS else 3


def looks_degenerate(text) -> bool:
    """Cheap heuristic check for a collapsed generation: a repeated
    sentence, a long tail of pure bracket/backtick noise, or closer-cycling.

    Closer-cycling is the shape neither of the other two sees -- every
    sentence is unique, so the repeat counter never climbs past 1, and it is
    plain prose, so the noise count stays at 0. A REPORT that trailed off
    into "Ready. Finalized. Deploying. Deployment. Done. Submitted."
    was therefore scored as a perfectly healthy generation.
    """
    if not text:
        return False
    tail = text[-_NOISE_TAIL_WINDOW:]
    noise_chars = sum(1 for c in tail if c in _DEGENERATE_NOISE_CHARS)
    if noise_chars > _NOISE_TAIL_BUDGET:
        return True

    if has_closer_run(text):
        return True

    sentences = [s.strip() for s in split_sentences(text)
                 if len(s.strip()) > _REPEAT_MIN_SENTENCE_CHARS]
    counts = {}
    for s in sentences:
        counts[s] = counts.get(s, 0) + 1
        if counts[s] >= _repeat_threshold(s):
            return True
    return False


# A prompt placeholder echoed back into prose: "<independent part A of YOUR
# task>". agent_node's SPAWN exemplars are all this shape by construction
# (deliberately domain-free placeholders, so that a copy is unmistakable).
# Matched on shape as well as on the exemplar strings themselves, since a
# placeholder the model half-rewrote ("<part B of the task>") is the same
# failure and matches no exemplar exactly.
#
# Words only, and at least two of them. "<[^<>\n]+>" -- anything between
# angle brackets -- reads ordinary prose as a placeholder and throws the
# answer away over it: "keep the tank between <5 and >10 degrees" and "send
# it to Smith <smith@example.com>" both matched it. A leading letter rules
# out the inequality, the restricted character class rules out the address,
# and requiring a space rules out "<br>".
_PLACEHOLDER_ECHO_RE = re.compile(
    r"<[A-Za-z][A-Za-z\-]{0,30}(?:[ \t]+[A-Za-z][A-Za-z\-]{0,30}){1,12}>"
)


# The ACTION:/PAYLOAD: labels as the harness itself writes them -- bare, or
# shouted with a word of padding. This is the ONLY scaffolding-label pattern
# degeneracy_cut consults; _SCAFFOLD_LABEL_PATTERN above is deliberately not,
# because it is IGNORECASE and a truncating caller cannot afford that (see
# the note there).
#
# Case-SENSITIVE and all-caps on purpose. "Action required: book the venue."
# and "Payload: 200 attendees" are ordinary English in a finished answer;
# "ACTION REQUESTED: RUN OR ABORT?" -- how one real run signed off its
# user-facing answer -- is the protocol talking. The optional [A-Z]+ group
# is what separates them, and it is also why the bare "ACTION: REPORT" is
# still caught: the padding word is optional, the capitals are not.
_PROTOCOL_SHOUT_RE = re.compile(
    r"^[ \t>*_#-]*(?:ACTION|PAYLOAD)(?:\s+[A-Z]+)?\s*:", re.MULTILINE
)


def _sentence_spans(text):
    """(start, end) offsets of each sentence (abbreviation-aware), blanks dropped.

    The same split as _sentence_list, keeping offsets: degeneracy_cut
    returns a SLICE of the original text rather than a rejoin of the
    sentences it kept, so a bulleted or multi-line answer keeps its line
    breaks instead of being flattened into one paragraph on the way out.
    """
    spans = []
    start = 0
    for boundary in re.finditer(r"(?<=[.!?])\s+", text):
        chunk = text[start:boundary.start()]
        if chunk.strip():
            if _abbreviation_joins(chunk, text[boundary.end():]):
                continue
            spans.append((start, boundary.start()))
        start = boundary.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def normalize_words(text):
    """Casefolded, punctuation-free, whitespace-collapsed view of a string --
    so "Pick a color palette for the newsletter." and "pick a colour  palette
    for the newsletter" compare as near-identical rather than as unrelated."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


_PHRASE_LOOP_COPIES = 3
_PHRASE_LOOP_MIN_WORDS = 3
_PHRASE_LOOP_MAX_WORDS = 12
_LOOP_WORD_RE = re.compile(r"[a-z0-9']+")


def _has_phrase_loop(sentence, copies=_PHRASE_LOOP_COPIES,
                     min_words=_PHRASE_LOOP_MIN_WORDS, max_words=_PHRASE_LOOP_MAX_WORDS):
    """True when one sentence holds `copies` back-to-back copies of the same
    run of min_words..max_words words: "Crews rotate hourly, crews rotate
    hourly, crews rotate hourly." The sentence-level repeat counter sees one
    sentence, so a loop that never reaches a full stop was promoted whole.
    Three copies of three or more words, so "very, very, very" and a list
    with a shared stem ("buy milk, buy eggs") are left alone."""
    words = _LOOP_WORD_RE.findall(sentence.lower())
    for size in range(min_words, max_words + 1):
        if copies * size > len(words):
            break
        for i in range(len(words) - copies * size + 1):
            block = words[i:i + size]
            if all(words[i + k * size:i + (k + 1) * size] == block for k in range(1, copies)):
                return True
    return False


def degeneracy_cut(text, exemplars=(), repeat_threshold=None):
    """
    `text` cut at the first point where the generation stopped answering,
    as (kept_text, reason). (text, None) when it never did.

    repeat_threshold overrides _repeat_threshold's per-sentence count when
    given. The default is tuned for text still being generated, where a
    short sentence recurring twice across several paragraphs can be
    legitimate. A result that has already been trimmed to a few sentences
    (scrub_result's input) has no room for that: one repeat there is the
    loop, so scrub_result passes 2.

    "The first sign of it" is the whole point: once a decode locks onto its
    own output, or starts reciting the harness's scaffolding back, the text
    AFTER that point is the failure, not content to be salvaged and stitched
    into something that reads finished. Deduping such a tail rather than
    cutting it produces exactly that -- a plausible-looking answer assembled
    out of the model's collapse.

    Five shapes, all of them "everything after this is noise":

      * a sentence repeated up to _repeat_threshold (the loop itself),
      * a phrase looped inside one sentence (_has_phrase_loop), the same
        loop before the model reached a full stop,
      * a sentence that is mostly bracket/backtick noise,
      * an ACTION:/PAYLOAD:-style scaffolding line echoed back -- one real
        run ended its user-facing answer on "ACTION REQUESTED: RUN OR
        ABORT?", which is the harness's protocol talking, not an answer,
      * a prompt exemplar or placeholder echoed back.

    WHERE it cuts is as load-bearing as whether it cuts. The scaffolding
    patterns are line-anchored, so the cut goes at the start of the
    offending LINE, not at the start of the sentence containing it: a final
    answer that is a bulleted plan carries no sentence terminator before its
    trailing "ACTION REQUESTED:" line, which makes the whole answer one
    "sentence" -- cutting at its start threw the entire answer away to
    remove one line of scaffolding, which is a worse failure than the one
    this guard exists to fix. The other four shapes have no sub-sentence
    position to speak of and cut at the sentence boundary.

    Closer-cycling is deliberately NOT cut here: it is a degeneracy signal
    (looks_degenerate reports it anywhere) but trim_closer_tail already
    handles it where cutting is safe, i.e. at the tail, because a closer run
    buried mid-text has real content after it that cutting would destroy.

    Cutting at offset 0 returns "" -- the caller decides what an
    entirely-degenerate text means, since blanking it silently would hide
    the failure rather than report it.
    """
    if not text:
        return text, None
    spans = _sentence_spans(text)
    if not spans:
        return text, None

    exemplar_norms = [n for n in (normalize_words(e) for e in exemplars or ()) if n]

    counts = {}
    for sentence_start, sentence_end in spans:
        sentence = text[sentence_start:sentence_end]
        stripped = sentence.strip()
        cut = None
        reason = None

        if len(stripped) > _REPEAT_MIN_SENTENCE_CHARS:
            counts[stripped] = counts.get(stripped, 0) + 1
            threshold = (repeat_threshold if repeat_threshold is not None
                         else _repeat_threshold(stripped))
            if counts[stripped] >= threshold:
                cut, reason = sentence_start, "a sentence repeated"

        if reason is None and _has_phrase_loop(stripped):
            cut, reason = sentence_start, "a phrase looped within a sentence"

        if reason is None:
            noise = sum(1 for c in stripped if c in _DEGENERATE_NOISE_CHARS)
            if (noise >= _NOISE_SENTENCE_FLOOR
                    and noise > len(stripped) * _NOISE_SENTENCE_RATIO):
                cut, reason = sentence_start, "bracket/backtick noise"

        if reason is None:
            # Check _SCAFFOLD_LINE_RE (phrases), not _SCAFFOLD_LABEL_RE (the
            # case-insensitive label regex would clip plans containing "Action:").
            echoed = (_SCAFFOLD_LINE_RE.search(sentence)
                      or _PROTOCOL_SHOUT_RE.search(sentence))
            if echoed is not None:
                cut = sentence_start + echoed.start()
                reason = "harness scaffolding echoed back"

        if reason is None and _PLACEHOLDER_ECHO_RE.search(sentence):
            cut, reason = sentence_start, "a prompt placeholder echoed back"

        if reason is None and exemplar_norms:
            normalized = normalize_words(stripped)
            if normalized and any(e in normalized for e in exemplar_norms):
                cut, reason = sentence_start, "a prompt exemplar echoed back"

        if reason is not None:
            return text[:cut].rstrip(), reason

    return text, None


# ---------------------------------------------------------------------------
# PATCH 14 -- scaffold echo, second form.
#
# Run 5's root REPORT (agent_6ab689f1) ended:
#
#   "...Ready to send to your parent. Your turn. Your role: executor Your
#    task: run member voting on book selections from a list of Available"
#
# That is the agent's own PROMPT HEADER read back out, not the worked-REPORT
# exemplar, so PATCH 11's is_exemplar_echo (which counts copies of the
# exemplar text) never looked at it and the counter read 0 while it happened.
# degeneracy_cut missed it too: its _SCAFFOLD_LINE_RE covers "Your next
# action:", "Available actions:" and "Your output must be", but not the
# "Your Role:" / "Your Task:" pair that opens every agent prompt -- and the
# generation budget cut this one mid-word ("...a list of Available"), so even
# the "Available actions:" it was walking into never completed.
#
# WHY THIS IS NOT JUST ADDED TO _SCAFFOLD_LINE_RE. That pattern is
# IGNORECASE and degeneracy_cut TRUNCATES on it. "Your task: pick three books
# by Friday." is an ordinary sentence in a finished plan, and a bare
# case-insensitive "Your task:" would throw away everything after it -- the
# exact failure the note on _SCAFFOLD_LABEL_PATTERN describes for
# "Action:"/"Payload:". So the header echo is its own check, and it demands
# corroboration before it fires:
#
#   * "Your Role:" whose VALUE is one of the colony's own role names
#     ("Your role: executor") -- the harness talking, unmistakably, since no
#     answer to a book-club question assigns somebody the role "executor"; or
#   * TWO OR MORE distinct headers in the text -- one header is a sentence,
#     a run of them is the prompt.
#
# ACTION:/PAYLOAD: stay case-SENSITIVE inside the pattern, for the reason
# _PROTOCOL_SHOUT_RE is: shouted is the protocol register, "Action: book the
# venue" is English.
_PROMPT_HEADER_RE = re.compile(
    r"(?i:Your\s+next\s+action\s*:)"
    r"|(?i:Available\s+actions\s*:)"
    r"|(?i:Your\s+role\s*:)"
    r"|(?i:Your\s+task\s*:)"
    r"|(?i:The\s+request\s*\(the\s+person'?s\s+own\s+words\)\s*:)"
    r"|(?:ACTION|PAYLOAD)\s*:"
)
# The colony's own role vocabulary as the value of an echoed "Your Role:".
_PROMPT_ROLE_HEADER_RE = re.compile(
    r"Your\s+role\s*:\s*(?:decomposer|executor|verifier|worker)\b",
    re.IGNORECASE,
)
# PATCH 29's request label. Like "Your role: executor" it is unmistakably the
# harness -- no answer writes "(the person's own words):" -- so it needs no
# second header to corroborate it.
_PROMPT_REQUEST_HEADER_RE = re.compile(
    r"The\s+request\s*\(the\s+person'?s\s+own\s+words\)\s*:", re.IGNORECASE)


def prompt_header_echo(text):
    """Where the prompt's structural headers start being read back, as
    (offset, header) -- or None when they are not.

    Fires on a "Your Role:" carrying a colony role name, or on two or more
    distinct headers anywhere in the text. See the note above for why one
    bare header is not enough.

    The offset is the FIRST header's, not the corroborating one's: in
    "...Your turn. Your role: executor Your task: run member voting", the
    answer stopped at "Your role:", and keeping that line because the proof
    arrived a clause later would leave the prompt header in the result.
    """
    if not text or not str(text).strip():
        return None
    text = str(text)
    matches = list(_PROMPT_HEADER_RE.finditer(text))
    if not matches:
        return None
    distinct = {re.sub(r"\s+", " ", m.group(0)).strip().casefold() for m in matches}
    if (len(distinct) < 2 and _PROMPT_ROLE_HEADER_RE.search(text) is None
            and _PROMPT_REQUEST_HEADER_RE.search(text) is None):
        return None
    return matches[0].start(), matches[0].group(0)


def cut_prompt_header_echo(text):
    """`text` cut where prompt_header_echo says the prompt starts, as
    (kept, reason). (text, None) when there is none.

    Cut, not rejected. In run 5 the echo was only ever in the tail the
    3-sentence report-trim was going to drop anyway -- so rejecting on it
    would have killed the root REPORT of the run's first honest success over
    text no consumer ever saw. Returns "" when the echo begins at offset 0,
    the degeneracy_cut contract: a REPORT that is nothing but prompt header
    is the caller's call, not this function's.
    """
    found = prompt_header_echo(text)
    if found is None:
        return text, None
    offset, header = found
    return str(text)[:offset].rstrip(), f"the prompt header echoed back ({header!r})"


# A REPORT that is one of the prompt's exemplars plus at most this many words
# of its own -- "Final answer:", the "end" of a "---END--" tail -- is the
# exemplar, not an answer.
EXEMPLAR_ONLY_MAX_EXTRA_WORDS = 3


def is_exemplar_echo(text, exemplars=()):
    """True when `text` is substantially one of `exemplars` and nothing else.

    Compared word-normalized, so punctuation, case and a trailing delimiter
    do not hide the copy. A text that quotes an exemplar ONCE and then goes
    on to its own answer is NOT an echo by this test -- degeneracy_cut
    removes the quoted sentence from that one and keeps the rest.

    PATCH 11. Two or more copies is an echo whatever trails it. The
    absolute residue cap alone could not catch the shape run 4 produced
    twice: the model looped the worked REPORT 11 times and the generation
    budget cut it mid-way through copy 12, so the leftover was a TRUNCATED
    COPY OF THE EXEMPLAR ITSELF -- 5 words for agent_e0300910, 10 for
    agent_e6ddc846, both over a cap of 3 that a partial exemplar can never
    fit under. Both reached the judge and cost a full respawn, while
    "REPORT was the prompt's worked example" read 0 in the ledger.

    Repetition is the evidence, not the padding: a domain-free illustration
    stated twice answers nothing no matter how much text follows it. The
    <=3 residue rule still governs the single-copy case, so the
    "quotes it, then answers" contract above is unchanged.
    """
    normalized = normalize_words(text)
    if not normalized:
        return False
    for exemplar in exemplars or ():
        target = normalize_words(exemplar)
        if not target:
            continue
        rest, hits = re.subn(rf"(?<!\S){re.escape(target)}(?!\S)", " ", normalized)
        if hits >= 2:
            return True
        if hits and len(rest.split()) <= EXEMPLAR_ONLY_MAX_EXTRA_WORDS:
            return True
    return False


# ---------------------------------------------------------------------------
# Status-report tails.
#
# Observed ending a synthesized FINAL ANSWER (twice), and single REPORTs
# (agent_83dcb89a, agent_d496677d):
#
#   "...Ready to deploy. Done. Go. Deployment timestamp: 2023-11-03T14:23:10Z.
#    Metrics report: accuracy=1.000000, consistency=1.000000... Final state:
#    COMPLETED... Report end."
#
# The answer is over and the model has switched register into a deploy log:
# a sign-off loop, a timestamp nobody gave it, metrics it made up, a status
# line and an end marker. No sentence repeats, "Go." breaks the closer run,
# and the log lines are too long to be closers, so every trimmer above let
# it through, and the synthesizer's global dedupe then collapsed a repeated
# "Ready to deploy. Done. Go." into a single copy that looked clean.
#
# Cut as a trailing run, like the closer and echo tails. The run is walked
# over SEGMENTS (sentences, and lines, since log lines often have no
# terminator). A segment belongs to it when it is:
#   * a closer, a sign-off or a go-word ("Go.", "Proceed."),
#   * an end marker ("Report end.", "End of report."),
#   * a status line: "<label with a log word>: <SHOUTED STATE>"
#     ("Final state: COMPLETED"),
#   * telemetry: "<label with a log word>: ..." carrying a clock timestamp or
#     key=number metrics, or a bare key=number list, whose figures the
#     grounding text does not contain.
# It is cut only when it holds an end marker, a status line or telemetry, or
# a go-word next to at least one other closer (the "ready/done/go" loop). A
# run of plain closers stays trim_closer_tail's call, with its own min_run.
# Never cut right after a question.
#
# Labels need a log word and states must be SHOUTED, so "Decision: APPROVED"
# and "Status: approved" stay: those are answers. Grounding keeps a
# timestamp or metric the problem or the results actually gave.
# ---------------------------------------------------------------------------

_SEGMENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\s*\n\s*")

# No "result", "outcome", "verdict" or "score" among the labels, and no PASS,
# APPROVED or VERIFIED among the states: a verifier's "Result: PASS." is its
# answer, not a log line.
_LOG_LABEL_WORDS = (
    r"state|status|build|deploy(?:ment|ed)?|run|job|pipeline|system|report|"
    r"exit|timestamp|time|generated|completed|finished|metrics?|log|checksum|"
    r"hash|version|uptime|latency"
)
_LOG_LABEL_RE = re.compile(
    r"^[-*•>\s]*(?P<label>[A-Za-z][A-Za-z _/-]{0,40}?)\s*:\s*(?P<value>.+)$"
)
_LOG_WORD_RE = re.compile(rf"\b(?:{_LOG_LABEL_WORDS})\b", re.IGNORECASE)
_SHOUTED_STATE_RE = re.compile(
    r"^(?:COMPLETED?|SUCCESS(?:FUL)?|SUCCEEDED|DONE|READY|OK|"
    r"FINISHED|FINALI[SZ]ED|DEPLOYED|CLOSED|TERMINATED|GO)"
    r"[\W_]*$"
)
_END_MARKER_RE = re.compile(
    r"^[-*•>\s]*(?:"
    r"(?:report|log|output|transmission|message|session|response)\s+"
    r"(?:end|ends|ended|complete|completed|closed)"
    r"|end\s+of\s+(?:report|log|output|transmission|message|session|response)"
    r"|eof|over\s+and\s+out"
    r")[\W_]*$",
    re.IGNORECASE,
)
# PATCH 32. Run 10's final answer ended "...Final check passed. Ready to
# submit. Submission ID: submission_8c4f7a2b. Output Format:
# <OUTPUT>...<OUTPUT> END OF OUTPUT." -- a made-up submission receipt and a
# format tag, neither of which any segment rule above could see: "Submission
# ID" has no log word, and "Output Format" carries a tag, not a SHOUTED
# state. Both are signals on their own.
_SUBMISSION_ID_RE = re.compile(
    r"^[-*•>\s]*(?:submission|confirmation|receipt|ticket)\s*"
    r"(?:id|no\.?|number|#)\s*[:#]",
    re.IGNORECASE,
)
_OUTPUT_TAG_RE = re.compile(r"</?\s*OUTPUT\s*>", re.IGNORECASE)
_GO_WORD_RE = re.compile(
    r"^[-*•>\s]*(?:go|go\s+go(?:\s+go)?|proceed|ready\s+to\s+go|good\s+to\s+go)[\W_]*$",
    re.IGNORECASE,
)
# A clock timestamp, date AND time: a bare date is usually content ("the
# first meeting is 2024-03-05"), a date with a time of day in a log line is
# a log stamp.
_CLOCK_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_METRIC_ASSIGN_RE = re.compile(r"\b[A-Za-z_][\w ]{0,30}?\s*=\s*(\d+(?:\.\d+)?%?)")
_BARE_METRIC_LIST_RE = re.compile(
    r"^[-*•>\s]*(?:[A-Za-z_][\w ]{0,30}?\s*=\s*\d+(?:\.\d+)?%?[,;\s]*)+[\W_]*$"
)
_TELEMETRY_KEY_RE = re.compile(
    r"\b(?:accuracy|precision|recall|f1|loss|latency|throughput|consistency|confidence|"
    r"score|uptime|errors?|warnings?|retries|status|exit_?code|progress|completion|"
    r"coverage|pass_?rate|fail_?rate|cpu|mem|memory|vram|tokens?)\b",
    re.IGNORECASE,
)
_END_OF_OUTPUT_RE = re.compile(
    r"\bEND[ \t]+OF[ \t]+(?:OUTPUT|TEXT|ANSWER|RESPONSE|PROMPT)\b", re.IGNORECASE
)


def _segment_spans(text):
    """(start, end) of each sentence (abbreviation-aware) OR line. _sentence_spans
    keeps a run of unterminated lines together, which is the shape of a log block."""
    spans = []
    start = 0
    for boundary in _SEGMENT_BOUNDARY_RE.finditer(text):
        chunk = text[start:boundary.start()]
        if chunk.strip():
            sep = boundary.group(0)
            if "\n" not in sep and _abbreviation_joins(chunk, text[boundary.end():]):
                continue
            spans.append((start, boundary.start()))
        start = boundary.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _figures(segment):
    """The timestamps and metric values a log segment asserts."""
    return (_CLOCK_TIMESTAMP_RE.findall(segment)
            + [m.group(1) for m in _METRIC_ASSIGN_RE.finditer(segment)])


def _ungrounded(figures, grounding):
    """True when any figure is absent from the grounding text, matched as a
    whole number ("1" is not grounded by a "10" somewhere in the results)."""
    if not figures:
        return False
    if grounding is None:
        return True
    return any(
        re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", grounding) is None
        for f in figures
    )


def is_telemetry_segment(segment, grounding=None):
    """A log line asserting a clock timestamp or key=number metrics that the
    grounding text does not contain."""
    segment = segment.strip()
    if _BARE_METRIC_LIST_RE.match(segment):
        if not _TELEMETRY_KEY_RE.search(segment):
            return False
        return _ungrounded(_figures(segment), grounding)
    match = _LOG_LABEL_RE.match(segment)
    if match is None or not _LOG_WORD_RE.search(match.group("label")):
        return False
    return _ungrounded(_figures(match.group("value")), grounding)


def ungrounded_telemetry(text, grounding=None):
    """Every log-line segment in `text` asserting a timestamp or metric the
    grounding does not contain. For reporting: a line mid-answer has real
    content after it, so it is flagged rather than cut."""
    if not text or not str(text).strip():
        return []
    text = str(text)
    return [text[s:e].strip() for s, e in _segment_spans(text)
            if is_telemetry_segment(text[s:e], grounding)]


def _status_segment_kind(segment, grounding):
    """"signal" for a segment that marks the log register on its own, "go"
    for a go-word, "closer" for a closer or sign-off, None otherwise."""
    segment = segment.strip()
    if _END_MARKER_RE.match(segment):
        return "signal"
    if (_SUBMISSION_ID_RE.match(segment) or _OUTPUT_TAG_RE.search(segment)
            or _END_OF_OUTPUT_RE.search(segment)):
        return "signal"
    match = _LOG_LABEL_RE.match(segment)
    if (match is not None and _LOG_WORD_RE.search(match.group("label"))
            and _SHOUTED_STATE_RE.match(match.group("value").strip())):
        return "signal"
    if is_telemetry_segment(segment, grounding):
        return "signal"
    if _GO_WORD_RE.match(segment):
        return "go"
    if _is_closer_sentence(segment) or _SIGNOFF_RE.match(segment):
        return "closer"
    return None


def trim_status_tail(text, grounding=None):
    """Cut a trailing status-report/deploy-log run, as (kept, reason).

    (text, None) when there is none. ("", reason) when the WHOLE text is one,
    the degeneracy_cut contract: what an all-log answer means is the
    caller's decision. `grounding` is the text the answer was allowed to
    draw on (the problem, the subtask results); None treats every timestamp
    or metric in a log line as made up.
    """
    if not text or not str(text).strip():
        return text, None
    text = str(text)
    spans = _segment_spans(text)
    if not spans:
        return text, None

    cut = len(spans)
    kinds = []
    while cut > 0:
        kind = _status_segment_kind(text[spans[cut - 1][0]:spans[cut - 1][1]], grounding)
        if kind is None:
            break
        kinds.append(kind)
        cut -= 1

    fires = "signal" in kinds or ("go" in kinds and len(kinds) >= 2)
    if not fires:
        return text, None
    if cut > 0 and _QUESTION_END_RE.search(text[spans[cut - 1][0]:spans[cut - 1][1]].strip()):
        return text, None
    return text[:spans[cut - 1][1]].rstrip() if cut > 0 else "", "status-report tail"


# PATCH 56. A sentence grading the answer instead of giving it.
_SELF_CHECK_RE = re.compile(
    r"\b(?:word count|checksum"
    r"|(?:includes|contains) all (?:\w+ )?required (?:results|components|parts|sections)"
    r"|all required (?:results|components|parts|sections) are present"
    r"|does not contain any additional|meets all (?:the )?requirements|ready to submit)",
    re.IGNORECASE)
# PATCH 56. Words of a submit/verify procedure, not of an answer.
_META_WORD_RE = re.compile(r"\b(?:submission|submit|verifier|verify|verified|revert)\b",
                           re.IGNORECASE)
# PATCH 56 (review). Meta segments the text after the first made-up status
# line must hold, beyond that line, before it is cut. Low overlap alone cut a
# real agenda written in its own words; run 19's tail holds a dozen.
META_TAIL_MIN_MARKERS = 2
# PATCH 56. Under this fraction of its content stems in the problem and the
# subtask results, the text after a made-up status line is not answer
# content. Run 19's tail ("Previous submission status: failed ... You must
# either VERIFY or REVERT") scored 0.06; a real sentence from the results 0.87.
META_TAIL_GROUNDED_MAX = 0.3


def cut_ungrounded_meta_tail(text, grounding):
    """PATCH 56. Cut at the first made-up status line (a "signal" segment:
    submission ID, ungrounded timestamp) when everything from there on is
    not drawn from `grounding` and holds at least META_TAIL_MIN_MARKERS more
    meta segments (status lines, self-checks, submit/verify wording), walking
    back over closers and self-checks
    ("Validated checksum passes.") just before it. (kept, reason), or
    (text, None). trim_status_tail only cuts a status run that reaches the
    END; run 19's ran on for ten more meta lines and shipped."""
    if not text or not grounding:
        return text, None
    text = str(text)
    spans = _segment_spans(text)
    seg = lambda i: text[spans[i][0]:spans[i][1]]
    first = next((i for i in range(len(spans))
                  if _status_segment_kind(seg(i), grounding) == "signal"), None)
    if not first:  # none, or the answer opens with one: not this cut's case
        return text, None
    rest = content_stems(text[spans[first][0]:])
    if rest and len(rest & content_stems(grounding)) / len(rest) >= META_TAIL_GROUNDED_MAX:
        return text, None
    # A strong marker is a self-check or a non-telemetry status line
    # (submission ID, end marker, output tag). Not a made-up timestamp: a
    # schedule of invented "Opening time: ..." lines is still content. Nor
    # submit/verify wording alone, which fits real instructions ("Submit
    # plot requests by March. Verify the fee with the treasurer.").
    cut = first
    while cut > 0 and (_status_segment_kind(seg(cut - 1), grounding) == "closer"
                       or _SELF_CHECK_RE.search(seg(cut - 1))):
        cut -= 1
    if cut == 0:
        return text, None
    # Self-checks in the walked-back run count as evidence too: run 19's
    # "word count ... checksum ... includes all four required components"
    # all sit just BEFORE its first made-up line.
    strong = [i for i in range(cut, len(spans)) if i != first
              and (_SELF_CHECK_RE.search(seg(i))
                   or (_status_segment_kind(seg(i), grounding) == "signal"
                       and not is_telemetry_segment(seg(i), grounding)))]
    weak = [i for i in range(first + 1, len(spans))
            if i not in strong and _META_WORD_RE.search(seg(i))]
    if not strong or len(strong) + len(weak) < META_TAIL_MIN_MARKERS:
        return text, None
    return text[:spans[cut - 1][1]].rstrip(), "ungrounded meta tail"


# PATCH 60. A repeat shorter than this many words is left to the exact
# dedupe: a list number ("1.") or "Yes." can recur legitimately.
NEAR_DUP_MIN_WORDS = 3
_LIST_NUMBER_END_RE = re.compile(r"(?:^|\n)[ \t]*(?:\d{1,3}|[A-Za-z])[.)]$")


def _loose_sentence_key(sentence):
    """PATCH 60. A sentence read past case, punctuation and a leading article."""
    # Edge punctuation only: "-5" vs "5" and "3.5" vs "3,5" stay different.
    words = [w for w in (t.strip("\"'.,;:!?()") for t in str(sentence).lower().split()) if w]
    if words and words[0] in ("the", "a", "an"):
        words = words[1:]
    return " ".join(words) if len(words) >= NEAR_DUP_MIN_WORDS else ""


def drop_repeated_sentences(text):
    """PATCH 60. Drop a sentence that repeats an earlier one once case,
    punctuation and a leading the/a/an are ignored, as (kept, dropped).
    The global dedupe runs last and matches exactly, so run 20's closing
    "The total cost coverage exactly meets ..." (sentence 5 again, plus a
    "The") shipped -- and sitting at the very end, it hid the self-praise
    run before it from every tail cut."""
    if not text:
        return text, 0
    seen, kept, dropped = set(), [], 0
    prev_sep, prev_sentence = "", ""
    for sentence, sep in _split_keeping_separators(str(text)):
        key = _loose_sentence_key(sentence)
        # Prose only: a sentence opening a line, or after a list number
        # ("1.", "Day 2:\n1."), is a list step or heading that may recur.
        inline = "\n" not in prev_sep and not _LIST_NUMBER_END_RE.search(prev_sentence)
        prev_sep, prev_sentence = sep, sentence
        if key and key in seen and inline:
            dropped += 1
            # A dropped sentence that ended a line takes the break back to
            # the sentence before it, or the next line joins this one.
            if kept and "\n" in sep:
                kept[-1] = (kept[-1][0], sep)
            continue
        if key:
            seen.add(key)
        kept.append((sentence, sep))
    if not dropped:
        return text, 0
    return "".join(s + sep for s, sep in kept).rstrip(), dropped


# PATCH 61. A sentence praising the answer instead of giving it: "All
# outcomes align well with the stated goals", "It fully satisfies all
# specified requirements", "All constraints met".
_SELF_PRAISE_RE = re.compile(
    # Run 21: any adverb, object a few words on ("aligns perfectly with the
    # stated budget cap and operational requirements").
    r"\b(?:align(?:s|ed)? (?:\w+ )?with (?:the |all |every )?"
    r"(?:stated|specified|project|overall|all|every)\b[^.!?]{0,30}?\b"
    r"(?:goals?|requirements|constraints|objectives)"
    r"|(?:satisf(?:y|ies|ied)|meets?|met|fulfil(?:l|ls|led)?|address(?:es|ed)?) "
    r"(?:all|every) (?:of )?(?:the )?(?:\w+ )?"
    r"(?:requirements?|constraints?|goals?|tasks?|objectives?)"
    r"|(?:all|every) (?:\w+ )?(?:constraints?|requirements?|tasks?|goals?|objectives?) "
    r"(?:(?:are|is|have been|has been|were|was) )?(?:\w+ )?(?:met|satisfied|fulfilled|addressed)"
    r"|successfully balances|ready for (?:final )?(?:submission|review))",
    re.IGNORECASE)
# PATCH 61. A rule for the reader ("Members must meet all safety
# requirements") is content, whatever its wording.
_DIRECTIVE_RE = re.compile(r"\b(?:must|should|shall|needs? to|ha(?:ve|s) to|required to)\b",
                           re.IGNORECASE)
SELF_PRAISE_MIN_RUN = 2
SELF_PRAISE_MAX_WORDS = 14
# Run 21. A checklist tick ("Safety protocols included.", "Travel cost
# justification complete."). Cut only in a trailing run that also holds a
# real praise sentence: "Museum entry included." alone is a fact.
# A full sentence ("Lunch is included.") is a fact, so no is/are/was/were.
_CHECK_TICK_RE = re.compile(
    r"^\W*(?:(?!(?:is|are|was|were)\b)\w+\s+){0,4}(?:complete|completed|included|specified|addressed|"
    r"covered|confirmed|satisfied|verified|justified)"
    r"(?:\s+(?:clearly|fully|successfully))?\W*$", re.IGNORECASE)


def _is_self_praise(segment):
    s = str(segment).strip()
    # PATCH 61 (review). A sentence with a figure ("Total spend of 85,000
    # meets every cost constraint") or a condition ("If a student falls
    # ill, ...") is content.
    return (len(s.split()) <= SELF_PRAISE_MAX_WORDS and not _DIRECTIVE_RE.search(s)
            and not re.search(r"\d", s) and not re.match(r"\W*if\b", s, re.IGNORECASE)
            and bool(_SELF_PRAISE_RE.search(s) or _SELF_CHECK_RE.search(s)
                     or _CHECK_TICK_RE.match(s)))


def cut_self_praise_tail(text):
    """PATCH 61. Cut a trailing run of SELF_PRAISE_MIN_RUN or more short
    sentences grading the answer, as (kept, reason) or (text, None). The
    closer cut only sees sentences of three words or fewer, and PATCH 56
    needs a made-up status line first; run 20 ended "The design
    successfully balances multiple competing constraints effectively. It
    fully satisfies all specified requirements." and shipped. Never cuts
    the whole answer."""
    if not text:
        return text, None
    text = str(text)
    spans = _segment_spans(text)
    cut = len(spans)
    while cut > 0 and _is_self_praise(text[spans[cut - 1][0]:spans[cut - 1][1]]):
        cut -= 1
    run = [text[a:b] for a, b in spans[cut:]]
    if len(run) < SELF_PRAISE_MIN_RUN or not any(
            _SELF_PRAISE_RE.search(s) or _SELF_CHECK_RE.search(s) for s in run):
        return text, None
    # A header left introducing the cut run ("Checklist:") goes with it.
    while cut > 0 and text[spans[cut - 1][0]:spans[cut - 1][1]].strip().endswith(":"):
        cut -= 1
    if cut == 0:
        return text, None
    return text[:spans[cut - 1][1]].rstrip(), "self-praise tail"


# PATCH 72. Share of an answer block's stems a grounding line must hold to
# lend it its part (run 23's "Illness protocol" restated 0.65 of the result).
# Known gap: a correct total computed only by the synthesizer is cut too.
UNANCHORED_SUPPORT_MIN = 0.5


def _line_spans(text):
    """(start, end) of each non-empty line, or of each sentence when the
    text is one line."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\n]*\S[^\n]*", text)]
    if len(spans) > 1:
        return spans
    # Sentences as split_sentences reads them: "Rs. 9,000" is not a break.
    out = []
    for start, end in _sentence_spans(text):
        if out and _abbreviation_joins(text[out[-1][0]:out[-1][1]], text[start:end]):
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def cut_unanchored_tail(answer, asks, grounding):
    """PATCH 72. Once every part of the request has been answered, cut from
    the first block (line, or one-line answer's sentence) that answers no
    part and is not in `grounding` (an unstated figure over 10, or under
    UNANCHORED_SUPPORT_MIN of its stems) through the end. (kept, reason) or
    (answer, None). No-op under two checkable asks, when some part is never
    covered, or when the answer has a ``` fence (a code example would be cut
    mid-block). Structural: run 23's per-pattern tail regexes missed an
    invented total plus a status box after four correct parts."""
    if not answer or not grounding:
        return answer, None
    text = str(answer)
    if "```" in text:
        return answer, None
    checkable = [a for a, _, _ in ask_coverage(asks, "")]
    if len(checkable) < 2:
        return answer, None
    have_stems = content_stems(grounding)
    have_values = set(figure_values(grounding))
    part_lines = []
    for line in str(grounding).splitlines():
        covered = [a for a, _, ok in ask_coverage(asks, line, distinctive=True) if ok]
        if len(covered) == 1:
            part_lines.append((content_stems(line), line))

    def covers(block):
        stems = content_stems(block)
        lent = [line for s, line in part_lines
                if stems and len(stems & s) >= UNANCHORED_SUPPORT_MIN * len(stems)]
        target = "\n".join([block] + lent)
        return {a for a, _, ok in ask_coverage(asks, target, distinctive=True) if ok}

    def supported(block):
        if any(v > 10 and v not in have_values for v in figure_values(block)):
            return False
        stems = content_stems(block)
        return not stems or len(stems & have_stems) >= UNANCHORED_SUPPORT_MIN * len(stems)

    spans = _line_spans(text)
    seen = set()
    for i, (start, end) in enumerate(spans):
        block = text[start:end]
        hit = covers(block)
        if len(seen) == len(checkable) and not hit and not supported(block):
            return text[:spans[i - 1][1]].rstrip(), "unanchored tail"
        seen |= hit
    return answer, None


def cut_adjacent_repeat(text, max_block=4, min_chars=_REPEAT_MIN_SENTENCE_CHARS):
    """Cut at the second copy of a block repeated back to back, as
    (kept, reason). (text, None) when there is none.

    A block of 1..max_block segments followed immediately by itself is the
    decode looping. degeneracy_cut counts a short sentence three times
    before calling it a loop, which is right across a long answer, but a
    back-to-back copy is the loop with nothing in between to excuse it. A
    global dedupe afterwards only collapses the copies, keeping one and
    everything after it, and what comes after a loop is more of the
    collapse ("...Done. Go. Done. Go. Deployment timestamp: ...").
    """
    if not text or not str(text).strip():
        return text, None
    text = str(text)
    spans = _segment_spans(text)
    norms = [re.sub(r"\s+", " ", text[s:e]).strip().rstrip(".!?… ").casefold()
             for s, e in spans]
    best = None
    for size in range(1, max_block + 1):
        for i in range(len(spans) - 2 * size + 1):
            block = norms[i:i + size]
            if block != norms[i + size:i + 2 * size]:
                continue
            if sum(len(n) for n in block) < min_chars:
                continue
            if best is None or i + size < best:
                best = i + size
            break
    if best is None:
        return text, None
    return text[:spans[best][0]].rstrip(), "a block repeated back to back"


def trim_degenerate_tails(text, grounding=None):
    """The three tail trimmers (status report, closer run, restating
    fragments), repeated until none applies, as (kept, reasons).

    Repeated because one can expose another: "A. Final state: COMPLETED.
    Exactly five. Done." loses its echo tail first, which leaves a status
    tail. Every step cuts a prefix, so the fixed point is what makes a
    second call a no-op. Returns "" only when the whole text is a status
    report (see trim_status_tail).
    """
    if not text or not str(text).strip():
        return text, []
    text = str(text)
    reasons = []
    while True:
        before = text
        kept, reason = trim_status_tail(text, grounding)
        if reason is not None:
            reasons.append(reason)
            text = kept
            if not text.strip():
                return "", reasons
        kept = trim_closer_tail(text)
        if kept != text:
            reasons.append("closer-cycling tail")
            text = kept
        kept = trim_echo_tail(text)
        if kept != text:
            reasons.append("restating tail")
            text = kept
        if text == before:
            return text, reasons


# ---------------------------------------------------------------------------
# Scaffold artifacts at the end of a final answer.
#
# Run 3 shipped "...conflict escalation framework. --- --- --- ----", then an
# unterminated ```json fence, then {"status": "complete", "output": "<the
# answer's own first sentence>". None of the passes above reads that as
# degenerate: they key on repetition, scaffold phrases and log tails, a fence
# plus a brace is 4 of degeneracy_cut's noise characters against a floor of
# 8, and dashes are not noise characters at all. The copied sentence got past
# the repeat counter too, because it shares one "sentence" span with the
# dash run and the fence in front of it.
#
# Cut from the first artifact to the end, like the other tail trimmers:
#   * a markdown code fence (``` or ~~~) and everything after it,
#   * a JSON object tail -- a {"key": opening at a line start or right after
#     a sentence end -- and everything after it,
#   * a trailing run of separator tokens: dashes, underscores, =, *, ~, #,
#     |, en/em dashes, optionally around END/EOF/STOP ("---END--"), also
#     when glued to a sentence end ("discussion.---END--").
# The fence and JSON cuts are the caller's to switch off (allow_code) for a
# request that asked for software, where a code block can be the answer.
# ---------------------------------------------------------------------------

_SEPARATOR_CHARS = "-_=*~#|–—"
_SEP = "[" + re.escape(_SEPARATOR_CHARS) + "]"
_SEPARATOR_TOKEN_RE = re.compile(rf"{_SEP}+(?:(?:END|EOF|STOP){_SEP}*)?")
_GLUED_SEPARATOR_RE = re.compile(
    rf"(?<=[.!?\"'\)\]]){_SEP}+(?:(?:END|EOF|STOP){_SEP}*)?$"
)
# Fewer separator characters than this is prose: a closing em dash, a lone
# table pipe, "--" standing in for a dash.
SEPARATOR_MIN_CHARS = 3
_JSON_OBJECT_TAIL_RE = re.compile(
    r'(?:^|(?<=[.!?:]))[ \t]*\{[ \t]*"[^"\n]{1,40}"[ \t]*:', re.MULTILINE
)


def _separator_tail_start(text):
    """Offset where a trailing run of separator tokens starts, or None."""
    pos = len(text.rstrip())
    start = None
    count = 0
    while pos > 0:
        tok_start = pos
        while tok_start > 0 and not text[tok_start - 1].isspace():
            tok_start -= 1
        token = text[tok_start:pos]
        if _SEPARATOR_TOKEN_RE.fullmatch(token):
            count += sum(1 for c in token if c in _SEPARATOR_CHARS)
            start = tok_start
            pos = tok_start
            while pos > 0 and text[pos - 1].isspace():
                pos -= 1
            continue
        glued = _GLUED_SEPARATOR_RE.search(token)
        if glued is not None:
            cand = glued.group(0)
            # Do not strip closing Markdown emphasis ("Choose ***Option B.***")
            if set(cand) == {"*"}:
                prefix = text[:tok_start + glued.start()].rsplit("\n", 1)[-1]
                if "*" in prefix:
                    break
            count += sum(1 for c in cand if c in _SEPARATOR_CHARS)
            start = tok_start + glued.start()
        break
    if start is None or count < SEPARATOR_MIN_CHARS:
        return None
    return start


def trim_artifact_tail(text, allow_code=False):
    """Cut scaffold artifacts off the end of `text`, as (kept, reasons).

    reasons names each kind cut, once: "code fence", "JSON tail",
    "separator run". Repeated until none applies, because one cut exposes
    the next (the fence goes, and the dash run in front of it is then the
    tail). Only ever cuts a prefix, so a second call is a no-op. Can return
    "" when the whole text is an artifact; what that means is the caller's
    decision, the degeneracy_cut contract.
    """
    if not text or not str(text).strip():
        return text, []
    text = str(text)
    reasons = []
    while True:
        before = text
        if not allow_code:
            fence = _ANY_FENCE_RE.search(text)
            if fence is not None:
                text = text[:fence.start()].rstrip()
                reasons.append("code fence")
            json_tail = _JSON_OBJECT_TAIL_RE.search(text)
            if json_tail is not None:
                text = text[:json_tail.start()].rstrip()
                reasons.append("JSON tail")
        separators = _separator_tail_start(text)
        if separators is not None:
            text = text[:separators].rstrip()
            reasons.append("separator run")
        if text == before or not text.strip():
            return text, list(dict.fromkeys(reasons))


def scrub_result(text, exemplars=(), grounding=None):
    """
    One subtask result with its degenerate parts removed, as
    (kept_text, reasons). reasons is empty when nothing was removed.

    A REPORT that passed the judge is stored, sent to its parent, cached,
    and handed to any sibling that depends on it. None of those consumers
    cleaned it, so a tail like "Exactly five. Done." or a sentence the
    model looped on travelled with it into other agents' prompts, where a
    small model tends to continue it. This is run once, where the result
    is stored, and again at the points it is injected into a prompt.

    Three steps, in order:
      0. cut_prompt_header_echo: the agent's own prompt header read back
         out ("Your role: executor Your task: ..."), which the report-trim
         cuts at the source but an abandoned task's salvaged partial never
         passes through.
      1. degeneracy_cut with repeat_threshold=2. The result has already been
         trimmed to about three sentences, so a sentence appearing twice is
         the loop starting. Everything from its second copy is cut.
      2. trim_degenerate_tails: a status-report/deploy-log tail ("Final
         state: COMPLETED. Report end.", checked against `grounding` for
         made-up timestamps and metrics), a closer run from REPORT paths
         that did not trim it at the source, and the restating fragments
         the closer trimmer does not catch.

    Every step cuts a prefix and never rewrites what it keeps, so the
    function is idempotent. That is what makes the second run at injection
    free on text that was already scrubbed.

    Can return "" when the text is degenerate from its first sentence (an
    echoed exemplar, say, or nothing but a status report). What an empty
    result means is the caller's decision, the same contract as
    degeneracy_cut.

    Prose only. Callers exempt source code, since sentence boundaries mean
    nothing there.
    """
    if not text or not str(text).strip():
        return text, []
    text = str(text)
    reasons = []

    # PATCH 14. The prompt header first: a salvaged partial from an abandoned
    # task never passed through the report-trim that cuts it at the source,
    # and this is the one place such a result is cleaned before it reaches a
    # parent prompt, a sibling or the cache.
    kept, reason = cut_prompt_header_echo(text)
    if reason is not None:
        reasons.append(reason)
        text = kept
        if not text.strip():
            return "", reasons

    kept, reason = degeneracy_cut(text, exemplars=exemplars, repeat_threshold=2)
    if reason is not None:
        reasons.append(reason)
        text = kept
        if not text.strip():
            return "", reasons

    kept, tail_reasons = trim_degenerate_tails(text, grounding)
    return kept, reasons + tail_reasons


# ---------------------------------------------------------------------------
# Same-line instruction/delimiter tails on a SHORT extracted string.
#
# trim_artifact_tail above handles the end of a long free-text answer and
# scans backwards from it, so it only ever removes a run that is already the
# LAST thing in the text. Run 6's goal was
#
#   "...disliked selections.---THESE THREE QUESTIONS NEED TO BE ANSWERED IN
#    ORDER--END OF OUTPUT-- -- -- -- ..."
#
# where the backwards scan stops at "OUTPUT--" and leaves 116 characters of
# scaffold glued to a 130-character goal. _sanitize_generation cannot help
# either: every one of its stop markers begins with a newline or is a
# conversational opener, and this arrives on the SAME LINE as the sentence.
# That string became goal_vector -- the reference the drift gate scores every
# subtask against -- so half the gate's reference direction was delimiter.
#
# This cuts FORWARDS from the first marker instead, and is meant for the
# short extracted strings (goal, context, a one-line constraint) rather than
# for answers.
#
#   * a run of 3+ ASCII hyphens, or 2+ en/em dashes. THREE, not two: this
#     codebase and the model both write "--" for an em dash mid-sentence,
#     and "-" is in every hyphenated phrase. A single "—" is prose.
#   * "END OF OUTPUT" and its siblings, anywhere on the line.
#   * an all-caps instruction block APPENDED AFTER A SENTENCE TERMINATOR:
#     three or more consecutive all-caps words, at least one of them 4+
#     characters, starting right after a '.', '!' or '?'. The terminator
#     requirement is what keeps a mid-sentence acronym run ("the NASA, ESA
#     and JAXA proposals") out of it, and the 4+ rule is a second guard on
#     an appended acronym list.
#
# NEVER RETURNS EMPTY. A marker at offset 0 means the extraction itself
# failed, not that the string is scaffold; the caller gets the original text
# back and an empty reason list, so a degenerate parse stays visible to the
# checks downstream instead of being silently blanked here.
# ---------------------------------------------------------------------------

_SAME_LINE_DASH_RUN_RE = re.compile(r"-{3,}|[–—]{2,}")
_CAPS_WORD = r"[A-Z][A-Z0-9'’]+"
_APPENDED_CAPS_BLOCK_RE = re.compile(
    rf"(?<=[.!?])[ \t]*(?P<block>{_CAPS_WORD}(?:[ \t]+{_CAPS_WORD}){{2,}})"
)
# One word in an appended caps run must be this long before the run counts as
# an instruction rather than an acronym list ("FBI CIA NSA" stays).
CAPS_BLOCK_MIN_LONG_WORD = 4


def _appended_caps_block_start(text):
    """Offset of an all-caps instruction block appended after a sentence
    terminator, or None."""
    for match in _APPENDED_CAPS_BLOCK_RE.finditer(text):
        words = match.group("block").split()
        if any(len(w) >= CAPS_BLOCK_MIN_LONG_WORD for w in words):
            return match.start("block")
    return None


def cut_instruction_tail(text):
    """`text` cut at the first same-line scaffold marker, as (kept, reasons).

    reasons names each marker that was the cut point, at most one per kind:
    "dash run", "end-of-output marker", "appended caps block". Returns the
    text unchanged with no reasons when nothing matches, and -- deliberately
    -- when the earliest marker sits at the start (see the note above).
    """
    if not text or not str(text).strip():
        return text, []
    text = str(text)

    # (offset, rank, reason). The rank only breaks ties between two markers
    # that start at the same offset -- "totals. END OF OUTPUT" is both an
    # end marker and an appended caps block -- so the reason the ledger
    # prints names the more specific finding rather than whichever string
    # sorts first.
    candidates = []
    end_marker = _END_OF_OUTPUT_RE.search(text)
    if end_marker is not None:
        candidates.append((end_marker.start(), 0, "end-of-output marker"))
    dash = _SAME_LINE_DASH_RUN_RE.search(text)
    if dash is not None:
        candidates.append((dash.start(), 1, "dash run"))
    caps = _appended_caps_block_start(text)
    if caps is not None:
        candidates.append((caps, 2, "appended caps block"))
    if not candidates:
        return text, []

    cut, _rank, reason = min(candidates)
    kept = text[:cut].rstrip()
    if not kept.strip():
        return text, []
    return kept, [reason]


# ---------------------------------------------------------------------------
# PATCH 17 -- the goal as its clauses.
#
# Runs 6 and 7 settled what the whole-goal cosine measures. The phaser's goal
# is a conjunction -- "Choose books using majority vote; assign tasks based on
# availability; replace disliked books with alternate options." -- and MiniLM
# puts a conjunction's embedding in the AVERAGE direction of its clauses. A
# subtask that serves exactly one clause is far from that average by
# construction, and the run's ceiling is set by whichever subtask happens to
# straddle two: run 6's 0.658 ("voting-based book selection ... tiebreakers")
# and run 7's 0.793 ("Assign preferred books to readers using a majority-vote
# tallying method"). Every single-clause child is then judged against a
# two-clause ceiling. Run 7 cleaned the goal string and the shape did not
# change: the gate would still have dropped task_33196afe (0.227), which was
# promoted, and the run's minimum, task_1bc0856d (0.175), was promoted too.
#
# So a subtask is scored against the clause it is closest to. The split is
# deliberately dumb -- ';' and sentence ends, nothing else. A comma or "and"
# split would cut "Choose books based on member votes and reading history"
# into a clause that is just "reading history", and a fragment that short
# scores high against almost anything.
# ---------------------------------------------------------------------------

# A fragment under this many words is not a clause the goal commits to
# ("etc.", "e.g." debris, a trailing "Done."), and would score high against
# anything that shares one word with it.
GOAL_CLAUSE_MIN_WORDS = 3


def goal_clauses(goal):
    """The goal's clauses, split at ';' and sentence ends, trailing
    punctuation stripped, in order.

    A goal with one clause comes back as a one-item list (the goal itself),
    so max-over-clauses degrades to the whole-goal cosine rather than to
    nothing. Fragments under GOAL_CLAUSE_MIN_WORDS words are dropped; if that
    drops everything, the stripped goal is returned whole.
    """
    if not goal or not str(goal).strip():
        return []
    whole = str(goal).strip().rstrip(".!?;: ").strip()
    clauses = []
    # PATCH 38: split sentences abbreviation-aware ("covering Rs. 9,000" is
    # one clause), then at ';'.
    parts = [p for sentence in split_sentences(goal) for p in sentence.split(";")]
    for part in parts:
        part = part.strip().rstrip(".!?;: ").strip()
        if len(part.split()) >= GOAL_CLAUSE_MIN_WORDS:
            clauses.append(part)
    return clauses or ([whole] if whole else [])

# ---------------------------------------------------------------------------
# Software framing on projects that are not about software.
#
# A 4B instruction-tuned model reads "implement", "logic", "algorithm" and
# "mechanism" as a request for code, and once one agent words a subtask that
# way every agent downstream inherits it through its task text and ghost
# context. Result: a question about how a group should settle disagreements
# comes back as "scheduler.py, scorer.py, resolver.py", a made-up checksum,
# and `def select_book(preferences):`. Swapping the SPAWN exemplars for
# domain-free placeholders did not change that, so the wording is handled
# here, in code, for any project whose own request never asked for software.

# Words in the USER'S request that mean software really is on the table.
# Errs toward matching: a false hit only switches the guard off for the run
# (the old behaviour), while a miss would reword a real coding task.
_NON_SOFTWARE_COMPOUNDS_RE = re.compile(
    r"\b(?:zip|area|dress|building|postal|morse|genetic|penal|tax|fire|safety|honor|bar|civil|criminal)\s+codes?\b"
    r"|\b(?:play|movie|film|stage|theatre|theater)\s+scripts?\b",
    re.IGNORECASE,
)
_SOFTWARE_REQUEST_RE = re.compile(
    # Lookarounds rather than \b, so "C++" (ends on a non-word char) matches.
    r"(?<!\w)(?:code|codes|coding|coder|codebase|script|scripts|scripting|"
    r"software|programming|programmer|computer program|algorithms?|"
    r"pseudo-?code|python|javascript|typescript|java|c\+\+|golang|sql|"
    r"api|apis|endpoint|database|backend|frontend|website|web ?app|app|apps|"
    r"regex|compiler?|debug|repo|repository|github|docker|kubernetes|json|"
    r"csv|dataframe|dataset|cli|html|css)(?!\w)",
    re.IGNORECASE,
)
# Everyday words that also have a software sense ("library", "package",
# "function", "program", "notebook", "source") are deliberately absent:
# "a book club that meets at the library" is not a software request.

# A file name with a source-code extension: "votetally.py", "resolver.ts".
_CODE_FILENAME_RE = re.compile(
    r"\b[\w\-]+\.(?:py|ipynb|js|jsx|ts|tsx|java|cpp|cc|hpp|rb|go|rs|sh|ps1|"
    r"sql|php|cs|kt|swift|scala|lua|pl)\b",
    re.IGNORECASE,
)
# snake_case identifier called like a function: "select_book(preferences)".
_SNAKE_CALL_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\s*\(")
# PATCH 10. Dotted call: "unicodedata.normalize(", "re.sub(", "title.lower()".
# _SNAKE_CALL_RE above requires an underscore in the identifier, so the entire
# stdlib-dotted form went undetected -- run 4 promoted two REPORTs on it
# (unicodedata.normalize('NFC', title.lower()) and re.sub(r'[^\w\s]', '',
# title.lower())) while rejecting normalize_title( for the one underscore.
#
# Three deliberate narrowings keep this off ordinary prose:
#   * case-SENSITIVE lowercase both sides, so "the U.S. (see above)" and
#     "Ms. Owens (chair)" cannot match;
#   * >=2 chars before the dot and >=3 after it, so "e.g.(", "ch.3(" and
#     "1.5(" cannot match;
#   * NO whitespace allowed before the paren, so "the club.org (site)" and
#     "resolved.Then (later)" cannot match. Real code never spaces a call.
_DOTTED_CALL_RE = re.compile(r"\b[a-z_][a-z0-9_]{1,}\.[a-z_][a-z0-9_]{2,}\(")
_SOFTWARE_ARTIFACT_WORD_RE = re.compile(
    r"\b(?:pseudo-?code|checksums?|source code|unit tests?|code snippet)\b",
    re.IGNORECASE,
)


def asks_for_software(text):
    """True when a user's request (or goal) itself asks for software. Empty
    text counts as True, so the guard below fails open."""
    if not text or not str(text).strip():
        return True
    text = str(text)
    masked = _NON_SOFTWARE_COMPOUNDS_RE.sub(" ", text)
    return bool(
        _SOFTWARE_REQUEST_RE.search(masked)
        or _CODE_FILENAME_RE.search(text)
        or "```" in text
        or looks_like_source_code(text)
    )


def software_request_words(text):
    """
    PATCH 10 (measure-only). The software-request vocabulary this text uses,
    deduplicated and lowercased, or [].

    _SOFTWARE_REQUEST_RE already knows that "database", "script", "sql",
    "dataset", "regex", "json" and "csv" mean software is on the table, but
    asks_for_software consults it on the USER'S request only, to decide
    whether the framing guard runs at all. Nothing ever asked the same
    question of a SUBTASK. Run 4 therefore spawned "Query the catalog
    database to extract records" and "Write a script that processes raw
    input rows" untouched -- software-shaped TASKS, not merely
    software-shaped wording, which is all plain_register looks at.

    Separate from software_artifact_reason: that one asks "is this text
    written as code", which is a syntax question. This asks "is this text
    asking for software", which is a substance question.
    """
    if not text:
        return []
    masked = _NON_SOFTWARE_COMPOUNDS_RE.sub(" ", str(text))
    found = [m.group(0).lower() for m in _SOFTWARE_REQUEST_RE.finditer(masked)]
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# PATCH 15 -- artifact manufacturing on projects that never asked for a
# document.
#
# Run 5's three lowest-drift subtasks were one SPAWN batch from one
# decomposer: "Generate a summary of all book selections and author credits"
# (goal 0.369), "Write a formatted letter proposing book selections to
# stakeholders" (0.452), "Design a presentation slide deck summarizing
# selected books" (0.341), joined later by "Compose a formal proposal letter
# outlining selected books and their authors" (0.365). The user asked for a
# book-club decision. Nobody asked for a deck, a letter or a proposal.
#
# This is run 4's ISBN drift in a different costume, and it is the SAME
# failure the software-framing guard already handles one family over: a 4B
# instruction-tuned model, handed an open-ended task, reaches for a
# deliverable to produce. "Write a script that processes raw input rows" and
# "Design a presentation slide deck" are the same reflex pointed at different
# vocabulary, which is why this is built on asks_for_software's architecture
# rather than beside it -- armed only when the USER'S OWN request names no
# artifact, read from raw_text and never from the phaser's goal, because the
# goal is model output and can itself be where "Prepare a summary deck..."
# came from.
#
# WHY THIS EXISTS ALONGSIDE PATCH 12's DRIFT GATE, rather than instead of it.
# The two signals are complementary, and run 5 shows exactly where each one
# is blind:
#
#     goal   drift gate   artifact   subtask
#     0.341  DROP         HIT        Design a presentation slide deck...
#     0.365  DROP         HIT        Compose a formal proposal letter...
#     0.369  DROP         --         Generate a summary of all book selections...
#     0.452  --           HIT        Write a formatted letter proposing...
#
# The 0.452 letter is the same failure as the 0.365 letter and sits above any
# drift threshold that spares task_91dcc48e at 0.448 -- they are 0.004 apart,
# and no cosine separates them. Conversely the bare "summary" at 0.369 names
# no artifact noun and only drift catches it. Neither covers the subtree
# alone; together they cover all four.
#
# WHAT IS DELIBERATELY NOT IN THE LIST. Every word here has to be a thing you
# PRODUCE, not a thing you write about:
#   * "summary", "report", "list", "plan", "notes", "questions", "prompts" --
#     ordinary words for ordinary work. "Write discussion prompts for the
#     skipped book chapters" IS the project. A bare "summary" would fire on
#     "a summary paragraph listing the reasons for rejection", which is an
#     answer, not a deliverable. "executive summary" is in, as the compound.
#   * "brief" -- an adjective and a verb long before it is a document.
#   * "deck" on its own -- a deck of cards, a deck of slides. Only "slide
#     deck" and the unambiguous "slides"/"slideshow" are listed; the run-5
#     case is caught on "presentation" regardless.
#   * "agenda", "minutes" -- both are ordinary meeting vocabulary for a book
#     club, which is precisely the domain this has to stay quiet in.
#   * "proposal"/"proposals" -- REMOVED after run 7 (PATCH 18). In a
#     selection project a proposal is a NOMINATED OPTION, not a document:
#     "List the number of votes cast for each book proposal", "Determine
#     which proposals meet or exceed the minimum passing threshold", "Count
#     votes per proposal". Run 5 was 3/3 true positives on it, run 7 3/3
#     false. It was never the word doing the work on run 5: "Compose a formal
#     proposal letter" is caught on "letter", and "Write a formatted letter
#     proposing ..." never matched "proposal" at all.
#     Exempting words that appear in the user's own request would NOT have
#     fixed run 7: the guard that runs this list is only armed when
#     asks_for_artifact(raw_text) is False, so on every run where it fired,
#     raw_text by construction contained no word from this list. The
#     vocabulary came from a decomposer, not from the user.
_ARTIFACT_REQUEST_RE = re.compile(
    r"(?<!\w)(?:"
    r"slide ?decks?|slide ?shows?|slides?|presentations?|"
    r"letters?|memos?|memorandums?|newsletters?|"
    r"brochures?|posters?|flyers?|leaflets?|pamphlets?|handouts?|"
    r"one[- ]pagers?|templates?|"
    r"press releases?|white ?papers?|infographics?|"
    r"e-?mails?|invoices?|certificates?|"
    r"executive summar(?:y|ies)|deliverables?"
    r")(?!\w)",
    re.IGNORECASE,
)


def asks_for_artifact(text):
    """True when a user's request itself names a document or deliverable to
    produce. Empty text counts as True, so the guard below fails open --
    exactly asks_for_software's contract, for exactly its reason: a guard
    that cannot see the request must not act on it."""
    if not text or not str(text).strip():
        return True
    return bool(_ARTIFACT_REQUEST_RE.search(str(text)))


def artifact_request_words(text):
    """PATCH 15 (measure-only). The document/deliverable vocabulary this text
    uses, deduplicated and lowercased, or [].

    The subtask-level question, the same way software_request_words is the
    subtask-level question asks_for_software asks of the user. Run 5's ledger
    read "subtasks that ASK for software : 0" while four subtasks in a row
    asked for a slide deck, a stakeholder letter and a formal proposal --
    a different family entirely, invisible to _SOFTWARE_REQUEST_RE.
    """
    if not text:
        return []
    found = [m.group(0).lower() for m in _ARTIFACT_REQUEST_RE.finditer(str(text))]
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# PATCH 16 -- figures that do not survive a retry.
#
# agent_ce16fd80 answered "Count current voting totals for each book
# candidate including unresolved votes" three times in run 5:
#
#     attempt 1   Book X 35, Book Y 47, Book Z 19, total 104, 2.9% undecided
#     attempt 2   37 resolved yes, 19 resolved no, 4 unresolved, ratio 1.95
#     attempt 3   book_a 9761, book_b 8847, book_c 6951, 226 unresolved
#
# Same task, same inputs, nothing new supplied between them, and the answers
# differ by two orders of magnitude. The third was promoted, carried into the
# root REPORT as "over 9K votes each" and reached the user as "Book A
# received the highest number of resolved votes (9,761)".
#
# This needs NO grounding corpus, which is the whole point of it. The
# numeral-grounding check the scan proposed needs to know what the user
# supplied; this only needs the previous attempt, which _kill_and_respawn and
# the warn cycle both already have in hand. On a run whose user request
# contains zero numerals -- run 5 -- a grounding check flags 18 of 30 REPORTs
# and cannot tell fabricated from derived. This one is silent on every
# first attempt and speaks only when an agent contradicts itself.
_FIGURE_RE = re.compile(
    r"(?<![\w.])(?:(?:(?<=^)|(?<=[\s(=,:$\[\"]))-)?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?!\.?\d)(?!,\d{3})(?!\w)"
)
# The trailing guard is (?!\.?\d)(?!\w), not (?![\w.]): a figure at the end
# of a sentence is followed by a full stop constantly, and excluding '.'
# outright made '19.0%.' backtrack to '19.0' and silently drop the percent
# sign, so '19.0' and '19.0%' stopped comparing equal. What actually needs
# ruling out is a further digit ('1.2.3', a version, not three figures).

# PATCH 30. A currency code glued onto a number. Run 10's constraint said
# "Rs9,067": the lookbehind above refused the "9" (it follows the "s"), the
# match restarted after the comma, and the figure was read as "067" -- 67.
# "Rs.9,000", the correct figure, read as "000", so a faithful constraint
# written that way would have been dropped as invented. The code is split
# off before any figure regex runs; a bare "$" or "₹" was never a word
# character and always worked.
_CURRENCY_GLUE_RE = re.compile(
    r"(?<![A-Za-z])(Rs\.?|INR|USD|EUR|GBP|US\$|Rp\.?)(?=\d)", re.IGNORECASE)


def unglue_currency(text):
    """`text` with a space between a currency code and the number glued to
    it: "Rs9,067" -> "Rs 9,067". Everything else untouched."""
    return _CURRENCY_GLUE_RE.sub(r"\1 ", str(text))

# Both attempts must assert at least this many figures before they are
# compared. One number moving is ordinary: an agent told it is drifting and
# asked to recount may legitimately revise a single count. A whole SET of
# figures regenerating is not a revision.
FIGURE_DIVERGENCE_MIN = 2

# Fire when fewer than this fraction of the two attempts' figures are shared
# (Jaccard over the canonical figure sets).
#
# WHY OVERLAP AND NOT MAGNITUDE. The obvious alternative -- "the largest
# figure moved by an order of magnitude" -- catches run 5's 37 -> 9761 (264x)
# and reads 104 -> 37 (2.8x) as an ordinary correction, which it is not: not
# one of that attempt's eleven figures survived except a coincidental 19.
# CARRY-OVER is the right question, because it is the thing a genuine
# revision does and a fresh fabrication cannot fake. Correct one of four
# numbers and overlap is 0.60; add two numbers of detail to three and it is
# 0.60; correct two of four and it is 0.33. Below a third means the attempt
# kept almost nothing, and run 5's five firing pairs all land at 0.09 or
# below -- an order of magnitude clear of the line, so the exact threshold is
# not doing delicate work. The magnitude ratio is logged next to it as a
# diagnostic (it separates "recounted" from "invented a new scale") but it is
# deliberately not the trigger.
FIGURE_DIVERGENCE_MAX_OVERLAP = 1.0 / 3.0


# An ENUMERATOR, not a quantity: a bare small integer that opens a list item.
#
# Run 6's largest "figure divergence" was task_6cc287e9 at 62.1x --
# ['181.7', '186.3'] against ['1', '2', '3'] -- where the second attempt was
# "three tiers of resolution logic: 1) tiebreaker score threshold ... 2)
# fallback consensus rule ... 3) conflict arbitration ...". Those are list
# markers. Comparing them against measured values is not a contradiction
# between two attempts, it is the detector reading prose structure as data,
# and it is the noisiest thing PATCH 16 does.
#
# Deliberately narrow, because the cost of over-excluding is a real
# fabricated quantity going unseen:
#   * 1..20 only. A list does not enumerate to 152, and "152" is the kind of
#     number this check exists to catch.
#   * integer only -- no decimal point, no thousands separator, no percent.
#   * immediately followed by ')' or '.', no space in between.
#   * at a CLAUSE START: string start, or after a newline, bullet, or one of
#     . ! ? : ; ) -- optionally with whitespace. "3." mid-sentence, as in
#     "raise it to 3.", is not at a clause start and is kept.
# "2)" in "(see 2)" is preceded by a space after "see", not by a clause
# terminator, so it survives -- accepted: the alternative is dropping real
# figures written in parentheses.
# Two forms, scoped differently, because they carry different risk.
#
# "N)" -- a digit followed by a close paren. Almost never a quantity: the
# only common way one appears in real prose is inside a parenthesis that
# opened earlier ("(see 2)"), so an unmatched "(" anywhere before it on the
# line is the guard, and position is otherwise free. It has to be free: run
# 6's actual text enumerated after a colon, after a comma, and after "and"
#   "...three tiers of resolution logic: 1) tiebreaker score threshold ...,
#    2) fallback consensus rule ..., and 3) conflict arbitration ..."
# and a clause-start rule tight enough to be safe for "N." would have caught
# only the first of the three.
#
# "N." -- a digit followed by a full stop. Genuinely ambiguous ("raise the
# quorum to 3." is a figure at the end of a sentence), so this form must sit
# at a LINE start, optionally behind a bullet character. Run 5's
# "Resolved vote counts: Book X - 35, Book Y - 47, Book Z - 19. Unresolved
# votes: ..." is why the bullet cannot be accepted mid-line: a dash used as
# a separator in prose is not a list marker, and "19" there is exactly the
# kind of figure this check exists to compare.
_ENUMERATOR_PAREN_RE = re.compile(
    r"(?P<n>\d{1,2})\)(?=[ \t]|$)", re.MULTILINE
)
_ENUMERATOR_DOT_RE = re.compile(
    r"(?:^|(?<=[\n\r]))[ \t]*(?:[-*\u2022][ \t]*)?(?P<n>\d{1,2})\.(?=[ \t])",
    re.MULTILINE,
)
ENUMERATOR_MAX = 20


def _enumerator_spans(text):
    """Character spans of list markers like "1)" or "3." -- the numerals
    figures() must not read as quantities."""
    spans = []
    for match in _ENUMERATOR_DOT_RE.finditer(text):
        if int(match.group("n")) <= ENUMERATOR_MAX:
            spans.append(match.span("n"))
    for match in _ENUMERATOR_PAREN_RE.finditer(text):
        if int(match.group("n")) > ENUMERATOR_MAX:
            continue
        # An unmatched "(" before it means this paren is closing something,
        # so the digit is content: "(see 2)", "(rule 3)".
        before = text[:match.start("n")]
        if before.count("(") > before.count(")"):
            continue
        spans.append(match.span("n"))
    return spans


def figures(text):
    """Every standalone numeral `text` asserts, canonicalised.

    Thousands separators are removed ("9,761" -> "9761") so the same quantity
    written two ways compares equal -- the run-5 chain wrote 9761 in a REPORT
    and 9,761 in the final answer. A trailing % is kept: 19 and 19.0% are
    different claims.

    Standalone only. "resolved1 + resolved2" is an identifier suffix, not a
    quantity, and the lookbehind rules it out along with version numbers and
    decimals already counted.

    List markers are not figures. A bare small integer opening a clause and
    followed by ')' or '.' is dropped -- see _ENUMERATOR_RE for why and for
    how narrowly that is scoped.
    """
    if not text:
        return []
    text = unglue_currency(text)
    skip = set(_enumerator_spans(text))
    out = []
    for match in _FIGURE_RE.finditer(text):
        if match.span() in skip:
            continue
        token = match.group(0).replace(",", "")
        out.append(token)
    return out


# ---------------------------------------------------------------------------
# PATCH 21 -- data-free problems.
#
# If the user's request states no figures and no identifiers, then a specific
# number or ID in a promoted answer came from somewhere other than the user.
# Run 7 shipped {1004879: ['R1', 'R2'], 9874021: ['R3'], 2483902: ['R4']} as
# its book assignment, on a problem that named no book and no reader. That is
# a fact about the input, not a threshold, which is why it can be counted
# without tuning anything.
#
# What it does NOT prove, and why the ledger lists each hit's figures rather
# than calling them fabricated: a figure can be DERIVED from words in the
# request. "More than half" becomes 50%, "each of the three clauses" becomes
# 3, "five members" becomes 5. The count is an upper bound on fabrication,
# and the per-REPORT figures are there so a reader can tell the two apart.
#
# Identifiers are codes that MIX letters and digits ("R1", "B12", "ISBN978").
# Bare numbers are figures() already -- list markers excluded, per PATCH 16 --
# and snake_case words are left out: in prose they are variable names, which
# is the software-framing problem, not this one.
# ---------------------------------------------------------------------------

_IDENTIFIER_RE = re.compile(r"(?<![\w.])(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{2,}(?![\w])(?!\.\d)")
_COMMON_UNIT_SUFFIXES = (
    r"km|kg|mg|ug|mb|gb|tb|kb|hr|hrs|min|mins|ms|us|ns|am|pm|"
    r"cm|mm|um|nm|mA|uA|kA|mV|kV|mW|kW|MW|Hz|kHz|MHz|GHz|Pa|kPa|MPa|GPa|"
    r"kJ|MJ|mJ|kN|mL|mol|ohm|rad|deg|rpm|k|m|s|x|h|g|V|W|A|K|C|F|H|J|N|L"
)
_SCI_NOTATION_RE = re.compile(r"(?<!\w)\d+(?:\.\d+)?[eE][+-]\d+(?!\w)")
_NOT_IDENTIFIER_RE = re.compile(
    rf"^\d+(?:\.\d+)?(?:e[-+]?\d+|st|nd|rd|th|bps|kbps|Mbps|d|{_COMMON_UNIT_SUFFIXES})$",
    re.IGNORECASE,
)


def asserted_identifiers(text):
    """Letter-and-digit codes `text` asserts, deduplicated, in order."""
    if not text:
        return []
    cleaned = _SCI_NOTATION_RE.sub(" ", str(text))
    found = [m.group(0) for m in _IDENTIFIER_RE.finditer(cleaned)
             if not _NOT_IDENTIFIER_RE.match(m.group(0))]
    return list(dict.fromkeys(found))


_UNIT_FIGURE_RE = re.compile(
    rf"(?<![\w.])(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?"
    rf"(?:bn|{_COMMON_UNIT_SUFFIXES})(?!\w)",
    re.IGNORECASE,
)


def asserted_figures(text):
    """Every specific number `text` states, for PATCH 21: figures() plus
    unit- and magnitude-suffixed numbers. Deduplicated, in order."""
    if not text:
        return []
    found = figures(text) + [m.group(0) for m in _UNIT_FIGURE_RE.finditer(unglue_currency(text))]
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# PATCH 24 -- what the synthesizer's model is no longer asked to write.
#
# Run 8's final answer ended "NOT COMPLETED: Plot assignment constraints, ...
# Nothing else. Leave this part out if nothing is missing." -- PATCH 19's own
# instruction, echoed to the user -- and opened "[task_e03ea144] 200
# rupees/m^3; [task_e0e43944] 47 m3/yr", the results block's labels copied
# straight through. The not-completed sentence is now built here, from the
# abandoned list, and the model writes only the answer.
# ---------------------------------------------------------------------------

_TASK_ID_RE = re.compile(r"\[\s*(?:root_)?task_[0-9a-zA-Z]+\s*\]:?\s*|\b(?:root_task_\d+|task_[0-9a-f]{6,})\b:?\s*")
# A model-written not-completed section: a line or sentence that OPENS with
# the phrase, and everything after it. Only at a line or sentence start, so
# "the fee was not completed in time" mid-sentence is left alone.
_MODEL_NOT_COMPLETED_RE = re.compile(
    r"(?:^|(?<=[.!?])\s+|\n)\s*[*_#\-\s]*not\s+completed\s*[:\-]", re.IGNORECASE)


def strip_task_ids(text):
    """`text` without internal task identifiers ("[task_e03ea144] ",
    "root_task_0"), as (text, how many were removed)."""
    if not text:
        return text, 0
    count = len(_TASK_ID_RE.findall(str(text)))
    if not count:
        return text, 0
    cleaned = _TASK_ID_RE.sub("", str(text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([;,.])", r"\1", cleaned)
    return cleaned.strip(), count


def cut_model_not_completed(text):
    """`text` cut where the model started its own not-completed section,
    as (text, cut?). The authoritative sentence is appended by code."""
    if not text:
        return text, False
    m = _MODEL_NOT_COMPLETED_RE.search(str(text))
    if not m:
        return text, False
    return str(text)[:m.start()].rstrip(), True


def not_completed_sentence(items):
    """The sentence naming what was not completed, built from the abandoned
    subtask descriptions, or "" when nothing was."""
    parts = []
    for item in items or ():
        item = " ".join(str(item).split()).rstrip(" .;")
        if item:
            parts.append(item[:1].lower() + item[1:])
    return f"Not completed: {'; '.join(parts)}." if parts else ""


def supplied_data(text):
    """The figures and identifiers the user's own request states, as
    (figures, identifiers). Both empty means a data-free problem."""
    return asserted_figures(text), asserted_identifiers(text)


# ---------------------------------------------------------------------------
# PATCH 22 -- phaser data fidelity.
#
# Run 8's request said Rs. 9,000, 12 plots, 20 applicants, summer months, and
# asked four things. The phaser's goal said 9,567, dropped the 12 and the
# fourth ask, and turned "summer months" into "six months"; its constraint
# list said "Yearly fees must cover Rs. 9,600 total expenses". Every agent
# inherits those strings as the project and as its constraints, and nothing
# downstream can recover the user's number from them -- the root decomposer
# spawned "Allocate Rs. 9,600 total annual fees" on its first move. A
# problem that SUPPLIES data exposes this; runs 1-7 were data-free and never
# could.
#
# Figures are compared by VALUE: "9,000", "9000", "Rs. 9000" and "9K" are one
# figure, and number words count ("six months" asserts 6, "two guests" is 2
# -- the requirement prompt's own example turns "two guests" into "2
# guests"). "one" is deliberately not a number word here: "one sentence",
# "each one", "one of the plots" are almost never a quantity.
# ---------------------------------------------------------------------------

_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "dozen": 12,
}
_TENS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
_UNITS_1_9 = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9}
_NUMBER_WORD_RE = re.compile(
    r"\b(?:(" + "|".join(sorted(_TENS)) + r")-(" + "|".join(_UNITS_1_9) + r")"
    r"|(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r"))\b",
    re.IGNORECASE,
)
# Magnitude suffixes that scale the value. Everything else a number can carry
# ("km", "pm", "x", "hrs") is a unit and leaves the value alone. "m" is a unit
# here, not "million": metres and minutes are far commoner in these prompts.
_MAGNITUDE = {"k": 1e3, "bn": 1e9, "b": 1e9}


def _figure_value(token):
    """The numeric value of one asserted_figures() token, or None."""
    m = re.match(r"^(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(%|[a-zA-Z]+)?$", token)
    if not m:
        return None
    try:
        value = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    suffix = (m.group(2) or "").lower()
    return value * _MAGNITUDE.get(suffix, 1.0)


def _iter_figure_values(text):
    """Yield (float_value, as_written) for every digit figure, unit figure, and number word."""
    if not text:
        return
    unglued = unglue_currency(str(text))
    skip_spans = set(_enumerator_spans(unglued))
    for rx, use_skip in ((_FIGURE_RE, True), (_UNIT_FIGURE_RE, False)):
        for m in rx.finditer(unglued):
            if use_skip and m.span() in skip_spans:
                continue
            written = m.group(0).replace(",", "") if use_skip else m.group(0)
            val = _figure_value(written)
            if val is not None:
                yield val, written
    for m in _NUMBER_WORD_RE.finditer(str(text)):
        if m.group(1):
            val = float(_NUMBER_WORDS[m.group(1).lower()] + _UNITS_1_9[m.group(2).lower()])
        else:
            val = float(_NUMBER_WORDS[m.group(3).lower()])
        yield val, m.group(0)


def figure_values(text):
    """{value: how it was written} for every figure `text` states, digits
    and number words both. Values are floats so "9,000" and "9000" meet."""
    out = {}
    for val, written in _iter_figure_values(text):
        out.setdefault(val, written)
    return out


def figure_fidelity(source, derived, require_all=True):
    """How `derived` (model output) disagrees with `source` (the user's own
    text) on figures, as (extra, missing) lists of the figures as written.

    extra   -- stated in `derived`, absent from `source`: invented or altered.
    missing -- stated in `source`, absent from `derived`. Only computed when
               require_all: a goal must carry every figure the user gave, a
               single constraint obviously need not.
    """
    have, said = figure_values(source), figure_values(derived)
    extra = [said[v] for v in said if v not in have]
    missing = [have[v] for v in have if v not in said] if require_all else []
    return extra, missing


# PATCH 30 -- repair, don't drop.
#
# A constraint's figure the request does not state is replaced by the
# request's figure when exactly one request figure is a plausible source for
# it: both at least REPAIR_MIN_VALUE, and within REPAIR_MAX_GAP of each other
# (relative to the request's figure). Run 10's "Rs9,067" sits 0.7% from the
# request's 9,000 and nowhere near 12 or 20, so it becomes "Rs 9,000".
#
# The floor is what keeps this to digit-level mangling. Under it a figure
# is a count, and a count one away from a request count is usually a
# different quantity -- "11 members" on a request with 12 plots and 20
# members is not a mis-copied 12. Two request figures inside the gap is
# ambiguous and drops, and so does a figure written in words.
REPAIR_MAX_GAP = 0.10
REPAIR_MIN_VALUE = 100


# ---------------------------------------------------------------------------
# PATCH 23 (measure-only) -- where a figure came from.
#
# Run 11 is the first run where every agent sees the request verbatim
# (PATCH 29), so it is the first where a figure the user gave can be told
# apart from one the colony made up. Runs 8, 9 and 10 wrote 9,567, 9,600 and
# 9,067 for a request that said 9,000: all within 7%. Each distinct value is
# GROUNDED (the request states it), DERIVABLE (one + - x / of two distinct
# request values), or NEITHER -- with NEAR-MISS as NEITHER's sub-label for a
# value within REPAIR_MAX_GAP of a request value of at least
# REPAIR_MIN_VALUE. No chaining and no constants (12 months, 52 weeks, 100%):
# "62.5" on {12, 20, 9000} is two steps and stays NEITHER. Nothing here
# rejects or flags anything; the ledger counts it.
# ---------------------------------------------------------------------------

FIGURE_GROUNDED = "grounded"
FIGURE_DERIVABLE = "derivable"
FIGURE_NEAR_MISS = "near-miss"
FIGURE_NEITHER = "neither"
_FIGURE_OPS = (
    ("+", lambda a, b: a + b),
    ("-", lambda a, b: a - b),
    ("x", lambda a, b: a * b),
    ("/", lambda a, b: a / b if b else None),
)


def compact_figure(value):
    """`value` as a short plain number: "9000", "0.6", "0.00133"."""
    value = float(value)
    if value.is_integer():
        return str(int(value))
    text = f"{value:.6g}"
    if "e" in text:
        text = f"{value:.8f}".rstrip("0").rstrip(".")
    return text


def _figure_matches(value, result):
    """PATCH 23's tolerance: half a unit from 10 up, 1% below it."""
    if abs(result) >= 10:
        return abs(value - result) <= 0.5
    return abs(value - result) <= 0.01 * abs(result)


def _one_op_match(value, pairs):
    """The first (a, op, b) over `pairs` x (+ - x /) with op(a, b) matching
    `value`, or None. Negative results and division by zero are skipped."""
    for a, b in pairs:
        for symbol, op in _FIGURE_OPS:
            result = op(a, b)
            if result is None or result < 0:
                continue
            if _figure_matches(value, result):
                return a, symbol, b
    return None


def classify_figures(request_text, text, near_misses=None):
    """PATCH 23. One entry per DISTINCT value `text` states, in order, as
    {"value", "written", "class", "detail"}.

    Values come from figure_values() on both sides, so "9,000", "Rs9,000"
    and "9k" are one figure. First match wins: grounded, derivable,
    near-miss, neither. `near_misses` (values found elsewhere in the run)
    only annotate a plain NEITHER value that is op(near_miss, request value):
    "traces to 9567 / 20". The class stays NEITHER.
    """
    request = list(figure_values(request_text))
    raw_counts = {}
    for v, _ in _iter_figure_values(request_text):
        raw_counts[v] = raw_counts.get(v, 0) + 1
    pairs = (
        [(a, b) for a in request for b in request if a != b]
        + [(a, a) for a in request if raw_counts.get(a, 0) >= 2]
    )
    near = list(dict.fromkeys(float(n) for n in (near_misses or ())))
    out = []
    for value, written in figure_values(text).items():
        entry = {"value": value, "written": written,
                 "class": FIGURE_NEITHER, "detail": ""}
        hit = None if value in request else _one_op_match(value, pairs)
        if value in request:
            entry["class"] = FIGURE_GROUNDED
        elif hit is not None:
            a, symbol, b = hit
            entry["class"] = FIGURE_DERIVABLE
            entry["detail"] = (f"{compact_figure(value)} = "
                               f"{compact_figure(a)} {symbol} {compact_figure(b)}")
        else:
            close = [r for r in request
                     if r >= REPAIR_MIN_VALUE and abs(value - r) / r <= REPAIR_MAX_GAP]
            if close:
                r = min(close, key=lambda c: abs(value - c) / c)
                entry["class"] = FIGURE_NEAR_MISS
                entry["detail"] = (f"near-miss of {compact_figure(r)} "
                                   f"({(value - r) / r * 100:+.1f}%)")
            else:
                trace = _one_op_match(
                    value, [(n, r) for n in near for r in request if n != r])
                if trace is not None:
                    a, symbol, b = trace
                    entry["detail"] = (f"traces to {compact_figure(a)} "
                                       f"{symbol} {compact_figure(b)}")
        out.append(entry)
    return out


# PATCH 77. A hedge word marks a figure as the writer's own estimate -- but
# only right before it (or a trailing "(estimated)"), so one "about" cannot
# cover the next figure or the REPORT. "say" only as "say Rs 700" / "say 700".
_HEDGE_RE = re.compile(r"~|\b(?:about|around|approx(?:imately)?|roughly|estimat\w*|"
                       r"assum\w*|typical(?:ly)?)\b|\bsay\s+(?:(?:Rs\.?|INR|₹)\s*)?$",
                       re.IGNORECASE)
_HEDGE_TRAIL_RE = re.compile(r"^%?(?:\s+[A-Za-z]+){0,3}\s*\((?:estimated|est\.?|approx\.?|"
                             r"approximately)\)", re.IGNORECASE)
_HEDGE_WINDOW = 4  # tokens before the figure


def hedged_figure_values(text):
    """PATCH 77. Values of the digit figures `text` writes with a hedge word
    in the _HEDGE_WINDOW tokens before them (not reaching past an earlier
    figure), or followed by "(estimated)": "costing about Rs. 700" -> {700}."""
    text = unglue_currency(text or "")
    out = set()
    for m in _FIGURE_RE.finditer(text):
        before = text[max(0, m.start() - 80):m.start()].split()
        digits = [i for i, tok in enumerate(before)
                  if any(c.isdigit() for c in tok) or ")" in tok]
        before = before[digits[-1] + 1:] if digits else before
        window = " ".join(before[-_HEDGE_WINDOW:]) + " "
        if _HEDGE_RE.search(window) or _HEDGE_TRAIL_RE.match(text[m.end():]):
            out.update(figure_values(m.group(0).rstrip(",")))
    return out


# PATCH 71. Words that end a figure's label: "45 students and 5 teachers".
_LABEL_STOP_WORDS = frozenset(
    "and or but who which that to with on for at so if while a an the".split())


def request_all_figure_labels(request_text):
    """{value: [label, ...]} for every digit figure the request states,
    preserving all distinct meanings of a repeated number (e.g. '4 villages'
    and '4 doctors', '5-day mobile vaccination camp' and '5 residents per
    hour'). Each label is the figure plus up to three following words."""
    text = unglue_currency(request_text or "")
    out = {}
    seen = {}
    for m in _FIGURE_RE.finditer(text):
        value = _figure_value(m.group(0))
        if value is None:
            continue
        # "2,000," -- the regex keeps a trailing comma; it ends the label.
        rest = ("," if m.group(0).endswith(",") else "") + text[m.end():]
        head = re.match(r"-[A-Za-z]+", rest)  # "3-day trip"
        label = (_format_figure(value) + ("%" if m.group(0).endswith("%") else "")
                 + (head.group(0) if head else ""))
        rest = re.split(r"[.,;:!?()\n]", rest[head.end() if head else 0:], maxsplit=1)[0]
        words = []
        for word in rest.split():
            if word.lower() in _LABEL_STOP_WORDS or any(c.isdigit() for c in word):
                break
            words.append(word)
            if len(words) == 3:
                break
        full = " ".join([label] + words)
        norm = full.lower()
        bucket = out.setdefault(value, [])
        seen_set = seen.setdefault(value, set())
        if norm in seen_set:
            continue
        # Don't add a bare number ("4") if we already have a descriptive mention ("4 villages").
        if not words and not head and any(" " in x or "-" in x for x in bucket):
            continue
        # Replace a bare number placeholder if a descriptive mention arrives later.
        if (words or head) and len(bucket) == 1 and " " not in bucket[0] and "-" not in bucket[0]:
            seen_set.discard(bucket[0].lower())
            bucket[0] = full
            seen_set.add(norm)
            continue
        # Skip redundant re-mentions starting with the same unit/head word
        # ("4 villages have" after "4 villages", "10 nurses need" after "10 nurses").
        first_unit = (head.group(0).lstrip("-") if head else (words[0] if words else "")).lower()
        if first_unit and any(
            (x.split(" ", 1)[1].split()[0].lower() if " " in x else (x.split("-", 1)[1].lower() if "-" in x else "")) == first_unit
            for x in bucket
        ):
            continue
        bucket.append(full)
        seen_set.add(norm)
    return out


def request_figure_labels(request_text):
    """PATCH 71. {value: label} for every digit figure the request states,
    the label being the figure plus up to three following words, stopping
    at punctuation, another figure or a joining word: 900 -> "900 rupees
    per person", 45 -> "45 students". The first mention of a value wins."""
    return {v: labels[0] for v, labels in request_all_figure_labels(request_text).items()}


def _format_figure(value):
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,}"


def repair_figures(source, derived, max_gap=REPAIR_MAX_GAP,
                   min_value=REPAIR_MIN_VALUE):
    """`derived` with each figure `source` does not state replaced by the
    one `source` figure it unambiguously stands for, as
    (repaired, repairs, unrepaired).

    repairs    -- [(as written, replacement)] for every figure replaced.
    unrepaired -- the figures with no unambiguous source figure.
    repaired   -- the new text, or None when anything is unrepaired: a
                  half-repaired constraint still states an invented figure.
    """
    text = unglue_currency(derived or "")
    have = figure_values(source)
    targets, unrepaired = {}, []
    for value, written in figure_values(text).items():
        if value in have:
            continue
        candidates = [h for h in have
                      if value >= min_value and h >= min_value
                      and abs(value - h) / h <= max_gap]
        if len(candidates) == 1:
            targets[value] = candidates[0]
        else:
            unrepaired.append(written)
    if unrepaired:
        return None, [], unrepaired
    if not targets:
        return text, [], []

    spans = [m.span() for m in _FIGURE_RE.finditer(text)]
    spans += [m.span() for m in _UNIT_FIGURE_RE.finditer(text)]
    repairs = []
    for start, end in sorted(spans, reverse=True):
        written = text[start:end]
        value = _figure_value(written.replace(",", ""))
        if value not in targets:
            continue
        m_num = re.match(r"^(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(.*)$", written)
        suffix_part = m_num.group(2) if m_num else ""
        scale = _MAGNITUDE.get(suffix_part.lower(), 1.0)
        replacement = _format_figure(targets[value] / scale) + suffix_part
        text = text[:start] + replacement + text[end:]
        repairs.append((written, replacement))
    # A figure only a number word states has no span to replace.
    if figure_fidelity(source, text, require_all=False)[0]:
        return None, [], [w for w, _ in repairs] or list(targets)
    return text, list(reversed(repairs)), []


# --- part coverage -----------------------------------------------------------
#
# An ASK is one thing the user wants answered: a sentence ending in "?", a
# list item ("1)", "2.", "a)", "-", "*"), or a sentence opening with a
# request verb. Declarative context ("The garden has 12 plots.") is not an
# ask. When the request contains no recognisable ask at all, there is nothing
# to check and the check passes.
#
# COVERED means: at least ASK_COVERAGE_MIN of the ask's content stems appear
# in the goal. Lexical rather than embedding cosine, on purpose:
#   * run 8's goal was ONE clause, so PATCH 17's max-over-clauses equals the
#     whole-goal cosine -- the measurement runs 6 and 7 showed scores a
#     single-part match low against a multi-part sentence by construction;
#   * a cosine floor would be one more MiniLM threshold, and runs 5-7 showed
#     those floors move from corpus to corpus;
#   * a dropped part is dropped WORDS: "members who stop tending" had no
#     stem in the goal but "plot". A fraction, not "any shared stem",
#     because the domain noun ("plots") is in every ask and in the goal.
# Asks with fewer than ASK_MIN_STEMS content stems are skipped: "How should
# we do this?" names nothing a goal could be checked for.

_ASK_VERBS = (
    "decide", "determine", "propose", "suggest", "explain", "design", "plan",
    "recommend", "calculate", "compute", "work out", "figure out", "find",
    "allocate", "assign", "set", "choose", "pick", "create", "describe",
    "list", "outline", "estimate", "draft", "write", "give", "tell",
    "provide", "identify", "handle", "split", "divide", "schedule",
)
_ASK_OPENER_RE = re.compile(
    r"^(?:please\s+)?(?:" + "|".join(v.replace(" ", r"\s+") for v in _ASK_VERBS) + r")\b",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|\(?[a-hA-H][.)]|[-*\u2022])\s+")
_ASK_STOPWORDS = frozenset(
    "a an the and or but of to for in on at by with from into over under as "
    "is are was were be been being it its this that these those there their "
    "they them we our us you your i me my he she his her who whom which what "
    "when where why how should would could can will shall may might must do "
    "does did done have has had not no so if then than also each every all "
    "any some such very just only more most other per about up out get make "
    "want need needs like well way ways".split()
)
_STEM_SUFFIXES_P22 = ("ations", "ation", "ments", "ment", "ings", "ing",
                      "ers", "ies", "ied", "ed", "er", "es", "ly", "s")
ASK_COVERAGE_MIN = 1.0 / 3.0
ASK_MIN_STEMS = 2


def _stem5(word):
    for suffix in _STEM_SUFFIXES_P22:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:5]


def content_stems(text):
    """Stems of the content words in `text` (letters only, 3+ chars, no
    stopwords), as a set."""
    words = re.findall(r"[a-zA-Z]{3,}", str(text or "").lower())
    return {_stem5(w) for w in words if w not in _ASK_STOPWORDS}


def request_asks(text):
    """The asks in a user request, in order. See the note above. Each is cut
    to the clause that names it, which is what the stem and cosine matching
    needs; a subtask made from one uses its full words (request_ask_groups)."""
    return list(dict.fromkeys(ask for group in request_ask_groups(text) for ask, _ in group))


def request_ask_groups(text):
    """The asks of a request, one list per sentence that has any, each ask as
    (ask, full): the clause request_asks gives, and everything the user said
    for it. "calculate the total cost of the van, all doses at 180 each, and
    staff pay" is matched on its first clause, but handing that clause out as
    the task lost the doses and the pay."""
    groups = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        is_item = bool(_LIST_ITEM_RE.match(line))
        body = _LIST_ITEM_RE.sub("", line) if is_item else line
        # PATCH 44: abbreviation-aware ("Rs. 9,000", "e.g."), so a clause is
        # never cut into "Set a yearly fee so that the Rs."
        for sentence in split_sentences(body):
            sentence = sentence.strip()
            if not sentence:
                continue
            if is_item:
                groups.append([(sentence, sentence)])
                continue
            clauses = _ask_clauses(sentence)
            whole_is_ask = bool(sentence.endswith("?")
                                or _ASK_OPENER_RE.match(_strip_lead_in(sentence)))
            if len(clauses) >= 2 or (clauses and (not whole_is_ask
                                                   or _is_meta_ask(sentence))):
                groups.append(clauses)
            elif whole_is_ask and not _is_meta_ask(sentence):
                groups.append([(sentence, sentence)])
    return groups


def asked_text(text):
    """Only what a task asks for, without the background it quotes. Falls back
    to the whole text when nothing in it reads as an ask."""
    groups = request_ask_groups(text)
    return " ".join(full for group in groups for _, full in group) or str(text or "")


_SCOPED_OPTION_RE = re.compile(
    r"\b(?:option|plan|case|scenario|route|tier|phase|model|group|team|day|part|version|alternative|variant|method)\s+[A-Za-z0-9]\b",
    re.IGNORECASE,
)


def same_question(new, done, background=None, allow_background=True):
    """Whether `new` asks exactly what `done` asks, once shared background is
    set aside, without silently merging distinct scoped variants (e.g. 'Option A
    has 5 vans. Find total cost.' vs 'Find total cost.')."""
    a, b = asked_text(new), asked_text(done)
    if len(content_stems(a)) < 4 or redo_key(a) != redo_key(b):
        return False
    if not allow_background:
        return asks_differ(new, done, strict=True) is None
    if asks_differ(new, done, strict=False) is not None:
        return False
    # Extra names/identifiers or option/case labels present only in `done`
    # narrow `done` to a specific variant rather than shared problem background.
    low_new = str(new or "").lower()
    names_new = _names_in(str(new or ""))
    extra_names = {
        n for n in _names_in(str(done or ""))
        if n not in names_new and (len(n) < 3 or n.lower() not in low_new)
    }
    if extra_names:
        return False
    done_scopes = {m.group(0).lower() for m in _SCOPED_OPTION_RE.finditer(str(done or ""))}
    new_scopes = {m.group(0).lower() for m in _SCOPED_OPTION_RE.finditer(str(new or ""))}
    if done_scopes - new_scopes:
        return False
    if background and len(str(background).strip()) > 20:
        extra_figs = set(figure_values(done)) - set(figure_values(new))
        if extra_figs and not extra_figs <= set(figure_values(background)):
            return False
    return True


def _strip_condition_lead(text):
    """Drop a leading condition clause ("Using the resident count, find ...")
    so an unanswered task written without that preamble still matches."""
    s = str(text or "").strip()
    if _ASK_CONDITION_RE.match(s) and ", " in s:
        tail = s.split(", ", 1)[1].strip()
        if _ASK_OPENER_RE.match(_strip_lead_in(tail)):
            return tail
    return s


def without_asks(request, unanswered, must_ask=True):
    """`request` without the questions in `unanswered` (task texts). A sentence
    that asks two things loses only the unanswered one: "find the doses, and
    choose the transport" with the transport given up still put the transport to
    the final writer. Unchanged when that would leave nothing to answer
    (must_ask=False: when it would leave nothing at all)."""
    gone = set()
    for u in map(str, unanswered or ()):
        for group in request_ask_groups(u) or [[(u, u)]]:
            for _, full in group:
                k = redo_key(full)
                if k:
                    gone.add(k)

    def _is_gone(full):
        k = redo_key(full)
        if k in gone:
            return True
        stripped = _strip_condition_lead(full)
        return stripped != full and redo_key(stripped) in gone

    def rest(sentence):
        fulls = [full for group in request_ask_groups(sentence) for _, full in group]
        if not fulls:
            return sentence
        cut = [_is_gone(full) for full in fulls]
        if not any(cut):
            return sentence
        if all(cut):
            return ""
        out = sentence
        for n, full in enumerate(fulls):
            if not cut[n]:
                continue
            at = out.find(full)
            if at < 0:                       # not found word for word: leave the sentence whole
                return sentence
            before, after = out[:at], out[at + len(full):]
            joined = _ASK_JOINT_RE.match(after).group()
            if all(cut[:n]):                 # nothing kept before it: keep the lead-in
                out = before + after[len(joined):]
            elif all(cut[n + 1:]):           # nothing kept after it: keep the full stop
                out = _ASK_JOINT_BEFORE_RE.sub("", before) + after[len(joined):]
            else:
                out = (_ASK_JOINT_BEFORE_RE.sub("", before)
                       + (", and " if "and" in joined.lower() else ", ") + after[len(joined):])
        return out

    lines = []
    for line in str(request or "").splitlines():
        m_list = _LIST_ITEM_RE.match(line)
        if m_list:
            prefix, body = m_list.group(), line[m_list.end():]
            if _is_gone(body.strip()):
                continue
            sentences = split_sentences(body)
            kept = [rest(s) for s in sentences]
            if kept == sentences:
                lines.append(line)
            elif any(kept):
                lines.append(prefix + " ".join(s.strip() for s in kept if s))
            continue
        sentences = split_sentences(line)
        kept = [rest(s) for s in sentences]
        if kept == sentences:
            lines.append(line)
        elif any(kept):
            lines.append(" ".join(s.strip() for s in kept if s))
    out = "\n".join(lines)
    enough = request_ask_groups(out) if must_ask else out.strip()
    return out if enough else str(request or "")


# What joins two asks of one sentence: ", and ", "; ", " and then ".
_ASK_JOINT_RE = re.compile(r"[\s,;]*(?:(?:and|then)\b[\s,;]*)*", re.IGNORECASE)
_ASK_JOINT_BEFORE_RE = re.compile(r"[\s,;]*(?:\b(?:and|then)[\s,;]*)*$", re.IGNORECASE)


# PATCH 44. A one-sentence request lists its asks as clauses: "A community
# garden has 12 plots and 20 members who want one, decide how to allocate
# plots fairly, set a yearly fee ..., split watering duty ..., and decide
# what to do with members who stop tending their plot." opens with context,
# so the sentence rule found NO ask in it and every "parts not covered: []"
# in runs 10-18 was empty by construction. Split at ", " / ", and " / "; "
# / " and <ask verb>"; keep the clauses that open with an ask verb. A comma
# needs whitespace after it, so "9,000" is never cut.
_ASK_CLAUSE_SPLIT_RE = re.compile(
    r",\s+(?:and\s+)?|;\s+|\s+and\s+(?=(?:"
    + "|".join(v.replace(" ", r"\s+") for v in _ASK_VERBS + ("show", "justify"))
    + r")\b)",
    re.IGNORECASE,
)


# A lead-in before the ask verb: "Help me decide ...", "I want to plan ...".
_ASK_LEAD_IN_RE = re.compile(
    r"^(?:(?:please|then)\s+|(?:can|could|would)\s+you\s+|help\s+(?:me|us)\s+(?:to\s+)?"
    r"|(?:i|we)\s+(?:want|need|would\s+like|'d\s+like)\s+(?:you\s+)?to\s+)+",
    re.IGNORECASE,
)
# An ask verb used as a noun: "plan is to rotate hosts", "list of 12
# families", "set aside 9,000".
_ASK_VERB_AS_NOUN_RE = re.compile(r"^\w+(?:\s+\w+)?\s+(?:is|are|was|were|of|aside)\b",
                                  re.IGNORECASE)
# A follow-on question clause: "..., and what food should we bring?"
_WH_CLAUSE_RE = re.compile(
    r"^(?:how|what|who|whom|which|when|where|why|whether|should|can|could|"
    r"would|is|are|do|does)\b", re.IGNORECASE)
# An instruction about the ANSWER rather than a part of the problem:
# "explain your reasoning", "list your assumptions", "give a reason".
_META_ASK_RE = re.compile(
    r"\byour\s+(?:reasoning|reasons?|answer|answers|assumptions?|working|"
    r"steps|sources|thinking|thought\s+process|logic|calculations?)\b"
    r"|^(?:please\s+)?(?:explain|justify|show)\s+(?:why|how\s+you|yourself)\b"
    r"|^(?:please\s+)?(?:give|list|state|show|explain|provide)\s+(?:a\s+|the\s+|any\s+)?"
    r"(?:reasons?|reasoning|rationale|assumptions?|working|steps|sources|justification)\b",
    re.IGNORECASE,
)


def _strip_lead_in(clause):
    return _ASK_LEAD_IN_RE.sub("", clause.strip(), count=1)


def _is_meta_ask(clause):
    return bool(_META_ASK_RE.search(_strip_lead_in(clause)))


# A lead that belongs to the ask after it ("Using the resident count, find
# ..."), unlike background ("A garden has 12 plots, decide ...").
_ORDINAL_LEAD_RE = re.compile(
    r"^(?:first|second|third|fourth|fifth|sixth|next|then|also|finally|lastly)(?:ly)?\b[,:]?\s+",
    re.IGNORECASE)
_ASK_CONDITION_RE = re.compile(
    r"^(?:using|given|with|without|based\s+on|assuming|if|for|from|after|before|considering|"
    r"taking|excluding|including|ignoring)\b", re.IGNORECASE)


def _ask_clauses(sentence):
    """PATCH 44. The asks among one sentence's clauses, in order, each as
    (clause, full).

    A clause opening with an ask verb (after a lead-in such as "Help me"
    or "then") is an ask. A question clause ("what food should we bring?")
    after the first ask is an ask of its own. Any other clause is context
    or a modifier ("taking into account seniority, need, ...") and is left
    out of `clause`: folded into its ask it made the ask so long that a
    faithful goal covered under a third of its stems. `full` keeps it: it runs
    to where the next ask starts. An instruction about the answer ("explain
    your reasoning") is not a part of the problem and is dropped."""
    spans, start = [], 0
    for m in _ASK_CLAUSE_SPLIT_RE.finditer(sentence):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(sentence)))
    found, started = [], False       # (clause, where it starts, is a meta ask)
    for a, b in spans:
        clause = sentence[a:b].strip().rstrip(".!;:,").strip()
        if not clause:
            continue
        body = _strip_lead_in(clause)
        if _ASK_OPENER_RE.match(body) and not _ASK_VERB_AS_NOUN_RE.match(body):
            started = True
            found.append((body, sentence.index(body, a), _is_meta_ask(body)))
        elif started and (clause.endswith("?") or _WH_CLAUSE_RE.match(clause)):
            found.append((clause, sentence.index(clause, a), False))
    out = []
    for i, (clause, at, meta) in enumerate(found):
        if meta:
            continue
        end = found[i + 1][1] if i + 1 < len(found) else len(sentence)
        full = re.sub(r"(?:[\s,;:.!]|(?:\b(?:and|then|please)\b))+$", "", sentence[at:end], flags=re.IGNORECASE)
        if i == 0:
            lead = _ORDINAL_LEAD_RE.sub("", sentence[:at].strip())
            if _ASK_CONDITION_RE.match(lead):
                full = f"{lead} {full}"
        out.append((clause, full if len(full) >= len(clause) else clause))
    return out


_ASK_WH_LEAD_RE = re.compile(r"^(?:how\s+(?:many|much)|what|which)\s+", re.IGNORECASE)
_ASK_CHOICE_OPEN_RE = re.compile(
    r"^(?:choose|pick|select|decide)\s+(?:between|among)\b", re.IGNORECASE)
_CHOICE_BACKREF_RE = re.compile(
    r"\b(?:the|that|this)\s+(?:cheaper|cheapest|better|best|chosen|selected|picked|"
    r"winning|preferred|lower-cost|lower-priced)\s+(?:option|choice|one|[a-zA-Z]{3,})\b",
    re.IGNORECASE,
)
_ASK_OBJECT_END_RE = re.compile(
    r"[,;:.?!(]|\b(?:per|if|between|among|for|from|of|in|on|at|by|with|using|when|given|to|that|which|"
    r"and|or|so|than|over|during|across|after|before|under|within|based|is|are|be|should|must|can|"
    r"will|would|needed|required|combining|including|excluding|assuming|considering|the)\b", re.IGNORECASE)
_ASK_QUANTITY_RE = re.compile(r"^(?:(?:the|a|an|total)\s+)*(?:number|amount|value|total)\s+of\s+", re.IGNORECASE)
_ASK_VAGUE_NOUNS = frozenset({"total", "amount", "number", "value", "result", "answer", "best"})


def _noun_key(word):
    """Lowercase singular-ish noun stem without 5-char truncation, so
    'transport' and 'transfer' never collide while 'doses'/'dose',
    'vans'/'van', 'boxes'/'box', 'copies'/'copy' still match."""
    w = str(word or "").lower()
    if len(w) < 3 or w in _ASK_STOPWORDS:
        return None
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def _noun_keys(text):
    words = re.findall(r"[a-zA-Z]{3,}", str(text or "").lower())
    return {k for w in words for k in (_noun_key(w),) if k}


def _noun_phrases(text):
    """Adjacent (modifier, head) noun-key pairs in `text`."""
    words = re.findall(r"[a-zA-Z]{3,}", str(text or "").lower())
    out = set()
    for a, b in zip(words, words[1:]):
        if a in _ASK_STOPWORDS or a in _ASK_VAGUE_NOUNS:
            continue
        kb = _noun_key(b)
        if kb and kb not in _ASK_VAGUE_NOUNS:
            out.add(f"{a} {kb}")
    return out


def _ask_result_terms(ask):
    """(head_noun, modified_phrase_or_None) worked out by `ask`."""
    body = _strip_lead_in(str(ask or ""))
    verb = _ASK_OPENER_RE.match(body)
    body = body[verb.end():].strip() if verb else body
    wh = _ASK_WH_LEAD_RE.match(body)
    if not verb and not wh:
        return None, None
    body = body[wh.end():] if wh else body
    body = re.sub(r"^(?:the|a|an|all)\s+", "", _ASK_QUANTITY_RE.sub("", body), flags=re.IGNORECASE)
    end = _ASK_OBJECT_END_RE.search(body)
    words = re.findall(r"[a-zA-Z]{3,}", body[:end.start()] if end else body)
    if not words or words[0].lower() in ("how", "whether", "why", "where", "who"):
        return None, None
    head = _noun_key(words[-1])
    if not head or head in _ASK_VAGUE_NOUNS:
        return None, None
    phrase = None
    if len(words) >= 2:
        mod = words[-2].lower()
        if mod not in _ASK_STOPWORDS and mod not in _ASK_VAGUE_NOUNS:
            phrase = f"{mod} {head}"
    return head, phrase


def _ask_result_name(ask):
    """The noun an ask works out: "transport" for "choose the cheaper transport
    between ...". None when it names none ("decide how to share the plots")."""
    return _ask_result_terms(ask)[0]


def _find_ask_in_request(request, ask):
    at = request.find(ask)
    if at >= 0 or not ask:
        return at
    parts = ask.split()
    if not parts:
        return -1
    m = re.search(r"\s+".join(re.escape(w) for w in parts), request)
    return m.start() if m else -1


def asks_built_on(text, earlier_asks, request):
    """Indexes of the `earlier_asks` whose result `text` points back to: "the
    cheaper transport" or "all doses" after an ask that works the transport or
    the doses out. A thing the request had already named before that ask is
    given, not worked out (unless the ask qualified it with a new modifier,
    such as "remaining budget" after "a budget of 90,000"), and a text that
    asks for the same thing itself does not need the earlier one."""
    text, request = str(text or ""), str(request or "")
    here_asks = request_asks(text)
    here_terms = [_ask_result_terms(ask) for ask in here_asks]
    asked_here = {h for h, _ in here_terms if h}
    asked_phrases = {p for _, p in here_terms if p}
    here_is_choice = any(_ASK_CHOICE_OPEN_RE.match(_strip_lead_in(a)) for a in here_asks)
    has_choice_ref = (not here_is_choice) and bool(_CHOICE_BACKREF_RE.search(text))
    named, named_phrases = set(), set()
    for m in re.finditer(r"\b(?:the|those|these|that|this|all|both)\s+(?=((?:[a-zA-Z-]+\s+){0,2}[a-zA-Z-]+))", text, re.IGNORECASE):
        span = _ASK_OBJECT_END_RE.split(m.group(1), maxsplit=1)[0]
        named |= _noun_keys(span)
        named_phrases |= _noun_phrases(span)
    out = []
    for i, ask in enumerate(earlier_asks):
        name, phrase = _ask_result_terms(ask)
        at = _find_ask_in_request(request, ask)
        if at < 0:
            continue
        if not name:
            if has_choice_ref and _ASK_CHOICE_OPEN_RE.match(_strip_lead_in(ask)):
                out.append(i)
            continue
        before = request[:at]
        if (name in named and name not in asked_here
                and name not in _noun_keys(before)):
            out.append(i)
        elif (phrase and phrase in named_phrases and phrase not in asked_phrases
                and phrase not in _noun_phrases(before)):
            out.append(i)
    return out


def ask_coverage(asks, target, distinctive=False):
    """[(ask, fraction covered, covered)] for each checkable ask against
    `target`. Asks under ASK_MIN_STEMS content stems are left out.

    PATCH 44 (pre-flight): distinctive=True scores each ask on the stems no
    OTHER ask in `asks` shares (falling back to all its stems when fewer
    than ASK_MIN_STEMS are left). In the garden request "decide" and "plot"
    open two parts, so "Decide what happens to members who stop tending
    their plot" read as covering "decide how to allocate plots fairly"
    (2 of 4 stems) and a plan with no allocation item passed the root
    coverage check. Its distinctive stems are "alloc" and "fair"."""
    have = content_stems(target)
    all_stems = [content_stems(ask) for ask in asks]
    out = []
    for i, ask in enumerate(asks):
        stems = all_stems[i]
        if len(stems) < ASK_MIN_STEMS:
            continue
        if distinctive:
            shared = set().union(*(s for j, s in enumerate(all_stems) if j != i))
            own = stems - shared
            if len(own) >= ASK_MIN_STEMS:
                stems = own
        fraction = len(stems & have) / len(stems)
        out.append((ask, fraction, fraction >= ASK_COVERAGE_MIN))
    return out


# PATCH 40. A goal clause sharing less than this fraction of its content
# stems with the request is a part the user never asked for. Run 17's three
# invented clauses ("Make sure it all fits into your budget plan document",
# "Fix any conflicts during meetings...", "Write this down clearly now")
# scored 0.0; its real clauses, garbled or not, scored 0.32-0.60.
GOAL_ADDED_CLAUSE_MAX = 0.2


def added_goal_clauses(raw_text, goal):
    """The clauses of `goal` that are not grounded in the request, as
    [(clause, fraction)]. Clauses under ASK_MIN_STEMS content stems are not
    judged, like ask_coverage.

    A one-clause goal is not judged: the goal prompt asks for one
    sentence, and a faithful one-sentence paraphrase in synonyms ("Settle
    the monthly route dispute with a voting method" for "which trail
    should we do?") can share no stems with the request. An added part
    arrives as an extra clause, as run 17's three did."""
    clauses = goal_clauses(goal)
    if len(clauses) < 2:
        return []
    have = content_stems(raw_text)
    added = []
    for clause in clauses:
        stems = content_stems(clause)
        if len(stems) < ASK_MIN_STEMS:
            continue
        fraction = len(stems & have) / len(stems)
        if fraction < GOAL_ADDED_CLAUSE_MAX:
            added.append((clause, fraction))
    return added


def goal_fidelity(raw_text, goal):
    """The whole PATCH 22 goal check, as a dict:
    {ok, extra, missing, uncovered, added, coverage}. `ok` is False on any
    extra figure, any missing figure, any uncovered ask, or (PATCH 40) any
    goal clause the request does not ground."""
    extra, missing = figure_fidelity(raw_text, goal, require_all=True)
    coverage = ask_coverage(request_asks(raw_text), goal)
    uncovered = [ask for ask, _, covered in coverage if not covered]
    added = [clause for clause, _ in added_goal_clauses(raw_text, goal)]
    return {
        "ok": not extra and not missing and not uncovered and not added,
        "extra": extra,
        "missing": missing,
        "uncovered": uncovered,
        "added": added,
        "coverage": coverage,
    }


def figure_divergence(previous, current,
                      min_figures=FIGURE_DIVERGENCE_MIN,
                      max_overlap=FIGURE_DIVERGENCE_MAX_OVERLAP):
    """Two attempts at one task whose figures do not agree, as a dict, or
    None when there is nothing to say.

    None when either attempt asserts fewer than `min_figures` figures -- a
    first attempt that gave no numbers is vague, not contradictory, and the
    difference matters. Run 5's task_91dcc48e opened with a figure-free
    attempt from agent_0dc570e9 for exactly this reason, so the task fires
    twice, not three times, and pretending otherwise would be the measurement
    lying to make the count rounder.

    The returned dict carries both numbers so the log can show the overlap
    that triggered it and the magnitude ratio that did not:
      {overlap, shared, previous, current, ratio}
    `ratio` is largest-figure-to-largest-figure, or None when neither side
    has a plain number (percentages only).
    """
    before, after = set(figures(previous)), set(figures(current))
    if len(before) < min_figures or len(after) < min_figures:
        return None
    union = before | after
    if not union:
        return None
    overlap = len(before & after) / len(union)
    if overlap >= max_overlap:
        return None

    def _largest(values):
        plain = [float(v) for v in values if not v.endswith("%")]
        return max(plain) if plain else None

    prev_max, cur_max = _largest(before), _largest(after)
    ratio = None
    if prev_max and cur_max:
        ratio = max(prev_max, cur_max) / min(prev_max, cur_max)
    return {
        "overlap": overlap,
        "shared": sorted(before & after),
        "previous": sorted(before),
        "current": sorted(after),
        "ratio": ratio,
    }


def software_artifact_reason(text):
    """
    Why this subtask/answer is shaped like a software deliverable, or None.

    Only unmistakable markers count -- a code fence, a definition line, a
    source-file name, a snake_case call, pseudocode, a checksum. Plain words
    such as "implement" are NOT reasons to reject anything (they are reworded
    instead, see plain_register): "implement the seating plan" is ordinary
    English, and rejecting it would cost a respawn for nothing.
    """
    if not text:
        return None
    # PATCH 25. Math notation is not a software deliverable; see strip_math.
    text, _ = strip_math(str(text))
    if "```" in text:
        return "contains a code block"
    match = _CODE_FILENAME_RE.search(text)
    if match:
        return f"names a source-code file ({match.group(0)!r})"
    if _CODE_STATEMENT_RE.search(text):
        return "contains a code definition"
    match = _SNAKE_CALL_RE.search(text)
    if match:
        return f"contains a function call ({match.group(0).strip()!r})"
    # PATCH 10: the dotted form, reported distinctly from the snake_case one
    # so a log says which rule fired. _without_quoted_example strips the
    # parenthesised evidence before this reaches a respawn's ghost context.
    match = _DOTTED_CALL_RE.search(text)
    if match:
        return f"contains a method call ({match.group(0).strip()!r})"
    match = _SOFTWARE_ARTIFACT_WORD_RE.search(text)
    if match:
        return f"describes a software artifact ({match.group(0)!r})"
    if looks_like_source_code(text):
        return "is written as code"
    return None


# Code-coded word -> plain word. Ordered: longer phrases first.
_PLAIN_REGISTER_SUBS = (
    # "a conflict resolver" -> "a way to resolve conflict". The \1 in the
    # template (the noun) is filled in by plain_register below.
    (re.compile(r"\b([A-Za-z\-]+) (resolvers?)\b", re.IGNORECASE), r"way to resolve \1"),
    (re.compile(r"\bimplementation of\b", re.IGNORECASE), "details of"),
    (re.compile(r"\bimplementations\b", re.IGNORECASE), "plans"),
    (re.compile(r"\bimplementation\b", re.IGNORECASE), "plan"),
    (re.compile(r"\bimplementing\b", re.IGNORECASE), "working out"),
    (re.compile(r"\bimplemented\b", re.IGNORECASE), "worked out"),
    (re.compile(r"\bimplements\b", re.IGNORECASE), "works out"),
    (re.compile(r"\bimplement\b", re.IGNORECASE), "work out"),
    (re.compile(r"\balgorithms\b", re.IGNORECASE), "methods"),
    (re.compile(r"\balgorithm\b", re.IGNORECASE), "method"),
    (re.compile(r"\bmechanisms\b", re.IGNORECASE), "methods"),
    (re.compile(r"\bmechanism\b", re.IGNORECASE), "method"),
    (re.compile(r"\blogic\b", re.IGNORECASE), "rules"),
    (re.compile(r"\bpipeline\b", re.IGNORECASE), "process"),
    (re.compile(r"\bcodify\b", re.IGNORECASE), "write down"),
)


def _match_case(source, replacement):
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


_PLAIN_REGISTER_EXEMPT_CONTEXT = (
    ("mechanism", re.compile(r"\b(?:reaction|defense|defence|feedback|transport|binding|catalytic|failure)\s+mechanisms?\b", re.IGNORECASE)),
    ("logic", re.compile(r"\blogic\s+gates?\b", re.IGNORECASE)),
    ("pipeline", re.compile(r"\b(?:water|gas|oil|fuel|fluid|steam|sewer)\s+pipeline\b", re.IGNORECASE)),
)


def plain_register(text):
    """
    Rewords code-coded vocabulary in a task description into plain English:
    "Implement the voting logic" -> "Work out the voting rules".

    Returns (new_text, [original words replaced]). Callers apply this ONLY
    when the project did not ask for software (see asks_for_software); on a
    software project these words mean exactly what they say.
    """
    if not text:
        return text, []
    replaced = []
    new_text = str(text)
    for pattern, plain in _PLAIN_REGISTER_SUBS:
        exempt_spans = {
            key: [m.span() for m in ctx_re.finditer(new_text)]
            for key, ctx_re in _PLAIN_REGISTER_EXEMPT_CONTEXT
        }

        def _sub(match, plain=plain, exempt_spans=exempt_spans):
            word_lower = match.group(0).lower().rstrip("s")
            for start, end in exempt_spans.get(word_lower, ()):
                if start <= match.start() and match.end() <= end:
                    return match.group(0)
            if match.re.groups:
                # Only the code-coded word is recorded, not the noun it took.
                replaced.append(match.group(match.re.groups))
                filled = plain.replace(r"\1", match.group(1).lower())
                return _match_case(match.group(0), filled)
            replaced.append(match.group(0))
            return _match_case(match.group(0), plain)
        new_text = pattern.sub(_sub, new_text)
    return new_text, replaced
