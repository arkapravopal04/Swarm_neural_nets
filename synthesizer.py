"""
synthesizer.py

Takes final results from all completed tasks and produces the single
human-readable answer -- the one place in the system where the colony's
work becomes English again.

Phase 1 honesty: results are plain strings (Agent.report() calls
str(payload)), there is exactly one root task, and agents run sequentially,
not in parallel. So there is no real conflict to resolve yet -- multiple
agents don't compete to answer the same subtask. resolve_conflicts() exists
as a stub that Phase 2 fills in with real embedding-based voting, once
parallel agents on the same subtask and confidence-scored embeddings both
exist. Building fake conflict resolution now would be dishonest about what
the system can actually do -- an unused method that returns results[0] says
exactly what it is, nothing more.

llm_call_fn is injected at construction, same pattern as judge.py -- the
synthesizer doesn't own a model instance, the orchestrator wires in whatever
already wraps the shared model.
"""

import re

import usage

from text_utils import (
    asks_for_software as _asks_for_software,
    cut_adjacent_repeat as _cut_adjacent_repeat,
    cut_instruction_tail as _cut_instruction_tail,
    cut_self_praise_tail as _cut_self_praise_tail,
    cut_unanchored_tail as _cut_unanchored_tail,
    cut_ungrounded_meta_tail as _cut_ungrounded_meta_tail,
    drop_repeated_sentences as _drop_repeated_sentences,
    dedupe_global_and_cap as _dedupe_and_cap,
    degeneracy_cut as _degeneracy_cut,
    drop_incomplete_tail as _drop_incomplete_tail,
    looks_degenerate as _looks_degenerate,
    cut_model_not_completed as _cut_model_not_completed,
    not_completed_sentence as _not_completed_sentence,
    request_asks as _request_asks,
    without_asks as _without_asks,
    split_sentences as _split_sentences,
    strip_special_tokens as _strip_special_tokens,
    strip_task_ids as _strip_task_ids,
    trim_artifact_tail as _trim_artifact_tail,
    trim_degenerate_tails as _trim_degenerate_tails,
    ungrounded_telemetry as _ungrounded_telemetry,
)
# The prompt's own SPAWN examples, read from the one place they are defined
# rather than restated here -- same reason Orchestrator._matching_exemplar
# imports them. A copy would keep matching text the prompt no longer uses
# the moment someone rewords an example, which is worse than no check.
from agent_node import PROMPT_EXEMPLARS


# PATCH 78. The synthesis rewrite must not change an answer the root already
# settled. L4 run 2026-12-16: the root accepted "C" on T4-12 and the synthesis
# shipped "A) ..."; T2-13's root said "A" and the synthesis gave conflicting
# letters -- two right answers lost after the judge had passed them. Rule-based:
# when the root's accepted REPORT is a short answer carrying one choice letter
# or one number, the final text must carry that same letter (and no other
# label) or that same number; otherwise the root's REPORT ships as is.
ROOT_ANSWER_MAX_WORDS = 20
_LABEL_RE = re.compile(
    r"(?:^|(?<=[\s(\[]))\(?([A-D])\)(?![A-Za-z])"                  # "C)" / "(C)"
    r"|\b(?i:answer|option|choice)\s*(?i:is\s*)?:?\s*\(?([A-D])\b"   # "answer: C" / "option C"
    r"|^\s*\(?([A-D])\)?\s*(?:[.:]|$)"                             # "C." / "C" at line start
    r"|\*\*([A-D])\*\*|\\boxed\{([A-D])\}",                         # "**C**" / "\\boxed{C}"
    re.MULTILINE)   # letters upper-case only: "the answer is a ..." is not a label
# A minus sign only where no word character precedes it: "3-7" is 3 and 7,
# "2026-12-16" no negatives. ".5" and "3.2E+05" read whole.
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
# The root reads as an answer when its one number follows "is / are / equals /
# = / :" (status lines such as "Combined the 2 subtask results." do not).
_ANSWER_LEAD_RE = re.compile(
    r"(?:\b(?:is|are|was|equals)\b|=|\b(?:answer|result|total|value|minimum|maximum)\s*:)[^\d\n]{0,30}$",
    re.IGNORECASE)
# A roll-up or status line is not an answer to protect, whatever its lead.
_STATUS_RE = re.compile(r"\b(?:subtasks?|completed?|done|combined|summari[sz]ed|see (?:the )?synthesis)\b",
                        re.IGNORECASE)
# A bare numeric answer may open directly with the number or a currency/approx prefix
# (e.g. "3.2", "3312.38 m/s", "$750", "Rs. 750").
_BARE_NUM_PREFIX_RE = re.compile(r"^(?:[$€£₹¥~≈]|Rs\.?|USD|INR|EUR|GBP)?$", re.IGNORECASE)


def _labels(text):
    return {next(g for g in m.groups() if g).upper() for m in _LABEL_RE.finditer(str(text or ""))}


def _numbers(text):
    out = set()
    # U+2212 minus and U+2013 en dash as signs: "\u22124" is -4.
    text = str(text or "").replace("\u2212", "-").replace("\u2013", "-")
    for tok in _NUMBER_RE.findall(text):
        try:
            out.add(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


def keep_root_answer(final, root_result):
    """(answer to ship, reason or None). Reason is set when the root's REPORT
    replaced a synthesis that dropped or changed the root's settled answer."""
    root = str(root_result or "").strip()
    if not root or len(root.split()) > ROOT_ANSWER_MAX_WORDS:
        return final, None
    root_labels = _labels(root)
    if len(root_labels) == 1:
        (letter,) = root_labels
        got = _labels(final)
        if letter not in got or got - {letter}:
            return root, f"choice {letter} -> {sorted(got) or 'none'}"
        return final, None
    root_nums = _numbers(root)
    first = _NUMBER_RE.search(root.replace("\u2212", "-").replace("\u2013", "-"))
    if (len(root_nums) == 1 and first and not _STATUS_RE.search(root)
            and (_BARE_NUM_PREFIX_RE.match(root[:first.start()].strip())
                 or _ANSWER_LEAD_RE.search(root[:first.start()]))):
        (value,) = root_nums
        tol = 1e-9 * max(1.0, abs(value))
        if not any(abs(v - value) <= tol for v in _numbers(final)):
            return root, f"number {value:g} missing"
    return final, None


class Synthesizer:
    # FIX: problem_phaser.py caps raw input at 3000 chars before it ever reaches
    # the model; format_output had no equivalent cap on the *output* side. A
    # colony with many completed subtasks could build a results_block that
    # exceeds the model's context window with no truncation at all. Mirrors
    # the same discipline problem_phaser.py already applies on the way in.
    MAX_RESULTS_BLOCK_CHARS = 6000

    # What the user is told when the final decode collapsed from its very
    # first sentence, so there is nothing left after the cut in
    # format_output. Said plainly rather than returned as an empty string or
    # as the degenerate text itself: the run failed at the last step, and a
    # caller (or a reader) that cannot tell that apart from a real answer is
    # exactly the hole this guard exists to close.
    DEGENERATE_ANSWER_MESSAGE = (
        "The final answer collapsed into repeated or scaffolding text from "
        "its first sentence -- no usable answer was produced."
    )

    def __init__(self, llm_call_fn=None):
        self.llm_call_fn = llm_call_fn
        # What format_output had to do to its own output, by kind: "cut",
        # "empty", "shipped_degenerate". A print line is enough to debug one
        # run but invisible in the end-of-run ledger, which is where anyone
        # comparing runs actually looks -- and a guard nobody can see firing
        # is how the cycle cap ended up suspected of not existing.
        #
        # Kept here rather than pushed to ColonyState.record_verdict so this
        # class stays free of the colony: it is handed results and a
        # callable, nothing else. The orchestrator reads this dict when it
        # prints the ledger.
        self.trim_counts = {}
        self.last_rollups_omitted = []
        self._last_omitted_results = []

    def _record_trim(self, kind: str):
        self.trim_counts[kind] = self.trim_counts.get(kind, 0) + 1

    # ------------------------------------------------------------------
    # Collection
    # ------------------------------------------------------------------

    def collect_results(self, colony_state, task_graph, root_task_id=None) -> list:
        """
        Gather results from all completed task nodes, in dependency order.

        Does its own lightweight topological sort over task_graph.tasks
        using each TaskNode's .dependencies list, rather than assuming a
        specific topological-sort method exists on TaskGraph -- keeps this
        self-contained regardless of TaskGraph's internal API.

        Only tasks with status == 2 (complete, per task_graph.py's
        0=pending/1=running/2=complete/3=failed convention) and a non-None
        result are included. Incomplete or failed tasks contribute nothing --
        there's no partial result to synthesize from a task that never
        finished.

        root_task_id, if given, is excluded from the results: it's the final
        answer being assembled, not a subtask contributing to it. Without
        this exclusion, a root task with zero real subtask results still
        shows up as one "result" (its own REPORT), making an empty
        decomposition indistinguishable from a real one.

        Returns a list of {"task_id": str, "description": str, "result": str}
        dicts, ordered so that a task never appears before any task it
        depends on.
        """
        # PATCH 32 (cont.). Reset first so a second call never reports (or,
        # in collect_not_completed, covers with) roll-ups from the first.
        self.last_rollups_omitted = []
        tasks = task_graph.tasks  # dict: task_id -> TaskNode

        completed = {
            tid: t for tid, t in tasks.items()
            if tid != root_task_id
            and getattr(t, "status", None) == 2 and getattr(t, "result", None) is not None
        }

        # PATCH 32 (cont.). Drop a roll-up whose direct children all
        # completed: its children are already in the list, and run 10's
        # synthesizer got a roll-up AND its two children -- three of five
        # items the same fee chain -- copied them, and ignored a concrete
        # rule that appeared once. A child counts as covered when it is in
        # `completed`, or when it failed (status 3) and a completed sibling
        # has the same normalised description (the parent spawned the same
        # subtask again; a respawn reuses the task_id, so it never does
        # this). Decided against the ORIGINAL `completed` set, so a
        # grandparent whose child is itself an omitted roll-up goes too.
        # Omitted roll-ups are completed work, not abandoned work.
        omitted = self._rollups_to_omit(completed, task_graph)
        self.last_rollups_omitted = [tid for tid in completed if tid in omitted]
        self._last_omitted_results = [
            str(getattr(completed[tid], "result", "") or "")
            for tid in self.last_rollups_omitted
            if str(getattr(completed[tid], "result", "") or "").strip()
        ]
        for _ in self.last_rollups_omitted:
            self._record_trim("rollups_omitted")

        # 3-color DFS over task_graph.tasks so dependency cycles are logged and
        # transitive ordering through failed/pending intermediates is preserved.
        ordered_ids = []
        state = {}  # 1 = visiting, 2 = visited

        def visit(task_id):
            st = state.get(task_id, 0)
            if st == 2:
                return
            if st == 1:
                print(f"  [Synthesizer] WARNING: dependency cycle detected involving {task_id!r}")
                return
            task = tasks.get(task_id)
            if task is None:
                state[task_id] = 2
                return
            state[task_id] = 1
            for dep_id in getattr(task, "dependencies", []) or []:
                visit(dep_id)
            state[task_id] = 2
            if task_id in completed:
                ordered_ids.append(task_id)

        for tid in completed:
            visit(tid)

        return [
            {
                "task_id": tid,
                "description": getattr(completed[tid], "description", ""),
                "result": completed[tid].result,
            }
            for tid in ordered_ids
            if tid not in omitted
        ]

    @staticmethod
    def _rollups_to_omit(completed, task_graph) -> set:
        """PATCH 32 (cont.). IDs in `completed` whose direct children (graph
        parent_task_id, not AgentNode.children) are all covered -- see
        collect_results. A task with no children is never omitted, and a
        parent_task_id cycle never omits its whole component."""
        def _norm(text):
            return " ".join(str(text or "").lower().split())

        def _has_text(task):
            return bool(str(getattr(task, "result", "") or "").strip())

        def _kids(task_id):
            direct_children = getattr(task_graph, "direct_children", None)
            if callable(direct_children):
                return list(direct_children(task_id) or [])
            return [t for t in task_graph.tasks.values()
                    if getattr(t, "parent_task_id", None) == task_id]

        # Break any parent_task_id cycles among completed nodes before omission.
        cyclic = set()
        for tid in completed:
            seen = set()
            cur = tid
            while cur in completed and cur not in seen:
                seen.add(cur)
                cur = getattr(completed[cur], "parent_task_id", None)
            if cur == tid:
                cyclic.add(tid)

        omitted = set()
        for tid in completed:
            if tid in cyclic:
                continue
            kids = _kids(tid)
            if not kids:
                continue
            done_descs = {_norm(getattr(k, "description", None))
                          for k in kids if getattr(k, "task_id", None) in completed and _has_text(k)}
            done_descs.discard("")
            if all((getattr(k, "task_id", None) in completed and _has_text(k))
                   or (getattr(k, "status", None) == 3
                       and _norm(getattr(k, "description", None)) in done_descs)
                   for k in kids):
                omitted.add(tid)
        return omitted

    def collect_not_completed(self, task_graph, abandoned_ids, results,
                              root_task_id=None) -> list:
        """PATCH 19. Descriptions of the abandoned subtasks, for the NOT
        COMPLETED block of the synthesis prompt, in a stable order.

        Before this the synthesizer saw ONLY promoted results, so "none of
        the subtasks left any portion unresolved" was the one conclusion its
        input allowed -- run 7 said exactly that with six subtasks abandoned.
        The [PARTIAL RESULT] banner told the user, but it is added by the
        orchestrator after this call and the model never saw it.

        A description that ALSO appears among the completed results is left
        out. Respawns and success-cache hits routinely leave an abandoned
        task and a completed one with the same text (run 6: task_f0bb2e25
        abandoned, task_03a760ea completed, both "Assign individualized
        reading schedules accounting for current progress status"), and
        listing it under both headings would ask the model to report as
        missing a part the answer just covered.
        """
        def _norm(text):
            return " ".join(str(text or "").lower().split())

        covered = {_norm(r.get("description")) for r in results}
        # PATCH 32 (cont.). A roll-up omitted by collect_results is completed
        # work that is no longer in `results`; its description still covers
        # an abandoned same-description attempt, or that attempt would be
        # listed as NOT COMPLETED.
        for task_id in getattr(self, "last_rollups_omitted", None) or ():
            task = task_graph.tasks.get(task_id)
            if task is not None:
                covered.add(_norm(getattr(task, "description", None)))
        seen = set()
        out = []
        for task_id in sorted(abandoned_ids or ()):
            if root_task_id is not None and task_id == root_task_id:
                continue
            task = task_graph.tasks.get(task_id)
            description = getattr(task, "description", None) if task is not None else None
            clean_desc, _ = _strip_task_ids(description or "")
            key = _norm(clean_desc)
            if not key or key in covered or key in seen:
                continue
            seen.add(key)
            out.append(" ".join(str(clean_desc).split()))
        return out

    # ------------------------------------------------------------------
    # Conflict resolution -- Phase 1 stub
    # ------------------------------------------------------------------

    def resolve_conflicts(self, results: list) -> str:
        """
        Phase 1: no parallel agents attempt the same subtask, so there is
        nothing to resolve. Returns the first available result as-is.

        Phase 2: this becomes cosine-similarity-weighted voting across
        multiple agents' embeddings for the same subtask, using each
        agent's confidence score. This is the ONLY method that changes
        when Phase 2 lands -- collect_results and format_output stay as is.
        """
        return results[0]["result"] if results else ""

    # ------------------------------------------------------------------
    # Final English decode
    # ------------------------------------------------------------------

    @classmethod
    def _build_results_block(cls, results: list) -> str:
        """Formats completed results within MAX_RESULTS_BLOCK_CHARS without
        letting one verbose early subtask starve later synthesized results."""
        entries = [
            f"- {r.get('description', '')}\n  Result: {r.get('result', '')}"
            for r in results
        ]
        block = "\n\n".join(entries)
        if len(block) <= cls.MAX_RESULTS_BLOCK_CHARS:
            return block

        budget = cls.MAX_RESULTS_BLOCK_CHARS
        overhead = sum(len(f"- {r.get('description', '')}\n  Result: ") for r in results) + 2 * max(0, len(results) - 1)
        if entries:
            rem_budget = max(0, budget - overhead)
            lens = sorted(len(str(r.get("result", ""))) for r in results)
            # Water-filling: shorter results keep full text; longer results share leftover budget.
            cap = rem_budget // len(results)
            used = 0
            for idx, ln in enumerate(lens):
                rem_items = len(lens) - idx
                fair = (rem_budget - used) // rem_items
                if ln <= fair:
                    used += ln
                else:
                    cap = fair
                    break
        else:
            cap = 0

        trimmed = []
        for r in results:
            desc = str(r.get("description", ""))
            res_text = str(r.get("result", ""))
            prefix = f"- {desc}\n  Result: "
            avail = max(80, cap)
            if len(res_text) > avail:
                kept_sents = []
                used_chars = 0
                for sent in _split_sentences(res_text):
                    if kept_sents and used_chars + len(sent) + 1 > avail:
                        break
                    if not kept_sents and len(sent) > avail:
                        kept_sents.append(sent[:avail].rsplit(" ", 1)[0] + "...")
                        break
                    kept_sents.append(sent)
                    used_chars += len(sent) + 1
                res_text = " ".join(kept_sents) if kept_sents else res_text[:avail]
            trimmed.append(prefix + res_text)

        block = "\n\n".join(trimmed)
        if len(block) <= cls.MAX_RESULTS_BLOCK_CHARS:
            return block

        # Still over budget (e.g. very many subtasks): keep the latest results.
        kept_tail = []
        total = 0
        marker = "... [EARLIER SUBTASK RESULTS OMITTED FOR LENGTH]\n\n"
        budget = cls.MAX_RESULTS_BLOCK_CHARS - len(marker)
        for entry in reversed(trimmed):
            add = len(entry) + (2 if kept_tail else 0)
            if total + add > budget and kept_tail:
                break
            kept_tail.append(entry)
            total += add
        return marker + "\n\n".join(reversed(kept_tail))

    @staticmethod
    def _strip_raw_scaffolding(raw) -> str:
        text = "" if raw is None else str(raw)
        if not text:
            return ""
        end_thinks = list(re.finditer(r"</think>", text, re.IGNORECASE))
        if end_thinks:
            after = text[end_thinks[-1].end():].strip()
            text = after if after else re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
        text = _strip_special_tokens(text)
        text = re.sub(r"-{2,}\s*END\s+OF\s+THINK\s*-{2,}", "", text, flags=re.IGNORECASE)
        text = re.split(r"-{2,}\s*END\s+OF\s+(?:OUTPUT|ANSWER)\s*-{2,}", text, maxsplit=1, flags=re.IGNORECASE)[0]
        text = re.sub(r"^\s*(?:ANSWER|OUTPUT)\s*:\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

    def format_output(self, results: list, problem_spec: str,
                      not_completed: list = None) -> str:
        """
        The single English decode for the entire colony run. One LLM call,
        combining all collected results into a coherent final answer for
        the user.

        Uses self.llm_call_fn, bound at construction (same pattern as
        judge.deep_critique).
        """
        if self.llm_call_fn is None:
            raise ValueError("format_output requires llm_call_fn to be set at Synthesizer construction")

        if not results:
            return "The colony was unable to produce a result for this problem."

        # A part with no result is taken out of the PROBLEM. Shown it, the model
        # worked it out itself, above the code's own "Not completed" line. A
        # finished subtask can hold an unfinished piece, in its own title or
        # repeated as a question in its report, so those are cleaned as well.
        asked = _without_asks(problem_spec, not_completed)
        shown = results
        if not_completed:
            shown = [dict(r, **{k: _without_asks(r[k], not_completed, must_ask=False)
                                for k in ("description", "result") if isinstance(r.get(k), str)})
                     for r in results]
        results_block = self._build_results_block(shown)

        prompt = (
            "Write the answer to the problem below for the person who asked "
            "it. Your material is the COMPLETED WORK. Do not mention agents, "
            "subtasks, or how the work was divided up.\n\n"
            f"PROBLEM: {asked}\n\n"
            f"COMPLETED WORK:\n{results_block}\n\n"
            "Write the answer, built from the COMPLETED WORK. Copy names, "
            "identifiers and numbers from it as they are written there. "
            "Answer each part of the PROBLEM in turn, then stop. "
            "Leave out any part the COMPLETED WORK says nothing about; "
            "do not work it out yourself.\n\n"
            "ANSWER:"
        )

        with usage.call("synthesizer"):
            raw = self.llm_call_fn(prompt)
        if raw is None or not str(raw).strip():
            self._record_trim("empty")
            return "No answer was produced by the final synthesis step."
        raw = self._strip_raw_scaffolding(raw)
        grounding = "\n".join(
            [str(problem_spec or "")]
            + [str(r.get("result", "")) for r in results]
            + list(getattr(self, "_last_omitted_results", None) or ())
        )
        raw, wrote_not_completed = _cut_model_not_completed(raw)
        if wrote_not_completed:
            self._record_trim("model_not_completed_cut")
            print("  [synthesis-trim] cut a not-completed section the model "
                  "wrote itself -- the code-built one is appended instead.")
        cleaned = _drop_incomplete_tail(raw)

        uncut = cleaned
        cleaned, reason = _cut_adjacent_repeat(cleaned)
        if reason is not None:
            self._record_trim("repeat_cut")
            print(f"  [synthesis-trim] final answer cut at {reason} "
                  f"({len(uncut)} -> {len(cleaned)} chars).")

        kept, reason = _degeneracy_cut(cleaned, exemplars=PROMPT_EXEMPLARS)
        if reason is not None:
            self._record_trim("cut")
            print(f"  [synthesis-trim] final answer cut at {reason} "
                  f"({len(cleaned)} -> {len(kept)} chars).")

        untrimmed = kept
        kept, tail_reasons = _trim_degenerate_tails(kept, grounding)
        if "status-report tail" in tail_reasons:
            self._record_trim("status_tail")
            print(f"  [synthesis-trim] final answer cut at a status-report tail "
                  f"({len(untrimmed)} -> {len(kept)} chars).")

        # PATCH 56. A made-up status line mid-answer followed only by meta
        # text, and the prompt's "COMPLETED WORK" label echoed into a line.
        before_meta = kept
        kept, reason = _cut_ungrounded_meta_tail(kept, grounding)
        if reason is not None:
            self._record_trim("meta_tail")
            print(f"  [synthesis-trim] final answer cut at an {reason} "
                  f"({len(before_meta)} -> {len(kept)} chars, PATCH 56).")
        kept = re.sub(r"\s+(?:used\s+)?in (?:the )?COMPLETED WORK(?=\s*:)", "", kept)

        # PATCH 60, before 61: a near-copy of an earlier sentence at the very
        # end hides the self-praise run in front of it from the tail cut.
        before_dup = kept
        kept, dropped = _drop_repeated_sentences(kept)
        if dropped:
            self._record_trim("near_dup")
            print(f"  [synthesis-trim] dropped {dropped} sentence(s) repeating an "
                  f"earlier one ({len(before_dup)} -> {len(kept)} chars, PATCH 60).")
        before_praise = kept
        kept, reason = _cut_self_praise_tail(kept)
        if reason is not None:
            self._record_trim("self_praise")
            print(f"  [synthesis-trim] final answer cut at a {reason} "
                  f"({len(before_praise)} -> {len(kept)} chars, PATCH 61).")
        # PATCH 72. Structural: after every request part is answered, a block
        # answering none and not in the completed work starts the tail.
        before_unanchored = kept
        kept, reason = _cut_unanchored_tail(kept, _request_asks(problem_spec), grounding)
        if reason is not None:
            self._record_trim("unanchored_tail")
            print(f"  [synthesis-trim] final answer cut at a block answering no request "
                  f"part and not in the completed work ({len(before_unanchored)} -> "
                  f"{len(kept)} chars, PATCH 72).")

        allow_code = _asks_for_software(problem_spec)
        kept, art_reasons = _trim_artifact_tail(kept, allow_code=allow_code)
        if art_reasons:
            self._record_trim("artifact_tail")
        kept, instr_reasons = _cut_instruction_tail(kept)
        if instr_reasons:
            self._record_trim("instruction_tail")

        if kept != uncut and kept.strip():
            walked = _drop_incomplete_tail(kept)
            if walked != kept:
                self._record_trim("incomplete_tail_after_cut")
                print(f"  [synthesis-trim] dropped an unfinished sentence the cut "
                      f"exposed ({len(kept)} -> {len(walked)} chars).")
                kept = walked
        if not kept.strip():
            self._record_trim("empty")
            print("  [synthesis-trim] nothing survived the cut -- the final "
                  "decode was degenerate from its first sentence.")
            return self.DEGENERATE_ANSWER_MESSAGE

        # keep_line_breaks, unlike every other caller of this helper: those
        # are cleaning a string that goes back into a prompt as one line,
        # this is the document the user reads. Without it a final answer
        # written as a numbered plan or a bulleted list arrived as one
        # flattened paragraph -- the cleaning passes above all preserve the
        # layout, and then the last one threw it away.
        answer = _dedupe_and_cap(kept, max_chars=self.MAX_RESULTS_BLOCK_CHARS,
                                 keep_line_breaks=True)

        # Reported, not cut. What can still reach here is closer-cycling
        # buried mid-answer, which degeneracy_cut leaves alone on purpose
        # (trim_closer_tail already handles the tail, where cutting is the
        # only place it is safe). A line in the run log beats silently
        # shipping it as if nothing happened, and beats destroying the real
        # content that follows it.
        if _looks_degenerate(answer):
            self._record_trim("shipped_degenerate")
            print("  [synthesis-trim] WARNING: the final answer still reads "
                  "as degenerate after trimming -- shipping it, but the last "
                  "decode of this run did not go cleanly.")

        answer, removed_ids = _strip_task_ids(answer)
        if removed_ids:
            self._record_trim("task_ids_stripped")
            print(f"  [synthesis-trim] removed {removed_ids} internal task "
                  f"ID(s) from the final answer.")

        # Same stance for a made-up log line that is not at the tail, where
        # cutting it would take real content with it.
        made_up = _ungrounded_telemetry(answer, grounding)
        if made_up:
            self._record_trim("shipped_telemetry")
            print(f"  [synthesis-trim] WARNING: the final answer states "
                  f"{len(made_up)} timestamp/metric line(s) no subtask result "
                  f"contains -- shipping it: {made_up[0][:80]!r}")

        # PATCH 24. Appended last, after every cut, so no trim can reach it.
        sentence = _not_completed_sentence(not_completed)
        if sentence:
            self._record_trim("not_completed_appended")
            answer = f"{answer}\n\n{sentence}"
        return answer

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, colony_state, task_graph, problem_spec: str, root_task_id=None,
            abandoned_ids=None) -> str:
        """
        The orchestrator's one call site: gather everything, decode once.

        FIX (root-acceptance bug): if no non-root subtask produced a result,
        there is nothing to synthesize -- calling the LLM anyway on an empty
        results_block let it fabricate a plausible-looking answer from the
        problem_spec alone, indistinguishable from a real synthesis. Return
        an explicit failure string instead of ever making that call.
        """
        self.trim_counts = {}
        self._last_omitted_results = []
        results = self.collect_results(colony_state, task_graph, root_task_id=root_task_id)
        if not results:
            return "No subtask results were produced -- there is nothing to synthesize."
        not_completed = self.collect_not_completed(
            task_graph, abandoned_ids, results, root_task_id=root_task_id
        )
        return self.format_output(results, problem_spec, not_completed=not_completed)