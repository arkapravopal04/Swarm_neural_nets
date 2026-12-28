"""
main brain of the project,

functions this should perform:
SPAWN: agent requests children, orchestrator creates them
PROMOTE: agent finished, orchestrator routes result to parent
EXECUTE: agent failed, orchestrator kills it, extracts ghost, respawns smarter
MERGE: energy low or deadlock, orchestrator consolidates agents
WATCHDOG: monitors agent response latency and resolves systemic lockups
RUN & TERMINATE: manages system lifespan, captures run traces, and retrieves execution specs
"""

import ast
import difflib
import json
import os
import sys
import random
import time
import re
import statistics
import traceback

import serving
import latent_bridge
import thinker as thinker_mod
import usage

import numpy as np
from dataclasses import dataclass, replace
from typing import Optional, Dict, Any, List


# # Assuming these are your custom modules
from colony_state import ColonyState, AgentNode
from task_graph import TaskGraph, TaskNode
from event_queue import Messenger, Event
from agent_node import (
    Agent,
    _dedupe_repeated_sentences,
    EXEMPLAR_SUBTASK_DESCRIPTIONS,
    EXEMPLAR_REPORT_TEXTS,
    EMPTY_DECISION_PLACEHOLDER,
    PROMPT_EXEMPLARS,
    role_may_use_tools,
    may_spawn_decomposers,
    may_convert_to_decomposer,
)
from tools import ToolRegistry, TOOL_ALLOWLIST
from text_utils import (
    ask_coverage,
    figure_values,
    request_figure_labels,
    request_all_figure_labels,
    request_asks,
    request_ask_groups,
    asks_built_on,
    asked_text,
    same_question,
    split_sentences,
    content_stems,
    normalize_identifier,
    normalize_words,
    trim_to_sentences,
    complaint_clause,
    first_clause,
    degeneracy_cut,
    drop_incomplete_tail,
    trim_report,
    asks_differ,
    redo_key,
    scrub_result,
    cut_adjacent_repeat,
    trim_degenerate_tails,
    trim_artifact_tail,
    is_exemplar_echo,
    cut_prompt_header_echo,
    asks_for_software,
    asks_for_artifact,
    FIGURE_DIVERGENCE_MIN,
    FIGURE_DIVERGENCE_MAX_OVERLAP,
    artifact_request_words,
    asserted_figures,
    asserted_identifiers,
    figure_divergence,
    figure_fidelity,
    strip_task_ids,
    supplied_data,
    plain_register,
    software_artifact_reason,
    software_request_words,
)
# For DEGENERATE_ANSWER_MESSAGE only -- the synthesizer instance is injected,
# not constructed here. Imported so a run that produced nothing usable says so
# in the same words whichever guard caught it.
from synthesizer import Synthesizer, keep_root_answer
from judge import _code_without_comments_or_asserts, typed_literal_note
import ghost_extractor

# Software-framing interventions, all on by default (see Orchestrator.__init__).
FRAMING_LEVERS = ("reword", "block")

# memory_state.OUTCOME_ACCEPTED -- repeated rather than imported because
# memory_state pulls in faiss/sentence_transformers at import time.
CACHE_OUTCOME_ACCEPTED = "accepted"

# PATCH 33: memory_state.SUCCESS_CACHE_THRESHOLD, repeated for the same
# reason. Ghost read-back keeps a hit at/above it (tuned for MiniLM).
GHOST_LESSON_THRESHOLD = 0.45
GHOST_LESSON_TOP_K = 3


# --- PATCH 12: the goal-drift gate ------------------------------------------
# PATCH 7 measured; this acts, at the extreme only.
#
# RELATIVE, not absolute. Run 5's whole distribution sat under 0.702 -- that
# was the MAXIMUM, on "Run the voting method over the available books", which
# is almost a restatement of the goal. A fixed cutoff written against that
# corpus is a cutoff against MiniLM's ceiling for this one phrasing, and the
# next problem's ceiling will sit somewhere else entirely. So the threshold is
# a fraction of the highest goal-cosine the run has actually seen.
#
# WHERE THE FRACTION COMES FROM. Run 5's 18 goal-cosines, sorted:
#   0.341 0.365 0.369 | 0.439 0.448 0.452 0.503 0.523 0.628 0.639 0.653
#   0.666 0.666 0.666 0.667 0.702 0.702 0.702
# The largest gap in the low tail is 0.369 -> 0.439 (0.070); every other
# neighbouring gap below 0.5 is under 0.015. That gap is the cluster boundary:
# below it are the three deliverable-manufacturing subtasks (slide deck,
# stakeholder letter, formatted summary) that nobody asked for; above it is
# task_91dcc48e at 0.448, which completed and contributed. Threshold placed in
# the middle of the gap, 0.404, which is 0.575 of 0.702. 0.58 rounds it with
# the margin still on both sides: 0.58 * 0.702 = 0.407, which is 0.038 clear
# of the cluster's top and 0.032 clear of the nearest keeper.
GOAL_DRIFT_GATE_FRACTION = 0.58

# No gate until the run has this many measured goal-cosines, the current
# batch's own included. The threshold is a fraction of the observed MAX, and
# a max taken from two samples is not an observation -- one low-scoring first
# batch would set a ceiling low enough to gate nothing for the rest of the
# run, or a first batch of genuinely peripheral tasks would set one high
# enough to gate its own siblings. Run 5 reached 6 samples inside the first
# three spawns and the low cluster did not appear until the twelfth, so this
# costs nothing there.
GOAL_DRIFT_GATE_MIN_SAMPLES = 6

# MEASURE-ONLY AS OF RUN 7. Scoring, the ledger and the [GATED] marking all
# stay on; the DROP does not happen.
#
# Run 6 is the reason. Its goal_vector was built from a 246-character string
# whose last 116 characters were "---THESE THREE QUESTIONS NEED TO BE
# ANSWERED IN ORDER--END OF OUTPUT-- -- -- --" (fixed upstream now, in
# _clean_goal_text). Five subtasks were dropped, four of them conflict
# resolution -- which is the goal's OWN third clause -- while task_d4aace3c,
# "Design conflict-resolution protocols for unresolved preferences", scored
# 0.242, LOWER than three of the five, escaped the gate only because it
# spawned before the run reached GOAL_DRIFT_GATE_MIN_SAMPLES, and then
# COMPLETED and was promoted. That is a direct counterexample: the gate's
# own ordering put a task that produced accepted work below tasks it refused
# to start.
#
# Replaying the 19 scores against the CLEANED goal does not rescue them --
# it makes the picture worse (4 of the 5 stay under threshold, and 3 more
# join them, task_d4aace3c included). The clause-level numbers say why: the
# goal is a three-clause conjunction, its embedding sits in the average of
# the three, and a subtask that nails exactly ONE clause is far from that
# average by construction. task_24766b16 scores 0.202 against the whole goal
# and 0.259 against the clause it actually serves; task_3d7a8019 scores
# 0.296 and 0.466. The run's max, 0.658, belongs to a subtask that straddles
# two clauses. So the threshold is a multi-clause ceiling applied to
# single-clause children, and goal sanitation alone does not fix it.
#
# Re-arm (with a per-clause reference, most likely) only after a run shows a
# clean goal string AND a distribution where the gate's ordering and the
# run's own outcomes agree.
GOAL_DRIFT_GATE_ACTS = False

# PATCH 35. Spawn-time duplicate check. A subtask whose description embeds at
# or above this cosine to a task that is live or completed is not spawned
# again: that task becomes its dependency instead. Deliberately high --
# siblings from one decomposition routinely sit in the 0.6-0.8 band and are
# different work; a duplicate is the same instruction reworded. Normalised
# text equality counts as a match whatever the cosine (and is the only test
# when there is no embedding model).
SPAWN_DEDUP_COSINE = 0.92
# Run 21. The bar against a COMPLETED task on the SAME request part (PATCH
# 63's matcher): re-plans of finished work scored 0.636-0.775, but so do
# different tasks ("total transport cost" vs "total meal cost", 0.74), which
# the part match tells apart.
SPAWN_DEDUP_COMPLETED_COSINE = 0.6


def _cosine(a, b) -> Optional[float]:
    """
    PATCH 7. Cosine between two embeddings, or None when the answer would be
    meaningless.

    None -- not 0.0 -- on a missing or zero-norm vector. Problem_Phaser falls
    back to np.zeros(embed_dim) for goal_vector on a degenerate parse
    (problem_phaser.py:601) and on an exception (:636), and a zero vector has
    no direction: scoring against it would report every subtask as maximally
    drifted and bury the real distribution in fabricated zeros. The caller
    counts these separately instead.

    Mirrors judge.semantic_check's arithmetic deliberately, so a drift number
    in the spawn log and a similarity number in a tier-2 verdict are the same
    measurement and can be compared directly.
    """
    if a is None or b is None:
        return None
    try:
        x = np.asarray(a, dtype="float32").ravel()
        y = np.asarray(b, dtype="float32").ravel()
        if x.size == 0 or y.size == 0 or x.shape != y.shape:
            return None
        nx = float(np.linalg.norm(x))
        ny = float(np.linalg.norm(y))
        if not np.isfinite(nx) or not np.isfinite(ny) or nx == 0.0 or ny == 0.0:
            return None
        dot = float(np.dot(x, y) / (nx * ny))
        return dot if np.isfinite(dot) else None
    except Exception:
        return None


def _without_quoted_example(reason: str) -> str:
    """software_artifact_reason minus its quoted evidence: "names a
    source-code file ('scorer.py')" -> "names a source-code file". Anything
    written to an agent's fail_reason becomes its respawn's ghost context,
    and quoting the file or function name back would hand the replacement
    the exact framing the rejection exists to stop."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", reason)


@dataclass
class TaskReservation:
    """What the admission rule and the per-task ceiling know about one task.
    See the RESERVE_* constants in Orchestrator.__init__."""
    kind: str                # "executor" | "decomposer" | "root"
    k: int = 0               # children in its admitted SPAWN batch (queued overflow included)
    spawned: bool = False    # False until a SPAWN batch is admitted; k is provisional until then
    sunk: int = 0            # task spend before its current attempt began
    conv_sunk: int = 0       # spend carried in by a TASK TOO LARGE conversion
    attempts: int = 0        # agents spawned for this task so far
    k_peak: int = 0          # largest k any earlier attempt had admitted (ceiling only)


class Orchestrator:
    def __init__(self, colony_state: ColonyState, task_graph: TaskGraph, messenger: Messenger,
                 phaser=None, judge=None, memory_store=None, synthesizer=None,
                 model=None, tokeniser=None, embed_model=None,
                 budget_override: Optional[int] = None,
                 framing_levers=FRAMING_LEVERS,
                 energy_trace_path: Optional[str] = None,
                 root_role: str = "decomposer",
                 thinker=None, think_plan: bool = True,
                 tools_enabled: bool = True,
                 item_id: Optional[str] = None):
        if root_role not in ("decomposer", "executor"):
            raise ValueError(f"root_role must be 'decomposer' or 'executor', not {root_role!r}")
        # "executor" answers the request with one executor and its tools, no
        # decomposition: the executor path TRAINING_SPEC gate G4 measures.
        self.root_role = root_role
        self.tools_enabled = bool(tools_enabled)
        self.item_id = item_id
        self.tool_calls_executed = 0
        self.colony = colony_state
        # Which software-framing interventions act this run: "reword"
        # (plain wording for code-coded subtask vocabulary) and/or "block"
        # (reject code-shaped SPAWN/REPORT, scrub code-shaped DIE text).
        # Detection and its counters run regardless, so a run with
        # framing_levers=() is the measured baseline the others compare to.
        unknown = set(framing_levers) - set(FRAMING_LEVERS)
        if unknown:
            raise ValueError(f"unknown framing_levers {sorted(unknown)}; "
                             f"valid: {sorted(FRAMING_LEVERS)}")
        self.framing_levers = frozenset(framing_levers)
        self.task_graph = task_graph
        self.messenger = messenger
        self.agent_counter = 0 
        self.root_task_id: Optional[str] = None
        self.running = True
        self.run_trace: Optional[Dict[str, Any]] = None
        # PATCH 7. One record per spawned subtask:
        # {task_id, description, goal_drift, parent_drift}. Measure-only this
        # round -- nothing reads it except the GOAL DRIFT AT SPAWN ledger
        # section, which exists to produce the distribution a threshold can
        # later be picked from. Appended even when a drift is None, so the
        # "not measurable" cases are visible rather than silently absent.
        self.goal_drift_samples: List[Dict[str, Any]] = []

        # PATCH 12. Description embeddings computed by the goal-drift gate at
        # batch-screen time, keyed by the task_id the batch already allocated,
        # and consumed (popped) by _spawn_child_task so a survivor is embedded
        # once per run rather than twice. A dropped subtask's entry is popped
        # by the gate itself -- nothing else ever looks it up.
        self._gate_description_embeddings: Dict[str, Any] = {}
        self._ask_vectors: Dict[str, Any] = {}  # PATCH 63: request part -> embedding
        # task_id -> the user's words for its part, shown to every later agent
        # on that task (AgentNode.request_part). The task text never changes.
        self.request_part_notes: Dict[str, str] = {}

        # PATCH 12, measure-only mode. task_ids the gate scored below
        # threshold while GOAL_DRIFT_GATE_ACTS is False. Read once, by
        # _measure_spawn_drift, to mark the ledger entry the spawn itself
        # files -- see the note in _screen_goal_drift_batch.
        self._gate_would_drop: set = set()

        # PATCH 22 (measure-only). Spawned subtasks whose description states
        # a figure the user's request does not, as [(task_id, [figures],
        # description)]. Nothing reads it but the ledger.
        self.unsupplied_figure_subtasks: List[Any] = []
        self.spawned_subtask_count = 0
        # PATCH 29. Agents spawned, and how many carried the request in
        # their prompt.
        self.request_prompt_counts = {"agents": 0, "with_request": 0}

        # PATCH 17 (measure-only). One vector per goal clause, from the
        # phaser's spec. Scored alongside goal_drift, never instead of it:
        # nothing reads clause_drift except the ledger, so the two
        # distributions can be compared on the same run.
        self.goal_clause_texts: List[str] = []
        self.goal_clause_embeddings: List[Any] = []

        # PATCH 16. The last REPORT each task produced, as
        # {task_id: (agent_id, untrimmed result)}. One entry per task,
        # overwritten at every REPORT, so the comparison is always against
        # the immediately preceding attempt at the SAME task -- a warn
        # retry by the same agent as much as a respawn by a new one.
        self._task_last_report: Dict[str, Any] = {}

        # Injected shared components -- NONE of these were wired in previously.
        # phaser: Problem_Phaser instance (turns raw text into a spec + budget)
        # judge: Judge instance (tiered verification before promotion)
        # memory_store: MemoryStore instance (ghost + success indices)
        # synthesizer: Synthesizer instance (final English decode)
        # model/tokeniser: shared LLM, needed to actually construct live Agent
        #   objects -- previously the orchestrator only ever touched AgentNode
        #   (data), never the Agent (reasoning) class, so nothing ever ticked.
        # embed_model: shared SentenceTransformer, used to embed agent outputs
        #   before handing them to judge.decide() for semantic_check.
        self.phaser = phaser
        self.judge = judge
        self.memory_store = memory_store
        self.synthesizer = synthesizer
        self.model = model
        self.tokeniser = tokeniser
        self.embed_model = embed_model

        # Populated by initialize_colony() once Problem_Phaser has run.
        self.spec: Optional[Dict[str, Any]] = None

        # task_id -> number of times _kill_and_respawn has respawned an
        # agent for that task. A2: this is now enforcement, not just
        # observation -- see MAX_TASK_ATTEMPTS below.
        self.respawn_counts: Dict[str, int] = {}
        self._root_answer_critiqued = False   # PATCH 78
        # task_id -> which SPAWN batch of the run it came from (_given_up_on).
        self.spawn_plan_of: Dict[str, int] = {}
        self._spawn_plans = 0
        self._last_spawn_refused = 0
        self._empty_spawns: Dict[str, int] = {}   # agent -> batches that held nothing new

        # task_id -> the last REPORT text seen for that task, whatever the
        # judge made of it. The salvage value when a task is abandoned:
        # eleven agents burned on one task_id still produced *something*,
        # and handing the parent that plus an explicit abandonment marker
        # beats handing it nothing.
        self.last_partial_result: Dict[str, str] = {}

        # Tasks abandoned by the attempt cap, so terminate() can say so.
        self.abandoned_tasks: set = set()
        # task_id -> why it was abandoned, for terminate() and the partial
        # result's cause line: the attempt cap, the energy ceiling, or no
        # energy to respawn.
        self.abandon_reasons: Dict[str, str] = {}

        # PATCH 35. spawner TASK id -> task ids it asked for that already
        # existed elsewhere in the colony (live or completed), linked in
        # place of spawning a duplicate. Keyed by task, not agent, so a
        # respawned decomposer on the same task inherits them the way it
        # inherits its direct children. Read by _open_child_task_ids (wait
        # on a live one), the YOUR SUBTASKS rows and the completed-child
        # predicate; _notify_borrowers delivers a live one's result when it
        # closes.
        self.borrowed_tasks: Dict[str, List[str]] = {}
        # Reused-task count of the SPAWN being handled, read by
        # _release_spawner_if_nothing_started right after it.
        self._last_spawn_reused = 0
        # task_id -> (spent, ceiling) for a task whose REPORT was promoted
        # after its agents had already crossed the energy ceiling. The
        # result is kept -- it was produced and judged good -- but the
        # overrun is recorded so the ledger stays honest about it.
        self.completed_over_ceiling: Dict[str, tuple] = {}
        # Tasks whose ceiling overshoot has already been logged once.
        self.ceiling_overshoot_logged: set = set()

        # Child tasks that never got an agent because spawn_agent had no
        # energy for them -- see _close_unstartable_child.
        self.unstarted_tasks: set = set()

        # agent_id -> the exact REPORT text that last earned it a judge WARN.
        # Used to short-circuit an agent that answers a WARN by resubmitting
        # the identical string (see handle_completion's warn branch).
        self.last_warned_report: Dict[str, str] = {}
        # PATCH 41. task_id -> WARNs drawn by every attempt on that task, so
        # the judge's one-WARN-then-critique rule survives a respawn.
        self.task_warn_counts: Dict[str, int] = {}
        # PATCH 42 (measure-only). (cosine, new task, closest completed
        # sibling, description) for each subtask spawned beside finished ones.
        self.sibling_redo_samples: list = []

        # High-water mark of len(self.live_agents), sampled once per tick.
        self.peak_live_agents = 0

        # Ticks elapsed, and how often the energy ledger is printed mid-run.
        # A run interrupted before terminate() used to leave nothing but
        # thousands of heartbeat lines to read; one ledger every
        # LEDGER_EVERY_TICKS puts the whole budget picture on a single screen
        # while the run is still going.
        self.tick_count = 0
        self.LEDGER_EVERY_TICKS = 20

        # Hard ceiling on tick count. With a large budget_override a colony
        # that never converges can run until the session dies, which reads
        # identically to "still working" in the log. Stopping at a fixed tick
        # count and saying so distinguishes "ran out of time" from "ran out
        # of energy" at a glance.
        self.MAX_TICKS = 800
        self.hit_tick_ceiling = False

        # Diagnostic lever: when set, replaces the budget the Problem_Phaser
        # derives for the run (see initialize_colony). Non-standard by
        # design -- it exists to answer "is energy the binding constraint?"
        # without the phaser's estimate in the way.
        self.budget_override = budget_override

        # Where terminate() appends this run's per-task energy records (one
        # JSON line per run), the data RESERVE_* is re-fitted from. None = off.
        self.energy_trace_path = energy_trace_path

        # THINK_FIRST.md. A thinker solves the whole request before the
        # colony starts; None = off (every run before it). shared_plan is its
        # best PLAN, shown in every agent's think() seed when think_plan.
        self.thinker = thinker
        self.think_plan = think_plan
        self.thinker_result: Optional[Dict[str, Any]] = None
        self.resolved_by: Optional[str] = None
        # The colony's own answer when the thinker's was shipped instead.
        self.colony_answer: Optional[str] = None
        self.colony_error: Optional[str] = None
        self.usage = usage.Usage()      # real tokens and seconds of the last run
        self.shared_plan: Optional[str] = None

        # Live Agent objects (the think/decide/execute reasoning wrapper),
        # keyed by agent_id. Distinct from ColonyState.agents, which only
        # holds the AgentNode data records. Previously nothing populated
        # this at all -- the colony could spawn task nodes and agent
        # records forever with no reasoning loop ever actually running.
        self.live_agents: Dict[str, Agent] = {}
        self.memory_pool = None
        if latent_bridge.is_latent_enabled():
            import inspect
            import latent_pool
            from latent_pool import LatentMemoryPool
            hot_gpu_slots = latent_pool.recommended_hot_gpu_slots()
            pool_params = inspect.signature(LatentMemoryPool.__init__).parameters
            if "hot_gpu_slots" in pool_params:
                self.memory_pool = LatentMemoryPool(
                    max_total_slots=16384,
                    hot_gpu_slots=hot_gpu_slots,
                )
            else:
                self.memory_pool = LatentMemoryPool(max_total_slots=16384)
        self.latent_steps_total: int = 0
        self.text_think_tokens_total: int = 0
        self._final_pool_stats: Optional[Dict[str, Any]] = None
        self._latent_step_energy_rem: Dict[str, int] = {}
        self.forward_passes_total: int = 0
        self.think_forwards_total: int = 0
        self.decide_forwards_total: int = 0
        self.peak_agent_kv_slots: int = 0
        self._counted_agent_forwards: set = set()
        # decide_from_memory counts non-finite logit aborts process-wide; keep
        # this colony's starting value so telemetry reports only its own.
        self._nonfinite_logit_start: int = int(getattr(latent_bridge, "NONFINITE_LOGIT_EVENTS", 0) or 0)

        # Hyperparameters
        self.energy_when_new_by_role = {
            "executor": 2,
            "verifier": 2,
            "decomposer": 4,
        }
        self.energy_when_new = 4  # fallback default for an unrecognized role
        self.energy_threshold_stress = 10
        self.energy_threshold_death = 5

        # A crashing agent.run() is debited the same flat cost as spawning a
        # fresh agent of its role (energy_when_new_by_role) -- crashing isn't
        # free just because no tokens were produced. After this many
        # *consecutive* crashes (reset on any successful tick), the agent is
        # routed through the normal kill/respawn path (failure_request)
        # instead of being retried forever on the same broken state.
        self.MAX_CONSECUTIVE_CRASHES = 3

        # A2: how many times one task_id may be respawned before it is
        # abandoned outright. Without this, a task that no agent can satisfy
        # recycles until the colony hits energy death with nothing completed
        # (observed: one task_id consuming eleven agents in a single run).
        # Abandoning it converts that into a bounded failure that still
        # returns a partial answer -- the task is marked failed, its best
        # partial result is pushed to the parent with an explicit marker,
        # and its dependents are released so the rest of the graph can
        # finish.
        #
        # One respawn, two agents. It was 3: over the four g6 runs (245
        # respawns) 23 of 112 second attempts were accepted, 2 of 76 third and
        # 0 of 57 fourth, and every item with such a late acceptance scored 0.
        self.MAX_TASK_ATTEMPTS = 1

        # Whole-batch rejections by the derived-subtask guard (a copied
        # exemplar, or software framing on a non-software project) respawn
        # the decomposer without any agent having executed anything, so they
        # do not spend MAX_TASK_ATTEMPTS: task_97d0d827 was abandoned on
        # guard trips alone. They get their own, separate cap instead; past
        # it a rejection counts as an ordinary attempt again, and the
        # per-task energy ceiling bounds them throughout.
        self.MAX_DERIVED_REJECTIONS = 3
        self.derived_rejection_counts: Dict[str, int] = {}

        # J-6: a critique that stopped before giving a verdict found no error in
        # the agent's report, so it gets its own uncounted retry cap instead of
        # burning MAX_TASK_ATTEMPTS. Track real rejections separately so a task
        # abandoned solely after missing verdicts is never labelled "rejected".
        self.MAX_NO_VERDICT_RETRIES = 2
        self.no_verdict_counts: Dict[str, int] = {}
        # J-10: per task, each REPORT tier 3 rejected (its text and the code behind
        # it) with that verdict. The same one again gets the same verdict.
        self.rejected_reports: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
        self.task_had_rejection: set = set()

        # Energy reservation, admission and the per-task ceiling. Evaluated
        # and calibrated against the real tick loop in
        # sims/reservation_formula (REPORT.md there has the numbers).
        #
        # What one ATTEMPT of a task costs its own task (spawn + think ticks
        # + child-result injections + tier-3 critiques; never its children's
        # spend), at p75 of a successful attempt:
        #   executor        e             = RESERVE_EXECUTOR
        #   decomposer(k)   alpha + beta*k   (linear in its batch size k:
        #                   each child adds its SPAWN-payload tokens and one
        #                   result injection)
        #   root(k)         decomposer(k) + sigma. The root is billed exactly
        #                   like any decomposer; sigma is a reserve for its
        #                   roll-up being sent back by review, whose failure
        #                   ends the run.
        # These are measured quantities -- re-fit them from a real run's
        # task_energy_spent ledger (sims/reservation_formula/fit_quantiles.py)
        # when the token caps or the cycle cap change.
        self.RESERVE_EXECUTOR = 27.0
        self.RESERVE_DECOMPOSER_BASE = 20.5
        self.RESERVE_PER_CHILD = 6.0
        self.RESERVE_ROOT_EXTRA = self.RESERVE_DECOMPOSER_BASE / 2

        # Admission: new work (bootstrap, a SPAWN batch, a TASK TOO LARGE
        # conversion, a respawn) is allowed only while
        #     spent + sum of every unfinished task's remaining reservation
        #           + the new work's reservation  <=  budget - ADMISSION_FLOOR
        # A decomposer that has not SPAWNed yet reserves its cheapest
        # decomposition (k=1, one child) -- reserving nothing for its children
        # let the top of the tree admit work the bottom could never afford,
        # and reserving its full fan-out made the root unstartable below ~230.
        # A batch that does not fit is cut to the largest k that does; the
        # rest is DROPPED and the decomposer told so. Bundling the overflow
        # into one child does not save energy: that child DIEs TASK TOO LARGE
        # and needs the budget admission just said was not there.
        # The floor keeps the colony out of energy death (tick() stops at
        # <= energy_threshold_death with work in flight).
        self.ADMISSION_CONTROL = True
        self.ADMISSION_FLOOR = self.energy_threshold_death + 1
        self.task_reservations: Dict[str, TaskReservation] = {}
        # Tasks whose next spawn is a TASK TOO LARGE conversion already
        # admitted in handle_failure, so spawn_agent must not re-check it.
        self._admitted_conversions: set = set()

        # Per-task energy ceiling: the runaway guard across ALL of a task's
        # agents, in units of one attempt's p75 cost.
        #     ceiling = conv_sunk + TASK_CEILING_ATTEMPTS * own_cost
        # i.e. four p75 attempts of what THIS task should cost. A decomposer's attempt grows with k, the
        # root's carries sigma, and a converted task carries the executor
        # spend it arrived with (conv_sunk) instead of having it eat its
        # decomposer share. A per-ATTEMPT ceiling was tested and dropped: the
        # cycle cap (Agent.MAX_NON_TERMINAL_CYCLES) already stops one agent
        # first.
        #
        # The 4 is no longer MAX_TASK_ATTEMPTS + 1. The attempt cap says how many
        # tries are worth starting, this says when a task has run away, and the
        # second has to stay clear of tries that work: accepted second attempts
        # in the four g6 runs had cost their task a median of 56 energy and at
        # most 95. Tied to a cap of 1 the executor ceiling would be 54 and cut
        # off about half of them; at 4 it is 108.
        #
        # A decomposer's ceiling is priced at its fan-out cap (or its largest
        # admitted batch, if bigger), not at the k=1 admission uses. At k=1 a
        # decomposer stuck re-planning -- every attempt paying for THINK ticks
        # and a SPAWN payload that fails validation -- was priced BELOW an
        # executor. Priced at the cap it is 130 (root 195), and it does not
        # drop back when a respawn re-plans from k=0. This is the role
        # multiplier, at whichever role the task holds now: a TASK TOO LARGE
        # conversion re-prices it as a decomposer from that point.
        #
        # No depth multiplier: each task is billed only its own spend, so
        # depth adds nothing to a task's cost. Measured over every scenario in
        # sims/reservation_formula (real tier-3 cost), the highest spend/
        # ceiling is 0.37 at the root and 0.20 three levels down -- headroom
        # grows with depth, the opposite of what a depth multiplier corrects.
        #
        # Checked on every cycle (_run_live_agents) as well as on the respawn
        # decision, because a task can cross the line mid-agent with no
        # respawn boundary in between. Overshoot is therefore bounded by one
        # cycle, except on the cycle that produced a REPORT/DIE or handed off
        # a SPAWN/TOOL: that result is adjudicated first rather than
        # discarded, so the agent gets one more cycle before it can be stopped.
        self.TASK_CEILING_ATTEMPTS = 4

        self.SHORT_ANSWER_WORD_THRESHOLD = 12

        self.MAX_SUBTASKS_ROOT = 3
        self.MAX_SUBTASKS_NON_ROOT = 2

        # A decomposer's SPAWN batch over the fan-out cap used to get its
        # overflow crammed into one bundled child -- which, being several
        # unrelated items forced into one agent, reliably DIEd as "TASK TOO
        # LARGE" and got re-split anyway (a wasted respawn cycle, twice per
        # run at cap=2/3). Now the overflow beyond `cap` is parked here
        # (keyed by the decomposer's agent_id, already fully resolved --
        # see handle_spawn) and drained one item at a time in
        # _drain_pending_overflow, called whenever one of that decomposer's
        # children genuinely completes and frees a slot. Keeps the same
        # "at most `cap` concurrently in-flight children" invariant the cap
        # exists for, without discarding or force-merging anything.
        self.pending_overflow: Dict[str, list] = {}
        self._last_spawn_refusal_reason: Optional[str] = None

    def _generate_id(self) -> str:
        """Generates a unique 8-character ID for new agents."""
        return f"agent_{self._id_hex()}"

    def _generate_task_id(self) -> str:
        """Generates a unique ID for new task graph nodes."""
        return f"task_{self._id_hex()}"

    # Heartbeats a running agent may go without being ticked before the
    # watchdog respawns it. A tick runs every live agent that is not waiting
    # for something, so a healthy one is never more than one behind.
    MAX_SILENT_TICKS = 3

    def _now(self) -> int:
        """The colony's clock: heartbeats, not seconds. Liveness used to be 30
        wall-clock seconds, so a slow GPU or a busy machine could respawn an
        agent the same seed left alone elsewhere, and the seconds it had been
        silent were printed in the next agent's prompt."""
        return getattr(self, "tick_count", 0)

    def _in_graph_order(self, task_ids) -> list:
        """A set of task ids in the order the tasks were created. A set of
        strings iterates in an order that changes with every process."""
        order = {tid: i for i, tid in enumerate(self.task_graph.tasks)}
        return sorted(task_ids, key=lambda tid: (order.get(tid, len(order)), str(tid)))

    def _id_hex(self) -> str:
        """8 hex digits from this run's own generator, seeded once from
        `random` (which main and bench_runner seed). Agent ids are printed in
        every decide() prompt, so uuid4 ids gave the same seed a different
        run each time. Its own generator, so drawing an id never shifts
        anything else that reads `random`."""
        if getattr(self, "_id_rng", None) is None:
            self._id_rng = random.Random(random.getrandbits(64))
        return f"{self._id_rng.getrandbits(32):08x}"

    def _check_energy(self) -> int:
        """Returns the current energy budget of the colony."""
        return getattr(self.colony, 'budget_remaining', 0)
    
    def _get_energy_status(self, rem_energy: int) -> str:
        """Evaluates the energy levels safely against the thresholds."""
        if rem_energy <= self.energy_threshold_death:
            return "death"
        elif rem_energy <= self.energy_threshold_stress:
            return "stressed"
        return "fine"
    
    def _release_sender_latent_mem(self, agent_id: Optional[str]) -> None:
        """Free a sender's latent_mem (if still live) when dropping a completion_request."""
        if not agent_id:
            return
        live_sender = self.live_agents.get(agent_id)
        if live_sender is None:
            return
        if getattr(live_sender, "latent_mem", None) is not None:
            release_fn = getattr(live_sender, "_release_latent_mem", None)
            if callable(release_fn):
                release_fn()
            else:
                live_sender.KV_Cache = None

    def _route_events(self, events: List[Event]):
        """Routes incoming events with their payloads and updates agent activity trackers."""
        now = self._now()
        for e in events:
            # Maintain active pulse tracking on every agent dispatching events
            if e.from_agent and e.from_agent != "orchestrator":
                agent = self.colony.get_agent(e.from_agent)
                if agent:
                    agent.last_active = now

            if e.type in ("completion_request", "failure_request", "spawn_request", "tool_request"):
                payload_dict = e.payload or {}
                stale_task = payload_dict.get("task_id") if e.type in ("completion_request", "failure_request") else None
                if stale_task and stale_task in self.abandoned_tasks:
                    print(f"  [stale-event] dropping {e.type} from {e.from_agent} "
                          f"for abandoned task {stale_task}.")
                    if e.type == "completion_request":
                        self._release_sender_latent_mem(e.from_agent)
                    continue
                sender = None
                tid = stale_task
                if e.from_agent and e.from_agent != "orchestrator":
                    sender = self.colony.get_agent(e.from_agent)
                    if sender is None:
                        print(f"  [stale-event] dropping {e.type} from retired agent {e.from_agent}.")
                        if e.type == "completion_request":
                            self._release_sender_latent_mem(e.from_agent)
                        continue
                    tid = tid or getattr(sender, "task_id", None)
                t_node = self.task_graph.tasks.get(tid) if tid else None
                if t_node is not None:
                    if t_node.status in (2, 3):
                        print(f"  [stale-event] dropping {e.type} from {e.from_agent} "
                              f"for closed task {tid} (status={t_node.status}).")
                        if e.type == "completion_request":
                            self._release_sender_latent_mem(e.from_agent)
                        continue
                    if (e.from_agent and e.from_agent != "orchestrator"
                            and t_node.agent_id is not None and t_node.agent_id != e.from_agent):
                        print(f"  [stale-event] dropping {e.type} from stale owner {e.from_agent} "
                              f"for task {tid} (owner={t_node.agent_id}).")
                        if e.type == "completion_request":
                            self._release_sender_latent_mem(e.from_agent)
                        continue

            if e.type == "spawn_request":
                self.handle_spawn(e)
            elif e.type == "completion_request":
                self.handle_completion(e)
            elif e.type == "failure_request":
                self.handle_failure(e)
            elif e.type == "tool_request":     
                self.handle_tool_request(e)
            elif e.type == "parent_notification":
                self.handle_parent_notification(e)

    def _refresh_unblocked_agents(self, unblocked_ids: list) -> None:
        now = self._now()
        for uid in unblocked_ids or ():
            t = uid if isinstance(uid, TaskNode) else self.task_graph.tasks.get(uid)
            if t is not None and t.status == 1 and t.agent_id:
                ag = self.colony.get_agent(t.agent_id)
                if ag is not None:
                    ag.last_active = now

    def _parent_agent_id_for_task(self, task: Optional[TaskNode]) -> Optional[str]:
        if task is None or not getattr(task, "parent_task_id", None):
            return None
        parent_task = self.task_graph.tasks.get(task.parent_task_id)
        pid = getattr(parent_task, "agent_id", None) if parent_task is not None else None
        return pid if pid and self.colony.get_agent(pid) is not None else None

    def _process_unblocked_tasks(self):
        """Finds tasks whose dependencies are met and spawns agents for them."""
        ready_tasks = self.task_graph.get_ready_tasks()
        for task in ready_tasks:
            if getattr(task, 'agent_id', None) is None:
                parent_id = self._parent_agent_id_for_task(task)
                ghost_ctx = self._child_ghost_context(self._context_dependencies(task))
                if self.spawn_agent(role=task.required_role, task_id=task.task_id, parent_id=parent_id, ghost_context=ghost_ctx) is None:
                    self._close_unstartable_child(task.task_id, parent_id)

    def _run_live_agents(self):
        """
        The missing heartbeat: drives Agent.think()/decide()/execute() for
        every agent whose task is currently running.
        """
        available_roles = ["decomposer", "executor", "verifier"]
        # Tools offered: tools.ADVERTISED_TOOLS (run_code, verify_math) --
        # PATCH 50 took the file tools off the menu.
        available_tools = (
            ToolRegistry.list_tools() if getattr(self, "tools_enabled", True) else []
        )

        for agent_id, live_agent in list(self.live_agents.items()):
            task_id = live_agent.task_id
            task_node = self.task_graph.tasks.get(task_id)
            if task_node is None or task_node.status != 1:
                # Only tick agents actively bound to a running task. This
                # also naturally covers a task waiting on unmet dependencies
                # (status stays 0 until TaskGraph.assign_agent lets it become
                # 1 -- see the fix there) -- such an agent already exists in
                # live_agents (spawn_agent creates it eagerly) but is simply
                # never ticked until its task is actually ready to run.
                continue

            if live_agent.awaiting is not None:
                continue

            # Belt and braces for handle_parent_notification's gate: whatever
            # cleared `awaiting`, a decomposer is not ticked while any child
            # is unfinished -- it cannot REPORT a complete result, and each
            # tick spends one of its capped cycles. Re-set rather than just
            # skipped, so the deadlock watchdog keeps treating it as waiting
            # instead of as silent.
            if getattr(live_agent, "role", None) == "decomposer" and self._open_child_task_ids(agent_id):
                live_agent.awaiting = "children"
                continue

            agent_node = self.colony.get_agent(agent_id)
            prev_len = len(live_agent.thought_process)
            prev_latent_steps = self._int_attr(live_agent, "latent_steps_taken", "latent_think_steps")
            was_capped = getattr(live_agent, "cycles_capped", False)
            # SPAWN closed for lack of energy runs the same reduced-menu
            # decide() as the cap, and its overrides land in
            # cycle_cap_coerced -- so it has to count as a decision too, or
            # "forced" can exceed "decisions" in the ledger.
            was_final = getattr(live_agent, "final_only", was_capped)
            try:
                action = live_agent.run(available_roles, available_tools, requirements=None)
                # Tallied so the final report shows whether the cycle cap
                # is firing, and how often the model ignored its menu.
                if getattr(live_agent, "cycles_capped", False) and not was_capped:
                    self.colony.record_verdict("cycle_cap_reached")
                # A run() that STARTED capped is a decision made with the
                # reduced menu -- run() skips think() and goes straight to a
                # decide() whose prompt no longer offers THINK/SPAWN. This is
                # the counter that shows enforcement working: cycle_cap_coerced
                # below counts only the decisions where the model ignored the
                # reduced menu anyway, so it reads 0 exactly when the strip
                # does its job.
                if was_final:
                    self.colony.record_verdict("cycle_cap_decisions")
                if getattr(live_agent, "cap_coerced_last_run", False):
                    self.colony.record_verdict("cycle_cap_coerced")
                # Observation only: pseudocode in an agent's own reasoning
                # is the reflex showing up before any action, and nothing
                # else would count it.
                new_thoughts = str(getattr(live_agent, "thought_process", "") or "")[prev_len:]
                if self._software_framing_reason(new_thoughts) is not None:
                    self.colony.record_verdict("software_framing_think_detected")
            except Exception as e:
                print(f"Agent {agent_id} crashed during run(): {e}")
                print(traceback.format_exc())

                fail_reason = f"CRASH in run(): {e}"
                give_up = True

                crash_cost = self.energy_when_new_by_role.get(live_agent.role, self.energy_when_new)
                self.colony.debit_energy(agent_id, crash_cost, category="crash")

                if agent_node:
                    agent_node.last_active = self._now()
                    agent_node.fail_reason = fail_reason
                    agent_node.crash_count += 1
                    give_up = agent_node.crash_count >= self.MAX_CONSECUTIVE_CRASHES
                    crash_label = f"{agent_node.crash_count} times in a row"
                else:
                    # Retire unregistered live_agent immediately so it cannot spin every tick.
                    dropped_live = self.live_agents.pop(agent_id, None)
                    self._latent_step_energy_rem.pop(agent_id, None)
                    self._record_agent_think_stats(dropped_live)
                    if dropped_live is not None:
                        dropped_live.KV_Cache = None
                        dropped_live.last_hidden_state = None
                    crash_label = "with no registered colony node"

                if give_up:
                    print(f"Agent {agent_id} crashed {crash_label} -- "
                          f"routing through kill/respawn instead of retrying every tick.")
                    self.messenger.push_event(
                        "failure_request",
                        agent_id,
                        {
                            "task_id": task_id,
                            "role": live_agent.role,
                            "parent_id": live_agent.parent_id,
                            "result": fail_reason,
                        }
                    )
                # A crash is billed like a spawn, and a crash-loop under
                # MAX_CONSECUTIVE_CRASHES reaches no respawn decision at
                # all -- so it needs the same per-cycle boundary the
                # normal path gets below.
                self._enforce_task_energy_ceiling(agent_id, task_id)
                continue

            if agent_node:
                agent_node.last_active = self._now()
                agent_node.crash_count = 0

            new_chars = len(live_agent.thought_process) - prev_len
            delta_latent_steps = max(
                0,
                self._int_attr(live_agent, "latent_steps_taken", "latent_think_steps") - prev_latent_steps,
            )
            if delta_latent_steps > 0:
                total_steps = self._latent_step_energy_rem.get(agent_id, 0) + delta_latent_steps
                latent_energy = total_steps // 16
                self._latent_step_energy_rem[agent_id] = total_steps % 16
                cost = max(1, new_chars // 100) + latent_energy
            else:
                cost = max(1, new_chars // 100)
            self.colony.debit_energy(agent_id, cost, category="think_tick")

            # The ceiling, checked every cycle rather than only where
            # MAX_TASK_ATTEMPTS is. This covers the cycles that reach no
            # terminal action -- a THINK, a refused TOOL/SPAWN -- and so
            # produce no respawn decision for the old check to fire on.
            #
            # Skipped for the cycle that just produced a REPORT or DIE, or
            # that handed off a SPAWN/TOOL: that work is queued for the next
            # tick's _route_events and has not been judged yet, so killing
            # the agent here would spend the energy and then throw the result
            # away -- the opposite of what the ceiling is for. It is not a
            # hole, because every way that adjudication can end also checks:
            # promote completes the task, execute/DIE and the two warn
            # short-circuits route through _kill_and_respawn, and a plain
            # WARN -- the loop that actually overspends, since every pass
            # through it is a REPORT cycle -- checks in handle_completion
            # before sending the agent back. That is where the REPORT is
            # salvaged rather than discarded: by then it has been rejected
            # and recorded in last_partial_result.
            # The same predicate Agent.run uses to decide whether the cycle
            # counted as non-terminal, so the rule here is exactly "a cycle
            # that was charged is a cycle that is checked". A dispatched TOOL
            # sets no `awaiting` but is still work in flight -- its result
            # arrives before the next tick -- so retiring the agent on it
            # would strand the call.
            handed_off = (getattr(live_agent, "awaiting", None) is not None
                          or (action == "TOOL"
                              and getattr(live_agent, "fail_reason", None) is None))
            if action not in ("REPORT", "DIE") and not handed_off:
                self._enforce_task_energy_ceiling(agent_id, task_id)

        # Refresh timestamps at end of synchronous loop so earlier siblings are not penalized
        # for inference time spent by later siblings in the same tick.
        end_now = self._now()
        for aid, live in list(self.live_agents.items()):
            node = self.colony.get_agent(aid)
            t = self.task_graph.tasks.get(live.task_id) if node is not None else None
            if node is not None and t is not None and t.status == 1 and live.awaiting is None:
                node.last_active = end_now

    def initialize_colony(self, problem_spec: str):
        """System entry point. Bootstraps the first task and the root agent."""
        # PATCH 33: the success cache lives for ONE colony run. The notebook
        # builds one MemoryStore and reuses it for every new_colony(), so
        # without this a later prompt could be served accepted entries from
        # an earlier one. Ghosts are untouched: they persist by design.
        # getattr: test fakes of the store need not implement it.
        if self.memory_store is not None:
            clear_session = getattr(self.memory_store, "clear_session", None)
            if callable(clear_session):
                clear_session()
        self.root_task_id = "root_task_0"

        if self.phaser is not None:
            with usage.call("phaser"):
                spec = self.phaser.parse_problem(problem_spec)
                spec = self.phaser.estimate_complexity(spec)
        else:
            spec = {
                "raw_text": problem_spec,
                "goal": problem_spec,
                "goal_vector": None,
                "requirement": [],
                "domain": "General Discourse",
                "colony_budget": self.colony.budget_remaining or 100,
            }
        self.spec = spec

        self.colony.budget_remaining = spec.get("colony_budget") or self.colony.budget_remaining
        # The phaser's budget replaces whatever ColonyState was constructed
        # with, so the ledger's reconciliation baseline has to move with it.
        # Safe here: no debit has landed yet (the root spawn is below).
        self.colony.starting_budget = self.colony.budget_remaining

        if self.budget_override is not None:
            # starting_budget has to move with budget_remaining: the ledger's
            # reconciliation check compares starting_budget - debits + credits
            # against budget_remaining, and would report a phantom leak of
            # exactly the override delta if only one of the two changed.
            print(f"[initialize_colony] BUDGET OVERRIDE ACTIVE: phaser proposed "
                  f"{self.colony.budget_remaining}, using {self.budget_override}. "
                  f"This run is NON-STANDARD.")
            self.colony.budget_remaining = self.budget_override
            self.colony.starting_budget = self.budget_override

        # Printed unconditionally, on both paths. The override branch above
        # only announces itself when it fires, which made "the override did
        # not land" and "the override landed on the same number the phaser
        # proposed" look identical in a log. This line is the one to read.
        print(f"[initialize_colony] EFFECTIVE COLONY BUDGET: "
              f"{self.colony.budget_remaining} "
              f"(source={'override' if self.budget_override is not None else 'phaser'}, "
              f"phaser proposed {spec.get('colony_budget')}, "
              f"starting_budget={self.colony.starting_budget})")

        self.colony.goal_embedding = spec.get("goal_vector")
        self.goal_clause_texts = list(spec.get("goal_clauses") or [])
        self.goal_clause_embeddings = list(spec.get("goal_clause_vectors") or [])

        goal_text = spec.get("goal", problem_spec)
        print(f"[initialize_colony] goal ({len(goal_text)} chars): {goal_text}")
        print(f"[initialize_colony] software framing guard: "
              f"{'ON' if self._software_framing_guard_active else 'OFF'}")

        root_node = TaskNode(
            task_id=self.root_task_id,
            description=goal_text,
            required_role=self.root_role,
            requirements=spec.get("requirement", []),
        )
        self.task_graph.add_task(root_node)
        # Problem_Phaser dedupes/caps the goal before returning it in spec --
        # the root task description (what the judge prints on WARN) must be
        # that exact same string, not a re-derived one, since goal_vector
        # was embedded from it. A mismatch here means a future edit split
        # the description assignment from the phaser's cleaned goal again.
        assert self.task_graph.tasks[self.root_task_id].description == goal_text

        print(f"Colony initialized. Bootstrapping root task: {self.root_task_id}")
        if (self.spawn_agent(role=self.root_role, task_id=self.root_task_id) is None
                and "admission_root_refused" in self.colony.verdict_counts):
            # Nothing smaller than root + one decomposer + one executor can
            # answer anything. Closed now rather than left pending, which
            # the deadlock watchdog would retry every tick to MAX_TICKS.
            self._abandon_task(
                self.root_task_id, None, None, 0,
                reason=("the budget is below the cheapest possible "
                        "decomposition of the task"),
                reason_label="admission",
            )

    def _pool_parent_key(self, task_node, parent_agent_id):
        """Return parent's task_id when resolvable, else fall back to parent_agent_id."""
        if parent_agent_id:
            parent_agent = self.colony.get_agent(parent_agent_id)
            parent_tid = getattr(parent_agent, "task_id", None) if parent_agent is not None else None
            if parent_tid:
                return parent_tid
        if task_node is not None:
            parent_tid = getattr(task_node, "parent_task_id", None) or getattr(task_node, "parent_id", None)
            if parent_tid:
                return parent_tid
        return parent_agent_id

    def spawn_agent(self, role: str, task_id: str, parent_id: Optional[str] = None, ghost_context: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """SPAWN: Creates an agent, assigns it to a task, and deducts energy.

        NOTE on dependency gating: this still eagerly creates a live Agent
        and debits spawn energy even if the task isn't ready yet (unmet
        dependencies). That's an intentional, smaller-footprint choice --
        see TaskGraph.assign_agent's fix -- rather than deferring agent
        creation itself. _run_live_agents already refuses to tick an agent
        whose task_node.status != 1, so a dependency-gated agent simply sits
        idle in self.live_agents until TaskGraph flips its task to running.
        """
        self._last_spawn_refusal_reason = None
        spawn_cost = self.energy_when_new_by_role.get(role, self.energy_when_new)
        if not self.colony.can_spawn(spawn_cost):
            self._last_spawn_refusal_reason = "no_energy"
            print(
                f"Cannot spawn {role} for task {task_id}: insufficient energy "
                f"(budget={self.colony.budget_remaining}, cost={spawn_cost})."
            )
            return None

        admitted_conversion = task_id in self._admitted_conversions
        self._admitted_conversions.discard(task_id)
        reservation = self._reservation(task_id)
        if reservation.attempts == 0:
            if task_id == self.root_task_id and not self._admits():
                self._last_spawn_refusal_reason = "admission"
                print(f"  [admission] root refused: its cheapest decomposition "
                      f"({self._remaining_reservation(task_id):.0f}) does not fit "
                      f"budget {self.colony.starting_budget} minus the "
                      f"{self.ADMISSION_FLOOR} floor.")
                self.colony.record_verdict("admission_root_refused")
                return None
        elif admitted_conversion:
            pass
        else:
            saved = (reservation.k, reservation.spawned, reservation.sunk)
            if role == "decomposer":
                if reservation.spawned:
                    reservation.k_peak = max(reservation.k_peak, reservation.k)
                kept = self._kept_children_count(task_id)
                if kept:
                    reservation.k, reservation.spawned = 0, True
                else:
                    reservation.k, reservation.spawned = 0, False  # it plans again
            reservation.sunk = self.colony.task_energy_spent.get(task_id, 0)
            if not self._admits():
                attempt = self._remaining_reservation(task_id)
                committed = self.committed_energy()
                spent = self.colony.starting_budget - self.colony.budget_remaining
                reservation.k, reservation.spawned, reservation.sunk = saved
                self._last_spawn_refusal_reason = "admission"
                print(f"  [admission] respawn on {task_id} refused: another "
                      f"attempt does not fit the uncommitted budget (attempt "
                      f"{attempt:.0f}, spent {spent}, committed with it "
                      f"{committed:.0f}, limit "
                      f"{self.colony.starting_budget - self.ADMISSION_FLOOR}).")
                self.colony.record_verdict("admission_respawn_refused")
                return None

        agent_id = self._generate_id()

        task_node = self.task_graph.tasks.get(task_id)
        description = task_node.description if task_node else task_id
        requirements = task_node.requirements if task_node else []

        if not ghost_context and self.spec:
            overall_goal = self.spec.get("goal") or self.spec.get("raw_text")
            if overall_goal:
                overall_goal = self._goal_line(overall_goal)
                ghost_context = f"[Project goal] {overall_goal}"

        parent_node = self.colony.get_agent(parent_id) if parent_id else None
        generation = (parent_node.generation + 1) if parent_node else 0
        # D4 (review): a respawn whose parent agent was retired is reparented
        # (unregister_agent) and can arrive with parent_id=None, which used to
        # make it generation 0 -- a root prompt and root fan-out deep in the
        # tree. Now that depth is capped, the task graph's depth is the floor.
        generation = max(generation, self._task_depth(task_id))

        new_agent = AgentNode(
            agent_id=agent_id,
            role=role,
            status="running",
            parent_id=parent_id,
            task=description,
            task_id=task_id,
            ghost_context=ghost_context,
            requirements=requirements,
            generation=generation,
            # PATCH 8. Set only on a task the requirements filter emptied, so
            # every agent that runs it -- first attempt, respawn, or a TASK
            # TOO LARGE conversion, all of which come through here -- gets the
            # project referent. Read off the TaskNode rather than recomputed,
            # so a conversion cannot lose it the way the ghost-context path
            # loses the project goal line on attempt 2.
            goal_referent=getattr(task_node, "goal_referent", None),
            # PATCH 29. Every agent, whatever its role or attempt.
            request_text=self._request_text(),
            request_part=self.request_part_notes.get(task_id),
            # THINK_FIRST.md P3: background in the think() seed only.
            shared_plan=self.shared_plan,
            last_active=self._now(),
        )

        self.colony.register_agent(new_agent)
        self.task_graph.assign_agent(task_id, agent_id)
        reservation.attempts += 1
        # PATCH 29 ledger row: the log prints a full prompt only on DIE, so
        # "did the fee agent see 9,000" is otherwise unanswerable from it.
        self.request_prompt_counts["agents"] += 1
        if new_agent.request_text:
            self.request_prompt_counts["with_request"] += 1
        if parent_node is not None:
            # Read by Agent.final_actions: a decomposer with no child yet
            # finishes by SPAWNing, one whose children exist by REPORTing.
            parent_node.has_spawned = True
        
        # Debit the initialization energy cost from the colony budget
        self.colony.debit_energy(agent_id, spawn_cost, category="spawn")
        self.agent_counter += 1

        if self.model is not None and self.tokeniser is not None:
            live_agent = Agent(self.tokeniser, self.model, self.messenger, new_agent)
            live_agent.tool_domain = (self.spec or {}).get("domain", "General Discourse")
            # Read at prompt time, so a decomposer's prompt states its
            # subtasks' current status from the graph, not from whatever
            # child-result injections are still inside its thought window.
            live_agent.child_status_fn = (
                lambda tid=task_id: self._direct_child_statuses(tid))
            if self.memory_pool is not None:
                live_agent.latent_pool = self.memory_pool
                pending_ids = []
                seen_ids = set()
                for dep_id in self._context_dependencies(task_node):
                    dep_node = self.task_graph.tasks.get(dep_id)
                    if (dep_id not in seen_ids
                            and getattr(dep_node, "status", None) != 3
                            and self.memory_pool.has(dep_id)):
                        seen_ids.add(dep_id)
                        pending_ids.append(dep_id)
                if role == "decomposer":
                    child_ids = [
                        getattr(child_task, "task_id", None)
                        for child_task in self.task_graph.direct_children(task_id)
                    ] + list(self.borrowed_tasks.get(task_id, []))
                    for cid in child_ids:
                        if cid and cid not in seen_ids and self.memory_pool.has(cid):
                            seen_ids.add(cid)
                            pending_ids.append(cid)
                if pending_ids:
                    live_agent.pending_latent_task_ids = pending_ids
            self.live_agents[agent_id] = live_agent

        if role == "decomposer":
            self._inherit_existing_children(agent_id, task_id, new_agent)

        return agent_id

    def _existing_children(self, task_id):
        """Direct and borrowed (PATCH 35) subtasks of task_id."""
        children = list(self.task_graph.direct_children(task_id))
        children += [self.task_graph.tasks[t]
                     for t in self.borrowed_tasks.get(task_id, [])
                     if t in self.task_graph.tasks]
        return children

    def _kept_children_count(self, task_id):
        """PATCH 39. How many subtasks a decomposer respawn on task_id keeps
        without re-planning: all of them when every one completed, else 0
        (a failed one may be SPAWNed again, so the respawn is priced as
        planning)."""
        rows = self._direct_child_statuses(task_id)
        if rows and all(r["status"] in ("completed", "replaced") for r in rows):
            return sum(1 for r in rows if r["status"] == "completed")
        return 0

    def _inherit_existing_children(self, agent_id, task_id, node):
        """PATCH 39. A decomposer spawned on a task that already has
        subtasks -- a respawn after its REPORT was rejected -- starts as one
        that has spawned, with its completed subtasks' results in its notes.

        has_spawned lives on the agent node and was never carried over, so
        run 17's respawned root got the SPAWN/DIE menu
        (_decomposer_awaiting_first_spawn) with four completed subtasks on
        its task, re-planned all four, and spent ~300 energy redoing them.
        With has_spawned set, PATCH 36's rule gives it REPORT/DIE when every
        subtask completed, so the respawn re-writes the roll-up instead."""
        children = self._existing_children(task_id)
        if not children:
            return
        node.has_spawned = True
        completed = [c for c in children if c.status == 2 and c.result]
        live_agent = self.live_agents.get(agent_id)
        injected = 0
        if live_agent is not None:
            for child in completed:
                result_str = self._scrub_result(
                    str(child.result).strip(), "parent_injection",
                    task_id=child.task_id)
                if len(result_str) > self.CHILD_EXCERPT_CHARS:
                    result_str = result_str[:self.CHILD_EXCERPT_CHARS] + "..."
                text = f"\n[CHILD RESULT - {child.task_id}]: {result_str}\n"
                live_agent.thought_process += text
                self.colony.debit_energy(agent_id, max(1, len(text) // 100),
                                         category="injection")
                injected += 1
        self.colony.record_verdict("decomposer_respawn_inherited")
        print(f"  [respawn-inherit] {agent_id} on {task_id}: {len(children)} "
              f"existing subtask(s), {len(completed)} completed -- starts as "
              f"having spawned; {injected} result(s) injected.")

    _SUBTASK_KEY_SYNONYMS = {
        "depends_on": "dependencies",
        "deps": "dependencies",
        "desc": "description",
    }
    _SUBTASK_VALID_KEYS = ("role", "task", "label", "dependencies", "description")

    @classmethod
    def _normalize_subtask_keys(cls, sub: dict) -> dict:
        """Returns a copy of sub with keys cleaned up: whitespace stripped,
        known synonyms mapped to their canonical name, and anything left
        over (a typo like "rolle"/"taask") fuzzy-matched against the valid
        key set."""
        normalized = {}
        for key, value in sub.items():
            clean_key = key.strip() if isinstance(key, str) else key
            if clean_key in cls._SUBTASK_KEY_SYNONYMS:
                # Exact synonyms are checked first and win outright -- a
                # known synonym like "depends_on" must never fall through
                # to the fuzzy pass below and risk resolving to some other
                # valid key instead of its intended canonical name.
                normalized[cls._SUBTASK_KEY_SYNONYMS[clean_key]] = value
            elif isinstance(clean_key, str) and clean_key not in cls._SUBTASK_VALID_KEYS:
                fuzzy_key = normalize_identifier(clean_key, cls._SUBTASK_VALID_KEYS, cutoff=0.75)
                normalized[fuzzy_key or clean_key] = value
            else:
                normalized[clean_key] = value
        return normalized

    _REQ_FILTER_STOPWORDS = frozenset({
        "the", "a", "an", "and", "or", "of", "to", "for", "in", "on", "at",
        "must", "should", "with", "without", "against", "as", "is", "are",
        "be", "by", "that", "this", "it", "its", "into", "than", "not",
        "specify", "design", "estimate", "under", "since", "base", "cannot",
        "survive", "remain", "via", "show", "just", "but", "final",
        # PATCH 9. Words that carry no domain meaning in a requirement
        # sentence, so an overlap on one of them is noise, not relevance.
        # Measured: task_b029d4e5 ("Group records by their normalized
        # title-author pairings...") qualified for tier 1 -- the strongest
        # tier -- on "per" and "one" alone, against "Answers must remain
        # within one paragraph per question."
        #
        # Three groups, all of them structural rather than topical:
        #   quantifiers and determiners,
        #   obligation verbs (every requirement is phrased as one, so they
        #     match everything and distinguish nothing),
        #   and the meta-vocabulary the phaser uses to talk ABOUT answers
        #     rather than about the domain.
        # Deliberately NOT added: "books", "titles", "votes", "members",
        # "readings" -- those are this project's actual subject matter and
        # an overlap on them is real signal.
        "per", "one", "two", "three", "each", "any", "all",
        "need", "needs", "needed", "required", "require", "requires",
        "may", "can", "will", "shall",
        "answer", "answers", "question", "questions", "response",
        "responses", "output", "outputs", "result", "results",
        "solution", "solutions", "within", "prior", "set",
    })
    # PATCH 9. Tier 1 kept every requirement sharing >=1 exact significant
    # word, with no cap -- a strictly weaker test than tier 2 below it,
    # which requires a stem match AND returns at most two. A single shared
    # token is noise at this corpus size. Tier 1 now needs two shared words
    # and is capped like tier 2; a requirement that reaches only one word
    # falls through to the stem path rather than being promoted on it.
    REQ_EXACT_MIN_WORDS = 2
    REQ_MAX_INHERITED = 2

    @classmethod
    def _significant_words(cls, text: str) -> set:
        words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower())
        return {w for w in words if w not in cls._REQ_FILTER_STOPWORDS}

    # Longest first: the first suffix that fits wins.
    _STEM_SUFFIXES = (
        "ations", "ation", "ments", "ment", "ings", "ing", "ers", "ies",
        "ied", "ed", "er", "es", "ly", "s",
    )

    @classmethod
    def _stem(cls, word: str) -> str:
        """
        Light suffix-stripping stem, capped at five characters.

        The plain five-character prefix this replaces could never make
        'vote'/'votes'/'voting'/'voters' meet ('votes' vs 'votin' vs
        'voter'), and skipped words under five letters entirely, so 'book'
        and 'books' could only ever meet as an exact match. A subtask
        about counting book votes then shared "no vocabulary" with a goal
        about choosing books by vote, and the derived-subtask guard threw
        the batch away.
        """
        for suffix in cls._STEM_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[:-len(suffix)]
                break
        if word.endswith("e") and len(word) > 3:
            word = word[:-1]
        return word[:5]

    @classmethod
    def _stems(cls, words: set) -> set:
        """Stems for a word set, so 'vote'/'votes'/'voting' and
        'cooled'/'cooling' can still meet."""
        return {cls._stem(w) for w in words}

    _CODE_HINT_RE = re.compile(
        r"^\s*(def |class |import |from \w+ import |return |for \w+ in |if .+:|"
        r"[\w\.\[\]]+\s*=\s*\S)",
        re.MULTILINE,
    )

    @classmethod
    def _looks_like_code(cls, output) -> bool:
        """
        True when this output is source code rather than prose, so tier 2's
        prose-vs-prose similarity score can be skipped (see the call site in
        handle_completion for why the score is meaningless on code).

        Deliberately conservative: a fenced block or a clean ast.parse is
        proof; otherwise several code-shaped lines are required, so an
        English answer that happens to contain one `x = 3` is not mistaken
        for a program.
        """
        text = str(output or "").strip()
        if not text:
            return False
        if "```" in text:
            return True
        try:
            tree = ast.parse(text)
        except SyntaxError:
            pass
        else:
            # A bare sentence parses as an Expr of a Name/Call chain often
            # enough that "it parsed" alone is not evidence. Require at least
            # one real statement.
            if any(not isinstance(node, ast.Expr) for node in tree.body):
                return True
        return len(cls._CODE_HINT_RE.findall(text)) >= 3

    def _filter_requirements_for_task(self, description: str, requirements: list) -> list:
        """
        The constraints a child task actually inherits.

        FIX (inverted fallback): "no keyword overlap" used to mean "inherit
        EVERY requirement" -- exactly backwards. A subtask that shares no
        vocabulary with a requirement is the subtask that requirement has
        nothing to do with. That fallback is how a task like "implement the
        binomial PMF" ended up carrying "operating temperature must exceed
        1450C" and DIEing on a contradiction it was never asked to satisfy.

        No overlap now yields nothing. Between the two, a softer prefix-stem
        pass catches morphological near-misses ("cooling" vs "coolant") and
        returns at most the two best-scoring requirements -- enough to keep a
        genuinely-related constraint from being dropped over a suffix, not
        enough to reinstate the dump-everything behaviour.

        PATCH 9 (tier 1). The exact pass used to keep every requirement
        sharing ONE word, unbounded -- weaker than the stem tier beneath it,
        which demands a match and caps the result at two. So the "strongest"
        tier was the one most easily satisfied by noise, and run 4's
        task_b029d4e5 inherited a constraint on the strength of "per" and
        "one". It now takes REQ_EXACT_MIN_WORDS shared words, returns the
        REQ_MAX_INHERITED best, and falls through to the stem pass when no
        requirement reaches the bar instead of settling for a one-word hit.

        PATCH 9 (logging). Every tier logs now, tier 1 included. It was the
        only silent one, so a run's log showed the two degraded tiers and
        said nothing about the 6 tasks on the nominally-good path -- the
        tier distribution could not be read off a log at all.
        """
        if not requirements:
            return []
        task_words = self._significant_words(description)
        if not task_words:
            print("  [requirements] task description has no significant words -- "
                  "inheriting no requirements.")
            return []

        scored_exact = []
        for r in requirements:
            shared = task_words & self._significant_words(r)
            if len(shared) >= self.REQ_EXACT_MIN_WORDS:
                scored_exact.append((len(shared), r, shared))
        if scored_exact:
            scored_exact.sort(key=lambda triple: -triple[0])
            kept = [r for _, r, _ in scored_exact[:self.REQ_MAX_INHERITED]]
            shared_words = sorted(set().union(*[s for _, _, s in scored_exact[:self.REQ_MAX_INHERITED]]))
            print(f"  [requirements] tier 1 (exact) for '{description[:60]}' -- "
                  f"inheriting {len(kept)} of {len(requirements)} requirement(s) "
                  f"on shared words {shared_words}"
                  + (f"; {len(scored_exact) - len(kept)} more qualified and were "
                     f"capped at {self.REQ_MAX_INHERITED}"
                     if len(scored_exact) > len(kept) else ""))
            return kept

        task_stems = self._stems(task_words)
        scored = []
        for r in requirements:
            overlap = len(task_stems & self._stems(self._significant_words(r)))
            if overlap:
                scored.append((overlap, r))
        if scored:
            scored.sort(key=lambda pair: -pair[0])
            partial = [r for _, r in scored[:self.REQ_MAX_INHERITED]]
            print(f"  [requirements] tier 2 (stem) -- no requirement reached "
                  f"{self.REQ_EXACT_MIN_WORDS} exact shared words for "
                  f"'{description[:60]}' -- inheriting the {len(partial)} "
                  f"closest requirement(s) by stem overlap only.")
            return partial

        print(f"  [requirements] tier 3 -- no keyword overlap at all for "
              f"'{description[:60]}' -- inheriting NO requirements (previously "
              f"this inherited all of them, which is what forced unrelated "
              f"constraints onto narrow subtasks). PATCH 8 attaches the "
              f"project goal as this task's referent instead.")
        return []

    _VALID_ROLES = ("decomposer", "executor", "verifier")

    def _enforce_child_role(self, requested_role: str, parent_id: Optional[str]) -> str:
        requested_role = requested_role or "executor"
        normalized_role = normalize_identifier(requested_role, self._VALID_ROLES, cutoff=0.75)
        if normalized_role:
            requested_role = normalized_role

        parent_node = self.colony.get_agent(parent_id) if parent_id else None
        if parent_node is None or parent_node.role != "decomposer":
            return requested_role
        if requested_role == "verifier":
            return requested_role
        if may_spawn_decomposers(parent_node.generation):
            # D4 (TRAINING_SPEC.md §6.3): every decomposer up to
            # MAX_DECOMPOSER_GENERATION keeps PATCH 37's rule, not just the root.
            # PATCH 37. The root's children keep the role the root asked
            # for. Run 16's root asked for four executors, one per clause;
            # forced to decomposers, each re-planned the WHOLE request (it
            # is in every prompt verbatim, PATCH 29) -- the watering one
            # spawned plot and fee subtasks -- and the colony spent its
            # budget computing 9000/12 six times. A chunk that turns out too
            # big for one executor still converts via TASK TOO LARGE.
            return "decomposer" if requested_role == "decomposer" else "executor"
        return "executor"

    # Stands in for a result that scrub_result cut to nothing. Shaped like
    # the [ABANDONED ...] and [NOT STARTED ...] markers so the parent can
    # see there is a gap, and never "" or the degenerate text.
    DEGENERATE_RESULT_MARKER = (
        "[NO USABLE OUTPUT -- this subtask's result was degenerate from its "
        "first sentence ({reason}), so nothing from it was kept.]"
    )

    def _scrub_result(self, result, where: str, task_id: Optional[str] = None):
        """
        Returns `result` with its degenerate parts removed (text_utils.scrub_result).

        Called at promotion and again at each injection into another
        agent's prompt, so all consumers get the same cleaned text. The
        promotion call does the actual work. The injection calls are no-ops
        on text that was already scrubbed (scrub_result is idempotent), so
        they only fire for results that reached storage another way, such as
        an abandoned task's salvaged partial. The counters record which of
        the two did the cutting.

        Source code is returned unchanged, the same exemption the report-trim
        uses. So is anything that is not a non-empty string.
        """
        if not isinstance(result, str) or not result.strip() or self._looks_like_code(result):
            return result
        kept, reasons = scrub_result(result, exemplars=PROMPT_EXEMPLARS,
                                     grounding=self._grounding_for(task_id))
        if not reasons:
            return result

        label = task_id or "?"
        self.colony.record_verdict(f"result_scrubbed_at_{where}")
        print(f"  [result-scrub:{where}] {label}: removed {', '.join(reasons)} "
              f"({len(result)} -> {len(kept)} chars).")
        if kept.strip():
            return kept

        self.colony.record_verdict(f"result_empty_after_scrub_at_{where}")
        print(f"  [result-scrub:{where}] {label}: nothing survived -- replaced "
              f"with an explicit no-usable-output marker.")
        return self.DEGENERATE_RESULT_MARKER.format(reason=reasons[0])

    def _supporting_task_ids(self, task_id: str) -> set:
        """Task IDs this task builds on: dependencies, direct children, and borrowed tasks."""
        task = self.task_graph.tasks.get(task_id)
        deps = set(self._context_dependencies(task))
        borrowed = set(self.borrowed_tasks.get(task_id, []) or ())
        children = {
            tid for tid, t in self.task_graph.tasks.items()
            if getattr(t, "parent_task_id", None) == task_id
        }
        ids = (deps | borrowed | children)
        ids.discard(task_id)
        return ids

    def _grounding_for(self, ref: Optional[str]) -> str:
        """What a task's result was allowed to draw on: the project goal, the
        task's own description and requirements, prerequisites, direct children,
        and borrowed reused tasks."""
        parts = []
        if self.spec:
            parts += [str(self.spec.get("raw_text") or ""), str(self.spec.get("goal") or "")]
        task = self.task_graph.tasks.get(ref) if ref else None
        if task is None and ref:
            agent = self.colony.get_agent(ref)
            task = self.task_graph.tasks.get(getattr(agent, "task_id", None)) if agent else None
        if task is not None:
            parts.append(str(task.description or ""))
            parts += [str(r) for r in (task.requirements or [])]
            for dep in self._supporting_completed_tasks(task.task_id):
                parts.append(str(dep.result))
        return "\n".join(parts)

    def _context_dependencies(self, task: Optional[TaskNode]) -> list:
        """The prerequisites whose results a task is shown: its own, then the
        ones each task above it was given (D-19). A subtask used to lose what
        its parent had been told to use."""
        out, seen = [], set()
        while task is not None and task.task_id not in seen:
            seen.add(task.task_id)
            out += [d for d in (task.dependencies or []) if d not in out]
            task = self.task_graph.tasks.get(task.parent_task_id)
        return out

    def _build_dependency_context(self, dependencies: Optional[list]) -> str:
        if not dependencies:
            return ""
        lines = []
        failed = []
        for dep_id in dependencies:
            dep_task = self.task_graph.tasks.get(dep_id)
            if dep_task is None:
                continue
            if dep_task.status == 3:
                # Abandoned: its result is a rejected guess. The value is left
                # out, because anything shown here gets copied.
                failed.append(f'- "{dep_task.description}"')
                self.colony.record_verdict("dependency_failed_withheld")
                continue
            dep_result = dep_task.result
            if dep_result is None:
                dep_result = self.colony.results.get(dep_id)
            if dep_result is None:
                continue
            # Scrubbed before the cap, so a degenerate tail cannot fill the
            # characters a sibling actually sees.
            snippet = self._scrub_result(
                str(dep_result).strip(), "dependency_injection", task_id=dep_id
            )
            if len(snippet) > self.CHILD_EXCERPT_CHARS:
                snippet = snippet[:self.CHILD_EXCERPT_CHARS] + "..."
            lines.append(f'- From completed step "{dep_task.description}": {snippet}')
        context = ""
        if lines:
            context = (
                "Shared state from completed prerequisite steps -- USE THESE "
                "EXACT VALUES, do not re-derive or invent your own numbers for "
                "anything already computed here:\n" + "\n".join(lines) + "\n"
            )
        if failed:
            context += (
                "These earlier steps FAILED and have no accepted result. If your "
                "task needs one of their values, work it out yourself from the "
                "request:\n" + "\n".join(failed) + "\n"
            )
        return context

    def _spawn_child_task(self, description: str, role: str, parent_id: Optional[str],
                           dependencies: Optional[list] = None, task_id: Optional[str] = None,
                           label: Optional[str] = None):
        if task_id is None:
            task_id = self._generate_task_id()
        full_requirements = self.spec.get("requirement", []) if self.spec else []

        if role == "decomposer":
            requirements = full_requirements
        else:
            requirements = self._filter_requirements_for_task(description, full_requirements)

        # PATCH 8. The filter/guard band, closed. _filter_requirements_for_task
        # compares a task against each requirement individually;
        # _has_no_requirement_overlap (the derived-subtask guard) compares it
        # against the UNION of requirements, goal, raw_text and parent task.
        # The guard's corpus is a strict superset, so a task can be stripped
        # to zero requirements by the filter and still sail past the guard on
        # a word it shares with the goal -- which is exactly where run 4's
        # drift lived. A task landing there now carries the goal text as a
        # referent so it is not left with no project-level anchor anywhere.
        # Background only: it is NOT appended to `requirements`, so nothing
        # asks this agent to satisfy the project, and the inverted-fallback
        # bug the filter exists to prevent stays fixed.
        goal_referent = None
        if role != "decomposer" and not requirements:
            goal_referent = (self.spec.get("goal") or self.spec.get("raw_text")) if self.spec else None
            if goal_referent:
                goal_referent = self._goal_line(goal_referent)
                self.colony.record_verdict("goal_referent_attached")

        parent_node = self.colony.get_agent(parent_id) if parent_id else None
        child_node = TaskNode(
            goal_referent=goal_referent,
            task_id=task_id,
            description=description,
            dependencies=dependencies or [],
            required_role=role,
            requirements=requirements,
            # The spawning agent's TASK, fixed here. parent_id is an agent id:
            # that agent can be retired and its children handed to its own
            # parent (ColonyState.unregister_agent). The task it was working
            # on does not change.
            parent_task_id=getattr(parent_node, "task_id", None),
            label=self._short_label(label),
        )
        # N2b: embed this task's own description once, at spawn time, so
        # judge.decide's tier-2 check has a target that actually matches
        # what this task's agent was asked to do -- not the colony's overall
        # goal, which is what every child was being scored against before.
        # PATCH 12: when this task came through a SPAWN batch the goal-drift
        # gate has already encoded it. Popped rather than read, so the cache
        # cannot grow across a run; anything the gate never saw (the
        # bootstrap root, an overflow drain re-entering here) still falls
        # through to encoding it now.
        if task_id in self._gate_description_embeddings:
            child_node.description_embedding = self._gate_description_embeddings.pop(task_id)
        elif self.embed_model is not None:
            child_node.description_embedding = self._embed_description(description)

        self._measure_spawn_drift(child_node, parent_task_id=child_node.parent_task_id)
        self._flag_software_shaped_task(child_node)
        self._flag_artifact_shaped_task(child_node.task_id, child_node.description)
        self._flag_unsupplied_figures(child_node.task_id, child_node.description)
        self.task_graph.add_task(child_node)

        if self.spawn_agent(role=role, task_id=task_id, parent_id=parent_id,
                            ghost_context=self._child_ghost_context(self._context_dependencies(child_node))) is None:
            self._close_unstartable_child(task_id, parent_id)

    # PATCH 62. At most this many figures go into one critique prompt.
    MAX_UNGROUNDED_FIGURES = 8

    def _supporting_completed_tasks(self, task_id: Optional[str]) -> list:
        """Completed supporting tasks (dependencies, children, borrowed) for `task_id`."""
        support = self._supporting_task_ids(task_id) if task_id else set()
        out = []
        for tid in sorted(support):
            t = self.task_graph.tasks.get(tid)
            if t is not None and getattr(t, "status", None) == 2 and getattr(t, "result", None) is not None:
                out.append(t)
        return out

    def _built_on_results(self, task_id, excerpt=600, output=None):
        """The accepted results a task builds on -- its dependencies, its
        own children, and borrowed reused tasks. J-4: given the `output`, not
        the one it only repeats: seeing its own claim a second time, the judge
        took it for proof."""
        out = []
        for t in self._supporting_completed_tasks(task_id):
            if output is not None and self._only_repeats(output, t.result):
                continue
            text = " ".join(str(t.result).split())
            out.append(f"{t.description}: {text[:excerpt]}{'...' if len(text) > excerpt else ''}")
        return out

    _REPEAT_STOP_WORDS = frozenset({"answer", "the", "is", "an"})
    _REPEAT_NEG_RE = re.compile(
        r"\b(?:not|no|never|none|neither|cannot|without)\b|\b\w+n['’]t\b",
        re.IGNORECASE,
    )

    @classmethod
    def _repeat_tokens(cls, text):
        raw = str(text or "")
        # Drop English indefinite article lowercase "a" before a word, but keep
        # choice letter "A" (or a trailing bare "a" as in "ANSWER: a").
        cleaned = re.sub(r"\ba(?=\s+[a-z])", " ", raw)
        return set(re.findall(r"\w+", cleaned.lower())) - cls._REPEAT_STOP_WORDS

    def _only_repeats(self, output, earlier):
        """J-4. True when `output` claims nothing `earlier` does not: every figure
        the request does not give is there or, without such figures, nearly every word."""
        given = set(figure_values((self.spec or {}).get("raw_text") or ""))
        own = set(figure_values(str(output))) - given
        if own:
            return own <= set(figure_values(str(earlier)))
        out_s, ear_s = str(output or ""), str(earlier or "")
        if bool(self._REPEAT_NEG_RE.search(out_s)) != bool(self._REPEAT_NEG_RE.search(ear_s)):
            return False
        words, before = self._repeat_tokens(out_s), self._repeat_tokens(ear_s)
        return bool(words) and len(words & before) >= 0.8 * len(words)

    def _self_proved_figures(self, result, task_id):
        """J-4. Figures given in the request/task or proven directly from them by
        the REPORT's own verified arithmetic equations (including multi-op steps)."""
        req = (self.spec or {}).get("raw_text") or ""
        task = self.task_graph.tasks.get(task_id)
        proved = set(figure_values(req)) | set(figure_values(str(getattr(task, "description", "") or "")))
        claims = self._arith_claims(result)
        for _ in range(3):
            added = False
            for claim in claims:
                val = float(claim[1])
                if val in proved:
                    continue
                if self._claim_right(claim) is not None and set(claim[2]) <= proved:
                    proved.add(val)
                    added = True
            if not added:
                break
        return proved

    def _given_text_for_literals(self, task_id):
        """PATCH 81. Text whose figures an agent may type into code as inputs:
        the full request, the goal, the task's description, and the accepted
        results it builds on (the source _ungrounded_figures uses)."""
        spec = self.spec or {}
        task = self.task_graph.tasks.get(task_id)
        parts = [str(spec.get("raw_text") or ""), str(spec.get("goal") or ""),
                 str(getattr(task, "description", "") or "")]
        parts += [str(t.result) for t in self._supporting_completed_tasks(task_id)]
        return chr(10).join(p for p in parts if p)

    def _ungrounded_figures(self, result, task_id, estimates_out=None, tool_output=None,
                            earlier=True):
        """PATCH 62. Figures `result` states that are neither in the request,
        the task's own description or an accepted result, nor simple
        arithmetic on theirs. earlier=False: an accepted result is no source (J-4)."""
        spec = self.spec or {}
        request = spec.get("raw_text") or ""
        if not request or not spec.get("supplies_data"):
            return []
        task = self.task_graph.tasks.get(task_id)
        parts = [request, str(getattr(task, "description", "") or "")]
        if earlier:
            parts += [str(t.result) for t in self._supporting_completed_tasks(task_id)]
        if tool_output and serving.is_v2():
            parts.append(str(tool_output))
        try:
            from text_utils import (classify_figures, FIGURE_DERIVABLE, FIGURE_NEITHER,
                                    _one_op_match, compact_figure, hedged_figure_values,
                                    request_figure_labels)
            source = chr(10).join(parts)
            first = classify_figures(source, str(result))
            passed = {e["value"] for e in first if e["class"] != FIGURE_NEITHER}
            chained = {}
            for _ in range(2):
                steps = " ".join(e["written"] for e in first if e["value"] in passed)
                newly = [e for e in classify_figures(source + chr(10) + steps, str(result))
                         if e["class"] == FIGURE_DERIVABLE and e["value"] not in passed]
                if not newly:
                    break
                for e in newly:
                    passed.add(e["value"])
                    chained[e["value"]] = e["detail"]
            small = {e["value"] for e in first
                     if float(e["value"]).is_integer() and abs(float(e["value"])) <= 10}
            moved, built = set(), []
            hedged = (hedged_figure_values(str(result))
                      if estimates_out is not None else set())
            if hedged:
                pool = {x for x in (set(figure_values(source)) | passed | small) if x not in (0, 1)}
                est = []
                for e in first:
                    v = e["value"]
                    if v in passed | small:
                        continue
                    est_pairs = (
                        [(a, b) for a in pool for b in pool if a != b and (a in moved or b in moved)]
                        + [(a, a) for a in moved]
                    )
                    hit = _one_op_match(v, est_pairs)
                    if hit is not None:
                        built.append(f"{compact_figure(v)} = {compact_figure(hit[0])} "
                                     f"{hit[1]} {compact_figure(hit[2])}")
                        if v not in (0, 1):
                            pool.add(v)
                        moved.add(v)
                        continue
                    if v in hedged:
                        if len(est) < self.MAX_UNGROUNDED_FIGURES:
                            est.append(e)
                        if v not in (0, 1):
                            pool.add(v)
                        moved.add(v)
                        continue
                labels = request_figure_labels(str(result))
                estimates_out.extend(labels.get(e["value"], e["written"]) for e in est)
            # Loose figures before `built`, so the cap never hides an invented one.
            found = [d for v, d in chained.items() if v not in small] + [
                e["written"] for e in first if e["value"] not in passed | small | moved] + built
        except Exception:
            if estimates_out is not None:
                del estimates_out[:]
            return None  # PATCH 67: no check ran -- not the same as "all clear"
        return found[:self.MAX_UNGROUNDED_FIGURES]

    def _labelled_derivations(self, labels, result):
        """PATCH 71. Each equation `result` itself writes whose arithmetic is
        right at the decimals written (J-9), operands labelled from the request's own wording (`labels`,
        request_figure_labels or request_all_figure_labels): "45 x 900 = 40,500" ->
        "40,500 = 45 [students] x 900 [rupees per person]". When a figure has
        multiple distinct meanings in the request (e.g. '4 villages' and '4 doctors'),
        all meanings are shown ('4 [villages / doctors]') so one meaning never
        mislabels another."""
        from text_utils import _format_figure

        def _suffix(entry):
            parts = str(entry or "").split(" ", 1)
            if len(parts) == 2 and parts[1].strip():
                return parts[1].strip()
            if "-" in parts[0]:
                return parts[0].split("-", 1)[1].strip()
            return ""

        def show(token):
            value = float(token.replace(",", ""))
            raw_lbl = labels.get(value)
            if not raw_lbl:
                return _format_figure(value)
            entries = raw_lbl if isinstance(raw_lbl, (list, tuple)) else [raw_lbl]
            # Avoid attaching a percentage mention ("10% extra buffer") to a
            # non-percentage integer operand ("10") when non-percentage labels exist.
            non_pct = [e for e in entries if not str(e).split(" ", 1)[0].endswith("%")]
            if non_pct:
                entries = non_pct
            meanings = []
            for entry in entries:
                s = _suffix(entry)
                if s and s.lower() not in {m.lower() for m in meanings}:
                    meanings.append(s)
            if not meanings:
                return _format_figure(value)
            return f"{_format_figure(value)} [{' / '.join(meanings[:3])}]"

        out = []
        for claim in self._arith_claims(result):
            lhs, claimed, _, _, percent = claim
            exact = self._claim_right(claim)
            if exact is None or self._claim_false(claim) is not None:
                continue
            unit = "%" if percent else ""
            rounded = ("" if abs(claimed - exact) <= 1e-12 + 1e-9 * abs(exact)
                       else f" (rounded from {self._show_value(exact)}{unit})")
            parts = re.findall(r"\d[\d,]*(?:\.\d+)?|[x×*/+\-()]", lhs)
            shown = " ".join(show(p) if p[0].isdigit() else ("x" if p in "x×*" else p)
                             for p in parts)
            out.append(f"{_format_figure(claimed)}{unit} = {shown}{rounded}")
        return out

    _TOTAL_SUM_HINT_RE = re.compile(
        r"\b(?:total|combined|overall|altogether|sum|grand\s+total)\b", re.IGNORECASE
    )
    _ALT_OPTION_HINT_RE = re.compile(
        r"\b(?:vs\.?|versus|instead\s+of|rather\s+than|compared\s+(?:to|with)|"
        r"cheaper\s+than|more\s+expensive|alternative|rejected|discarded|option)\b",
        re.IGNORECASE,
    )
    _MONEY_UNIT_RE = re.compile(
        r"(?:\b(?:rupees?|rs\.?|inr|dollars?|usd|eur|euros?|gbp|pounds?|"
        r"cost|costs|pay|allowance|allowances|fee|fees|budget|price|rent|"
        r"expense|expenses|revenue|profit|balance)\b|[$€£₹])",
        re.IGNORECASE,
    )
    _NON_MONEY_UNIT_RE = re.compile(
        r"\b(?:hours?|hrs?|minutes?|mins?|days?|shifts?|residents?|patients?|"
        r"students?|teachers?|nurses?|doctors?|doses?|loaves?|plots?|vans?|"
        r"trucks?|km|meters?|kg|liters?)\b",
        re.IGNORECASE,
    )

    def _omitted_subtotal_note(self, result: str) -> str:
        """Flag when a REPORT computes an intermediate multiplication subtotal
        (e.g. doctor pay = 4 * 5 * 2,500 = 50,000) and then writes a total sum
        (e.g. 84,000 + 316,800 + 75,000 = 475,800) that drops that subtotal."""
        from text_utils import _format_figure

        text = str(result or "")
        sentences = split_sentences(text) or [text]
        computed = []      # (claimed_val, operands_set, lhs, is_sum, sent_idx, sent)
        for s_idx, sent in enumerate(sentences):
            for claim in self._arith_claims(sent):
                lhs, claimed, operands, _, percent = claim
                if percent or self._claim_right(claim) is None or self._claim_false(claim) is not None:
                    continue
                is_pure_sum = ("+" in lhs and not any(op in lhs for op in ("-", "*", "/", "x", "X", "×"))
                               and len(operands) >= 2)
                computed.append((float(claimed), {float(x) for x in operands}, lhs, is_pure_sum, s_idx, sent))
        if len(computed) < 2:
            return ""
        # Check each total-labelled pure sum against earlier computed subtotals.
        for idx, (tot_val, addends, tot_lhs, is_sum, tot_s_idx, tot_sent) in enumerate(computed):
            if not is_sum or not self._TOTAL_SUM_HINT_RE.search(tot_sent):
                continue
            tot_is_money = bool(self._MONEY_UNIT_RE.search(tot_sent))
            # Values already absorbed into the sum (directly or through intermediate chains).
            consumed = set(addends) | {tot_val}
            for _ in range(len(computed)):
                changed = False
                for c_val, c_ops, _, _, _, _ in computed[:idx]:
                    if c_val in consumed:
                        before = len(consumed)
                        consumed |= c_ops
                        if len(consumed) > before:
                            changed = True
                if not changed:
                    break
            missing = []
            for c_val, _, c_lhs, c_is_sum, _, c_sent in computed[:idx]:
                if c_is_sum or c_val <= 10 or c_val in consumed:
                    continue
                # Only flag multiplication subtotals (qty * unit_cost = subtotal),
                # never quotients/rates (e.g. 1600 / 5 = 320 hours).
                if "/" in c_lhs or not any(op in c_lhs for op in ("*", "x", "X", "×")):
                    continue
                if self._ALT_OPTION_HINT_RE.search(c_sent):
                    continue
                if tot_is_money and not self._MONEY_UNIT_RE.search(c_sent) and self._NON_MONEY_UNIT_RE.search(c_sent):
                    continue
                if c_val not in missing:
                    missing.append(c_val)
            if missing:
                shown = ", ".join(_format_figure(v) for v in missing[:3])
                return (f"Subtotal check: the OUTPUT computed {shown} earlier "
                        f"but did not include it in the total {tot_lhs} = "
                        f"{_format_figure(tot_val)}; verify whether a required "
                        f"item was omitted from the total.")
        return ""

    def _project_goal_text(self) -> Optional[str]:
        """PATCH 8. The goal as one short line: what the tier-3 prompt shows when there
        is no request text (J-16). Deduped and capped the same way
        _child_ghost_context caps it, so a phaser goal that looped on itself
        cannot inflate every critique prompt for the rest of the run."""
        if not self.spec:
            return None
        goal_text = self.spec.get("goal") or self.spec.get("raw_text")
        if not goal_text:
            return None
        return self._goal_line(goal_text)

    # PATCH 40. The cap on the goal line every agent's ghost context and the
    # judge's project_goal carry. 300 was set for one-sentence phaser goals;
    # PATCH 40 falls back to the user's request text more often, and a
    # request-sized goal has to fit whole.
    GOAL_LINE_MAX_CHARS = 600

    def _goal_line(self, goal_text) -> str:
        """The goal for a prompt line: repeated sentences collapsed (what the
        cap was guarding against -- a phaser goal looping on itself), then
        capped at GOAL_LINE_MAX_CHARS. When whole-sentence capping would
        keep under half the budget -- a short opening sentence followed by
        one long sentence holding every ask, which _join_within_budget drops
        whole -- it is cut at a word boundary instead, so the asks survive."""
        text = str(goal_text)
        cap = self.GOAL_LINE_MAX_CHARS
        deduped = _dedupe_repeated_sentences(text, max_chars=len(text) + 1)
        if len(deduped) <= cap:
            return deduped
        capped = _dedupe_repeated_sentences(text, max_chars=cap)
        # Within budget and keeping at least half of it: whole sentences.
        # Over budget means one first sentence longer than the cap, which
        # _join_within_budget keeps whole; cut that at a word too.
        if cap // 2 <= len(capped) <= cap + len("..."):
            return capped
        return deduped[:cap].rsplit(" ", 1)[0].rstrip(",;:") + "..."

    def _print_clause_reference_comparison(self, samples) -> None:
        """PATCH 17 ledger section. Whole-goal and max-over-clauses scored on
        the same subtasks, side by side: who sets each ceiling, and who falls
        under GOAL_DRIFT_GATE_FRACTION of each. Measure-only -- the gate
        still reads goal_drift, and is itself measure-only."""
        both = [s for s in samples
                if s.get("goal_drift") is not None and s.get("clause_drift") is not None]
        print(f"    PATCH 17 -- whole goal vs max over "
              f"{len(self.goal_clause_embeddings)} clause(s), measure-only:")
        for i, text in enumerate(self.goal_clause_texts, 1):
            print(f"      c{i}: {text}")
        if not both:
            print("      (no subtask has both scores -- clause vectors missing?)")
            return

        def _short(s):
            d = " ".join(str(s["description"] or "").split())
            return d[:52] + "..." if len(d) > 55 else d

        below = {}
        for key, label in (("goal_drift", "whole-goal"), ("clause_drift", "max-clause")):
            ceiling = max(both, key=lambda s: s[key])
            threshold = GOAL_DRIFT_GATE_FRACTION * ceiling[key]
            below[key] = {s["task_id"] for s in both if s[key] < threshold}
            print(f"      {label}: ceiling {ceiling[key]:.3f} set by "
                  f"{ceiling['task_id']} ({_short(ceiling)}); "
                  f"{len(below[key])} of {len(both)} under "
                  f"{GOAL_DRIFT_GATE_FRACTION:g} x max = {threshold:.3f}")
        print("      lowest 8 by max-clause (* = under that reference's threshold):")
        for s in sorted(both, key=lambda s: s["clause_drift"])[:8]:
            w = "*" if s["task_id"] in below["goal_drift"] else " "
            c = "*" if s["task_id"] in below["clause_drift"] else " "
            print(f"        goal={s['goal_drift']:.3f}{w} "
                  f"clause={s['clause_drift']:.3f}{c}(c{s['clause_index']})  "
                  f"{s['task_id']}  {_short(s)}")

    def _clause_drift(self, embedding):
        """PATCH 17 (measure-only). This embedding's cosine to the goal
        clause it is CLOSEST to, and that clause's 1-based index, as
        (score, index) -- or (None, None) when no clause is measurable.

        Why max over clauses: the goal is a conjunction and its embedding
        sits in the average of its clauses, so a subtask serving exactly one
        clause scores low against the whole goal by construction, while the
        run's ceiling is set by whichever subtask straddles two (run 6:
        0.658, run 7: 0.793). See goal_clauses in text_utils.
        """
        best, best_i = None, None
        for i, clause_vec in enumerate(self.goal_clause_embeddings):
            score = _cosine(embedding, clause_vec)
            if score is not None and (best is None or score > best):
                best, best_i = score, i + 1
        return best, best_i

    def _measure_spawn_drift(self, child_node: TaskNode, parent_task_id: Optional[str]):
        """
        PATCH 7. Score every spawned subtask against the colony goal and
        against its own parent task, store both on the TaskNode, and log them
        unconditionally.

        Runs on tasks that are ALREADY going to exist. PATCH 12's gate acts
        earlier, on the prepared SPAWN batch, so anything reaching here was
        kept -- and the gate records its own dropped subtasks straight into
        goal_drift_samples so the distribution below stays complete.
        parent_drift remains measure-only and nothing is gated on it: run 5
        showed it both misses the gradual cases and false-alarms on good ones
        (see _screen_goal_drift_batch). The point of the distribution is
        unchanged: run 4's ISBN subtree walked from "Count total number of distinct books available"
        to "Remove duplicate entries where titles and authors exactly match
        case-insensitively" one plausible hop at a time, and until there are
        real numbers for both kinds of distance there is no defensible place
        to put a threshold.

        The two are different questions and are reported separately:
          goal_drift   -- CUMULATIVE. How far from the project this task sits,
                          however many hops it took to get there.
          parent_drift -- PER-HOP. How far this one SPAWN moved.
        If per-hop stays high while goal drift decays, no single decomposer
        did anything obviously wrong and only the sum is bad -- which is a
        different fix (a cumulative budget) from one bad hop (a spawn gate).

        Both vectors already existed and were never multiplied: goal_vector
        is computed at problem_phaser.py:332 and read only by the phaser's own
        budget multiplier, and description_embedding has been set at spawn
        since the N2b fix purely as a tier-2 target.
        """
        goal_drift = _cosine(child_node.description_embedding, self.colony.goal_embedding)
        parent_task = self.task_graph.tasks.get(parent_task_id) if parent_task_id else None
        parent_drift = _cosine(
            child_node.description_embedding,
            getattr(parent_task, "description_embedding", None),
        )
        clause_drift, clause_index = self._clause_drift(child_node.description_embedding)
        child_node.goal_drift = goal_drift
        child_node.parent_drift = parent_drift
        self.goal_drift_samples.append({
            "task_id": child_node.task_id,
            "description": child_node.description,
            "goal_drift": goal_drift,
            "parent_drift": parent_drift,
            "clause_drift": clause_drift,
            "clause_index": clause_index,
            "gated": child_node.task_id in self._gate_would_drop,
        })

        # Why a number is missing matters as much as the number. A zero-norm
        # goal vector means the phaser fell back (problem_phaser.py:601/:636)
        # and EVERY drift figure this run is absent for the same reason; a
        # missing parent embedding is routine on a root child, which has no
        # embedded parent description.
        if goal_drift is None:
            self.colony.record_verdict("spawn_drift_goal_unmeasurable")
        if parent_drift is None:
            self.colony.record_verdict("spawn_drift_parent_unmeasurable")

        def _fmt(value):
            return f"{value:.3f}" if value is not None else "n/a"

        kept = ("kept, GATE WOULD HAVE DROPPED"
                if child_node.task_id in self._gate_would_drop else "kept")
        clause = (f"{_fmt(clause_drift)}(c{clause_index})"
                  if clause_index is not None else "n/a")
        print(f"  [spawn-drift] {child_node.task_id} goal={_fmt(goal_drift)} "
              f"clause={clause} parent={_fmt(parent_drift)} ({kept}): "
              f"{str(child_node.description)[:70]!r}")

    def _flag_software_shaped_task(self, child_node: TaskNode):
        """
        PATCH 10 (measure-only). Ask the software-request question of a
        SUBTASK, not just of the user's original request.

        _SOFTWARE_REQUEST_RE already lists "database", "script", "sql",
        "dataset", "regex", "json" and "csv", but asks_for_software runs it on
        spec["raw_text"] alone, to decide whether the framing guard is on at
        all. Nothing asked it of a subtask, so run 4 spawned "Query the
        catalog database to extract records" and "Write a script that
        processes raw input rows" untouched -- and the first became the single
        most expensive task of the run at 85/108, then promoted.

        This is a different question from the two checks that already run on a
        subtask. software_artifact_reason asks "is this text written as code"
        (syntax); plain_register asks "does this text use a code-coded word"
        (vocabulary, and it rewords rather than judges). This asks "is this
        task ASKING for software" (substance) -- the question the scan found
        nothing was asking.

        Counted and logged only. No reject, no reword, no respawn: the whole
        point of this round is to find out how many subtasks it would fire on
        before it is allowed to cost anything.
        """
        if not self._software_framing_guard_active:
            return
        hits = software_request_words(child_node.description)
        if not hits:
            return
        self.colony.record_verdict("software_shaped_task_detected")
        print(f"  [software-shaped task] {child_node.task_id} asks for software "
              f"{hits} on a project that never did (measure-only, not blocked): "
              f"{str(child_node.description)[:70]!r}")

    def _task_depth(self, task_id: Optional[str]) -> int:
        """How many SPAWNs separate `task_id` from the root task in the task
        graph (root = 0), following parent_task_id. 0 for an unknown task.
        Bounded walk, so a malformed cycle cannot hang a spawn."""
        depth, seen = 0, set()
        task = self.task_graph.tasks.get(task_id) if task_id else None
        while task is not None and task.parent_task_id and task.task_id not in seen:
            seen.add(task.task_id)
            depth += 1
            task = self.task_graph.tasks.get(task.parent_task_id)
        return depth

    def _child_ghost_context(self, dependencies: Optional[list]) -> Optional[str]:
        """A child's starting ghost context: the project goal as background,
        plus whatever its prerequisites have produced so far."""
        goal_text = (self.spec.get("goal") or self.spec.get("raw_text")) if self.spec else None
        if goal_text:
            goal_text = self._goal_line(goal_text)
        goal_line = (
            f"[Project goal -- for background only, NOT your task's scope: "
            f"your own task and constraints above are the ONLY things you "
            f"need to satisfy] {goal_text}\n"
        ) if goal_text else ""
        dep_context = self._build_dependency_context(dependencies)
        return (goal_line + dep_context) or None

    def _thread_results_to_unblocked_dependents(self, task_node: Optional[TaskNode]):
        """Hand a closed task's result to the dependents it just unblocked.

        A dependent's context is built when it is spawned, which for a
        sibling in the same SPAWN batch (the sequential default makes every
        child after the first one) is BEFORE its prerequisite has a result.
        Its agent then waits at status 0 and starts at status 1 with the
        "Shared state" block that was empty when it was built. The block has
        to be rebuilt when the prerequisite closes, and this is where the
        prerequisite's result actually reaches the sibling's prompt.
        _build_dependency_context scrubs and caps it here.

        Called after the result is stored, from every path that closes a
        task and releases its dependents: promotion, abandonment and a
        success-cache hit. Only a dependent whose LAST prerequisite this
        was (in_degree 0) and whose agent has not ticked yet is touched, so
        a running agent's prompt never changes under it.
        """
        if task_node is None:
            return
        for dependent_id in task_node.dependents:
            dep_task = self.task_graph.tasks.get(dependent_id)
            if dep_task is None or dep_task.in_degree != 0 or dep_task.agent_id is None:
                continue
            live_agent = self.live_agents.get(dep_task.agent_id)
            if (live_agent is None or getattr(live_agent, "thought_process", "")
                    or getattr(live_agent, "non_terminal_cycles", 0)):
                continue
            context = self._child_ghost_context(self._context_dependencies(dep_task))
            if context and context != getattr(live_agent, "ghost_context", None):
                live_agent.ghost_context = context
                self.colony.record_verdict("dependency_context_threaded")
                print(f"  [dependency-context] {dep_task.agent_id}/{dependent_id} "
                      f"unblocked by {task_node.task_id} -- prerequisite results "
                      f"threaded into its context.")
            if self.memory_pool is not None:
                dep_ids = list(dict.fromkeys(
                    d for d in self._context_dependencies(dep_task)
                    if getattr(self.task_graph.tasks.get(d), "status", None) != 3
                    and self.memory_pool.has(d)
                ))
                if dep_ids:
                    live_agent.latent_pool = self.memory_pool
                    live_agent.pending_latent_task_ids = dep_ids

    def _close_unstartable_child(self, task_id: str, parent_id: Optional[str]):
        """
        spawn_agent refused this child for lack of energy after its TaskNode
        was already in the graph. Left alone, that task sat at pending with
        no agent, so _process_unblocked_tasks (or the watchdog) started it
        later with no parent_id: its result went nowhere, the parent never
        heard back, and anything depending on it stayed blocked. Retrying
        with the right parent would not help either -- energy only goes
        down (the one credit path, consolidation, never fires), so a spawn
        refused now is refused on every later tick.

        So the task is closed on the spot, the same way _abandon_task closes
        one: marked failed with a result saying it never started, its
        dependents released, and the parent notified.
        """
        self.unstarted_tasks.add(task_id)
        task_node = self.task_graph.tasks.get(task_id)
        description = task_node.description if task_node is not None else "<unknown task>"
        result = (
            "[NOT STARTED -- the colony did not have enough energy left to "
            "start an agent for this subtask, so no work was done on it.]"
        )
        print(f"  [spawn] {task_id} (\"{description[:60]}\") could not be started "
              f"for lack of energy -- closing it instead of leaving it pending "
              f"with no parent.")
        if task_node is not None:
            task_node.status = 3
            task_node.result = result
        self.colony.store_result(task_id, result)
        self._release_dependents(task_node)
        self._thread_results_to_unblocked_dependents(task_node)
        if self._is_direct_child_of_parent(task_node, parent_id):
            self._drain_pending_overflow(parent_id)
        self._notify_borrowers(task_id, result)
        if self.memory_pool is not None:
            self.memory_pool.release_children(task_id)
            self.memory_pool.release(task_id)
        if parent_id:
            self.messenger.push_event(
                "parent_notification",
                "orchestrator",
                {"parent_id": parent_id, "child_id": task_id, "task_id": task_id,
                 "result": result}
            )

    def _release_dependents(self, task_node: Optional[TaskNode]):
        """Unblocks the dependents of a task closed as failed using TaskGraph helpers."""
        if task_node is None:
            return
        now = self._now()
        for dependent_id in task_node.dependents:
            dep_task = self.task_graph.tasks.get(dependent_id)
            if dep_task is None:
                continue
            self.task_graph._lower_in_degree(dep_task, 1)
            was_pending = dep_task.status == 0
            self.task_graph._release(dep_task)
            if was_pending and dep_task.status == 1 and dep_task.agent_id:
                ag = self.colony.get_agent(dep_task.agent_id)
                if ag is not None:
                    ag.last_active = now

    def _is_direct_child_of_parent(self, task_node: Optional[TaskNode], parent_id: Optional[str]) -> bool:
        if not parent_id or task_node is None:
            return False
        colony = getattr(self, "colony", None)
        parent_agent = colony.get_agent(parent_id) if colony is not None else None
        if parent_agent is None:
            return False
        parent_task_id = getattr(parent_agent, "task_id", None)
        task_parent_id = getattr(task_node, "parent_task_id", None)
        if parent_task_id is not None and task_parent_id is not None:
            return task_parent_id == parent_task_id
        return True

    def _drain_pending_overflow(self, parent_id: Optional[str]):
        """
        Spawns exactly one queued overflow subtask (if any) for this
        decomposer -- called whenever one of its children genuinely
        completes and frees a fan-out slot. See pending_overflow's
        docstring in __init__ for why this replaces the old
        bundle-into-one-oversized-child approach.

        Draining exactly one per freed slot maintains the same "at most
        `cap` concurrently in-flight children" invariant the batch was
        capped to in the first place, without needing to separately track
        how many of this parent's children are currently live.
        """
        if not parent_id:
            return
        queue = self.pending_overflow.get(parent_id)
        if not queue:
            return
        next_spawn_kwargs = queue.pop(0)
        if not queue:
            del self.pending_overflow[parent_id]
        print(
            f"  [handle_spawn] fan-out slot freed under decomposer "
            f"{parent_id} -- draining next queued subtask "
            f"({len(queue)} still waiting)."
        )
        self._spawn_child_task(**next_spawn_kwargs)

    # How close a spawned subtask's description has to be to one of the
    # prompt's own examples before it is treated as copied rather than
    # written. Deliberately high: this rejects an entire batch, so it has to
    # mean "this is the example text", not "this is on a similar topic".
    _EXEMPLAR_MATCH_CUTOFF = 0.85
    # How much longer than the exemplar a containing description may be and
    # still count as a copy. Some exemplars are short and generic ("Select
    # the base material"), and a real subtask legitimately extends one of
    # those into project vocabulary ("Select the base material for the
    # turbine blade given the 1450C floor") -- that is a decomposition, not
    # a copy, and rejecting it would throw away a valid plan. A copy that
    # merely has a few words of connective tissue bolted on stays well
    # inside this bound; an elaboration that adds real content does not.
    _EXEMPLAR_PADDING_ALLOWANCE = 1.5

    @staticmethod
    def _normalize_for_exemplar_match(text: str) -> str:
        """Casefolded, punctuation-free, whitespace-collapsed view of a task
        description -- so "Pick a color palette for the newsletter template."
        and "pick a colour  palette for the newsletter template" compare as
        the same string modulo the ratio below."""
        return normalize_words(text)

    @classmethod
    def _matching_exemplar(cls, description: str) -> Optional[str]:
        """
        The prompt exemplar this subtask description was copied from, or None.

        The exemplars come from agent_node.EXEMPLAR_SUBTASK_DESCRIPTIONS,
        which is the same tuple the prompt's SPAWN examples are built from --
        that shared constant is the whole point, since a hardcoded copy here
        would silently stop matching the moment someone reworded an example.
        """
        normalized = cls._normalize_for_exemplar_match(description)
        if not normalized:
            return None
        for exemplar in EXEMPLAR_SUBTASK_DESCRIPTIONS:
            exemplar_norm = cls._normalize_for_exemplar_match(exemplar)
            if not exemplar_norm:
                continue
            if normalized == exemplar_norm:
                return exemplar
            # Containment either way: the model routinely emits the example
            # sentence with a few words of its own bolted on either end,
            # which drops the plain ratio below the cutoff while leaving the
            # copied text fully intact. Bounded by the padding allowance
            # above so that genuinely extending a short generic exemplar
            # into this project's vocabulary is not read as copying it.
            if normalized in exemplar_norm:
                return exemplar
            if (exemplar_norm in normalized
                    and len(normalized) <= len(exemplar_norm) * cls._EXEMPLAR_PADDING_ALLOWANCE + 12):
                return exemplar
            if difflib.SequenceMatcher(
                None, normalized, exemplar_norm
            ).ratio() >= cls._EXEMPLAR_MATCH_CUTOFF:
                return exemplar
        return None

    def _has_no_requirement_overlap(self, description: str,
                                    parent_task: Optional[str] = None) -> bool:
        """
        True when this description shares no vocabulary at all -- neither a
        significant word nor a stem -- with anything this project is about:
        its requirements, its goal, the user's own request, or the task of
        the decomposer that spawned it.

        This used to read the requirements list alone. The phaser writes
        those as abstract, domain-free sentences ("The selection process
        requires defined criteria or voting method"), so a subtask worded in
        the goal's own nouns ("Count the votes for each book candidate")
        shared nothing with them and the whole batch was thrown away -- six
        times in one run, on plainly on-topic plans. A copied exemplar (a
        newsletter palette in a turbine colony) shares nothing with the goal
        or the parent task either, so the wider corpus still catches it.

        Inert without requirements, as before: no phaser spec means no
        trustworthy picture of the project to judge a subtask against.
        """
        spec = self.spec or {}
        requirements = spec.get("requirement", [])
        if not requirements:
            return False
        task_words = self._significant_words(description)
        if not task_words:
            return False
        corpus_words = set()
        for text in (*requirements, spec.get("goal"), spec.get("raw_text"), parent_task):
            if isinstance(text, str):
                corpus_words |= self._significant_words(text)
        if task_words & corpus_words:
            return False
        return not (self._stems(task_words) & self._stems(corpus_words))

    @property
    def _software_framing_guard_active(self) -> bool:
        """
        True when the user's own request never asked for software, so a
        subtask or answer shaped like code is the model's reflex rather than
        the job. Read from raw_text only, never the phaser's goal: the goal
        is model output and can itself be where "Generate a script to..."
        came from. No spec (or no raw text) leaves the guard off.
        """
        raw_text = (self.spec or {}).get("raw_text")
        return bool(raw_text) and not asks_for_software(raw_text)

    def _software_framing_reason(self, text) -> Optional[str]:
        """Why this text is a software deliverable in disguise, or None
        (always None when the project really is about software)."""
        if not self._software_framing_guard_active:
            return None
        return software_artifact_reason(text)

    def _plain_subtask_description(self, description: str) -> str:
        """
        A SPAWNed subtask description with code-coded words reworded
        ("Implement the voting logic" -> "Work out the voting rules").

        Reworded rather than rejected: the words are ordinary English and
        the plan behind them is usually fine, but the child reads its task
        text (and its own children inherit it) as a request for code -- the
        suspected path by which one early "implement" spreads through a
        colony. Rejecting would cost a respawn per word.

        Counted whether or not the "reword" lever is on, so a baseline run
        still shows how often subtasks arrive in code-coded wording.
        """
        if not self._software_framing_guard_active or not isinstance(description, str):
            return description
        plain, replaced = plain_register(description)
        if not replaced:
            return description
        self.colony.record_verdict("software_framing_subtask_codeword")
        if "reword" not in self.framing_levers:
            print(f"  [software-framing] subtask uses code-coded wording {replaced} "
                  f"(reword lever off): {description[:80]!r}")
            return description
        print(f"  [software-framing] reworded subtask {replaced}: "
              f"{description[:80]!r} -> {plain[:80]!r}")
        self.colony.record_verdict("software_framing_subtask_reworded")
        return plain

    def _screen_derived_subtask_batch(self, event: Event, descriptions: list,
                                      originals: Optional[list] = None):
        """
        Returns (proceed, dropped): proceed is False if the whole batch was
        rejected and the spawner rerouted to a respawn; otherwise dropped is
        the indices of individual subtasks to leave out.

        `originals` is each description as the model wrote it, before the
        software-framing reword -- checked alongside the reworded text so the
        reword can neither hide a copied exemplar nor cost a subtask the
        overlap it had.

        A subtask that merely shares no vocabulary with the project is
        dropped on its own, and the rest of the batch proceeds: that check
        is a vocabulary heuristic, and one badly worded subtask is not
        evidence the whole plan was copied. Only when EVERY subtask in the
        batch fails it is the batch rejected.

        A near-copy of a prompt exemplar, or a software-shaped subtask on a
        non-software project, still rejects the WHOLE batch, in code rather
        than in the prompt. Three separate rewordings of the
        SPAWN examples have failed to stop a decomposer under load from
        lifting an example's task text straight into its own payload -- the
        colony then spends real agents, real energy and real wall-clock time
        building a newsletter template for a turbine-blade problem, and every
        downstream agent that depends on that subtask dies on the
        contradiction. A batch with one copied subtask is a batch the model
        was pattern-matching rather than decomposing, so the plan is thrown
        away whole and the decomposer is respawned to produce a real one.
        """
        spawner_id = event.from_agent
        spawner = self.colony.get_agent(spawner_id) if spawner_id else None
        # Orchestrator-originated spawns (bootstrap, overflow drains) are
        # ours, not a model's -- nothing to reject and nobody to respawn.
        if spawner is None:
            return True, []
        if originals is None or len(originals) != len(descriptions):
            originals = list(descriptions)

        offending = None
        advice = (
            "The examples in your instructions show "
            "the FORMAT only -- their task text belongs to a different, "
            "made-up project and must never appear in your payload. Every "
            "subtask you spawn must be a piece of THIS project's task, "
            "worded in this project's own vocabulary."
        )
        agent_offending = None
        rejection = ("REJECTED: decomposition copied its subtasks from "
                     "the prompt's worked examples instead of "
                     "decomposing the assigned task.")
        # Software framing. Every code-shaped subtask in the batch is counted
        # BEFORE deciding anything, so the count means the same thing with
        # the "block" lever on (batch rejected at the first one) or off.
        software_hits = []
        for description in descriptions:
            software_reason = self._software_framing_reason(description)
            if software_reason is not None:
                self.colony.record_verdict("software_framing_spawn_detected")
                software_hits.append((description, software_reason))
        if software_hits and "block" not in self.framing_levers:
            for description, software_reason in software_hits:
                print(f"  [software-framing] subtask {software_reason} "
                      f"(block lever off): {description[:80]!r}")
        elif software_hits:
            description, software_reason = software_hits[0]
            offending = (
                f"subtask '{description[:80]}' {software_reason}, but "
                f"this project never asked for software"
            )
            # The spawner's respawn reads fail_reason as ghost context, so
            # it must not quote the file/function names back to it.
            agent_offending = (
                f"a subtask {_without_quoted_example(software_reason)}, but "
                f"this project never asked for software"
            )
            advice = (
                "Word every subtask as the decision, list, plan or "
                "piece of writing it really is, in plain sentences -- "
                "no file names, function names or code."
            )
            rejection = ("REJECTED: decomposition turned a non-software "
                         "task into software subtasks.")
            self.colony.record_verdict("software_framing_spawn_rejected")

        off_topic = []
        parent_task = getattr(spawner, "task", None)
        for i, description in enumerate([] if offending is not None else descriptions):
            original = originals[i]
            exemplar = (self._matching_exemplar(original)
                        or self._matching_exemplar(description))
            if exemplar is not None:
                offending = (
                    f"subtask '{description[:80]}' is a near-copy of the "
                    f"prompt's own worked example '{exemplar}', which is "
                    f"illustration text, not work belonging to this project"
                )
                break
            if self._has_no_requirement_overlap(f"{original} {description}",
                                                parent_task=parent_task):
                off_topic.append(i)

        if offending is None and off_topic and len(off_topic) == len(descriptions):
            offending = (
                f"subtask '{descriptions[off_topic[0]][:80]}' shares no "
                f"vocabulary at all with this project's goal, requirements "
                f"or the task being decomposed -- and neither does any other "
                f"subtask in the batch, which is what a plan copied from an "
                f"example looks like"
            )

        if offending is None:
            return True, off_topic

        print(f"REJECT (derived subtask) on {spawner_id}: {offending} -- "
              f"discarding all {len(descriptions)} subtask(s) in this batch "
              f"and respawning the decomposer.")

        spawner.fail_reason = (
            "Previous attempt was REJECTED and none of its subtasks were "
            f"created: {agent_offending or offending}. {advice}"
        )
        self.messenger.push_event(
            "failure_request",
            spawner_id,
            {
                "task_id": spawner.task_id,
                "role": spawner.role,
                "parent_id": spawner.parent_id,
                "result": rejection,
                # No agent executed anything: handle_failure respawns this
                # without spending one of the task's MAX_TASK_ATTEMPTS.
                "derived_subtask_rejection": True,
            },
        )
        return False, []

    def _drop_off_topic_subtasks(self, parent_id: str, dropped: list) -> None:
        """Tell the decomposer which of its subtasks were left out as sharing
        no vocabulary with the project, so its roll-up says what was not
        covered instead of presenting a partial plan as the whole one.
        Delivered and billed like _tell_parent_about_dropped_subtasks."""
        for _ in dropped:
            self.colony.record_verdict("derived_subtask_dropped")
        names = "; ".join(f'"{d[:80]}"' for d in dropped)
        print(f"  [derived subtask] {parent_id}: dropped {len(dropped)} subtask(s) "
              f"sharing no vocabulary with this project; the rest of the batch "
              f"proceeds: {names}")
        live_parent = self.live_agents.get(parent_id)
        if live_parent is None:
            return
        note = (f"\n[REVIEW] These subtasks were NOT started because they do "
                f"not mention anything from this project: {names}. Your final "
                f"REPORT must say they were not covered.\n")
        live_parent.thought_process += note
        self.colony.debit_energy(parent_id, max(1, len(note) // 100), category="injection")

    # ------------------------------------------------------------------
    # PATCH 12 -- the goal-drift gate
    # ------------------------------------------------------------------

    def _embed_description(self, description: str):
        """This task description as a vector, or None. The one place a
        subtask description is embedded: the gate calls it at batch-screen
        time and caches the result for _spawn_child_task, so a subtask that
        survives the gate is not encoded a second time."""
        if self.embed_model is None:
            return None
        try:
            return self.embed_model.encode(description, convert_to_numpy=True)
        except Exception as e:
            print(f"Warning: failed to embed task description: {e}")
            return None

    def _goal_drift_gate_threshold(self, batch_scores) -> Optional[float]:
        """The cutoff this batch is judged against, or None when the run has
        not seen enough measured goal-cosines to have a meaningful maximum.

        The run's observed max INCLUDES this batch's own scores. A batch that
        is itself the highest-scoring thing the run has produced must not be
        gated against a ceiling it just raised -- computing the max first and
        comparing after is what makes the gate scale-free rather than
        retroactive.
        """
        observed = [s["goal_drift"] for s in self.goal_drift_samples
                    if s.get("goal_drift") is not None]
        observed += [d for d in batch_scores if d is not None]
        if len(observed) < GOAL_DRIFT_GATE_MIN_SAMPLES:
            return None
        ceiling = max(observed)
        if ceiling <= 0.0:
            return None
        return GOAL_DRIFT_GATE_FRACTION * ceiling

    def _screen_goal_drift_batch(self, prepared) -> list:
        """PATCH 12. Score every subtask in a prepared SPAWN batch against the
        colony goal and return the indices of the ones too far from it to
        start. Nothing is embedded twice: the vectors computed here are handed
        to _spawn_child_task through _gate_description_embeddings.

        `prepared` is handle_spawn's list of (sub, description, task_id).

        CUMULATIVE distance only. Run 5 settled the per-hop question: the
        gradual cases are invisible to it (task_2239fb25 sat at goal 0.439
        behind a perfectly ordinary parent hop of 0.638) and it false-alarms
        on fine ones (task_aeab53e4, goal 0.503, arrived on a 0.256 hop and
        was a legitimate piece of the project). parent_drift stays measured
        and reported; nothing is gated on it.

        PER-SUBTASK DROP, never a batch reject. Same shape as the
        derived-subtask guard's off-topic drop, for the same reason: one
        subtask that wandered is not evidence the plan was copied, and the
        siblings around it were fine. The decomposer is told what was left
        out so its roll-up does not present a partial plan as the whole one.

        A batch where EVERY subtask trips is left ALONE and counted. Dropping
        all of them starves the spawner of children, which is the DIE path,
        not a drop -- and a whole batch under the threshold is far more likely
        to mean the ceiling is wrong for this corpus than that a decomposer
        produced nothing usable. That case is the one worth looking at in the
        ledger before acting on it, which is what the counter is for. It also
        means a lone subtask is never gated, since a batch of one is always
        all-or-nothing.
        """
        scores = []
        for _, description, task_id in prepared:
            embedding = self._embed_description(description)
            self._gate_description_embeddings[task_id] = embedding
            scores.append(_cosine(embedding, self.colony.goal_embedding))

        threshold = self._goal_drift_gate_threshold(scores)
        if threshold is None:
            return []

        tripped = [i for i, drift in enumerate(scores)
                   if drift is not None and drift < threshold]
        if not tripped:
            return []
        if len(tripped) == len(prepared):
            self.colony.record_verdict("goal_drift_gate_whole_batch_spared")
            print(f"  [goal-drift gate] every subtask in this batch of "
                  f"{len(prepared)} scores below {threshold:.3f} "
                  f"(={GOAL_DRIFT_GATE_FRACTION:g} x the run's observed max) -- "
                  f"spared and counted rather than dropped, since dropping all "
                  f"of them leaves the decomposer with no children at all.")
            return []

        for i in tripped:
            self.colony.record_verdict("goal_drift_gate_dropped")
            print(f"  [goal-drift gate] "
                  f"{'DROP' if GOAL_DRIFT_GATE_ACTS else 'WOULD DROP'} "
                  f"{prepared[i][2]} "
                  f"goal={scores[i]:.3f} < {threshold:.3f} "
                  f"(={GOAL_DRIFT_GATE_FRACTION:g} x observed max): "
                  f"{str(prepared[i][1])[:70]!r}")
            # The distribution is the ledger's, gated or not. A dropped
            # subtask never reaches _measure_spawn_drift, so its score is
            # recorded here or nowhere -- and a ledger that silently omits
            # exactly the tasks the gate acted on is a ledger that cannot be
            # used to check whether the threshold was right. parent_drift is
            # None rather than measured: the gate does not read it, and
            # computing it would mean resolving a parent task for a node that
            # is never going to exist.
            if GOAL_DRIFT_GATE_ACTS:
                self._flag_artifact_shaped_task(
                    prepared[i][2], prepared[i][1],
                    drift_dropped=True)
                clause_drift, clause_index = self._clause_drift(
                    self._gate_description_embeddings.get(prepared[i][2]))
                self.goal_drift_samples.append({
                    "task_id": prepared[i][2],
                    "description": prepared[i][1],
                    "goal_drift": scores[i],
                    "parent_drift": None,
                    "clause_drift": clause_drift,
                    "clause_index": clause_index,
                    "gated": True,
                })
            else:
                # Measure-only: this subtask IS going to spawn, so
                # _measure_spawn_drift will file its ledger entry in a
                # moment -- with a real parent_drift, which this path
                # cannot compute. Appending here too would double-count it
                # and break the run's own n. The task_id is remembered
                # instead, and _measure_spawn_drift marks that entry
                # "gated", so the ledger still shows exactly which subtasks
                # the gate would have refused.
                self._gate_would_drop.add(prepared[i][2])
        if not GOAL_DRIFT_GATE_ACTS:
            print(f"  [goal-drift gate] measure-only "
                  f"(GOAL_DRIFT_GATE_ACTS=False): {len(tripped)} subtask(s) "
                  f"scored below threshold and were started anyway.")
            return []
        return tripped

    def _drop_drifted_subtasks(self, parent_id: str, dropped: list) -> None:
        """Tell the decomposer which of its subtasks were left out as too far
        from the project goal. Delivered and billed like
        _drop_off_topic_subtasks, whose wording this deliberately does not
        reuse: "shares no vocabulary with this project" and "is too far from
        what this project is for" are different findings, and a decomposer
        handed the wrong one rewrites the wrong thing."""
        names = "; ".join(f'"{d[:80]}"' for d in dropped)
        print(f"  [goal-drift gate] {parent_id}: dropped {len(dropped)} subtask(s) "
              f"too far from the project goal; the rest of the batch proceeds: "
              f"{names}")
        live_parent = self.live_agents.get(parent_id)
        if live_parent is None:
            return
        note = (f"\n[REVIEW] These subtasks were NOT started because they are "
                f"too far from what this project is actually for: {names}. Do "
                f"not re-spawn them or invent deliverables nobody asked for. "
                f"Your final REPORT must say they were not covered.\n")
        live_parent.thought_process += note
        self.colony.debit_energy(parent_id, max(1, len(note) // 100), category="injection")

    # ------------------------------------------------------------------
    # PATCH 15 -- artifact manufacturing (measure-only)
    # ------------------------------------------------------------------

    @property
    def _artifact_guard_active(self) -> bool:
        """True when the user's own request never named a document or
        deliverable, so a subtask asking for one is the model reaching for
        something to produce rather than the job.

        Read from raw_text only, never the phaser's goal -- the same rule and
        the same reason as _software_framing_guard_active: the goal is model
        output and can itself be where "Prepare a summary deck..." came from.
        No spec (or no raw text) leaves the guard off.
        """
        raw_text = (self.spec or {}).get("raw_text")
        return bool(raw_text) and not asks_for_artifact(raw_text)

    def _flag_artifact_shaped_task(self, task_id, description,
                                   drift_dropped: bool = False):
        """
        PATCH 15 (measure-only). Ask the artifact question of a SUBTASK.

        Counted and logged only. Nothing is dropped, reworded or respawned on
        it. PATCH 12's drift gate went live in the same run, and two new gates
        firing at once leaves no way to attribute what changed -- so this one
        watches while that one acts.

        `drift_dropped` records whether PATCH 12 already dropped this subtask,
        which is the number worth reading: the two signals are meant to be
        complementary, and the ledger shows the overlap directly instead of
        making it something to reconstruct from the log by hand. Called from
        the drift gate for the subtasks it drops and from _spawn_child_task
        for everything else, so the two sets are disjoint and nothing is
        counted twice.
        """
        if not self._artifact_guard_active:
            return
        hits = artifact_request_words(description)
        if not hits:
            return
        self.colony.record_verdict("artifact_shaped_task_detected")
        if drift_dropped:
            self.colony.record_verdict("artifact_shaped_task_also_drift_dropped")
        print(f"  [artifact-shaped task] {task_id} asks for {hits} on a project "
              f"that never did (measure-only, not blocked"
              f"{'; already dropped by the drift gate' if drift_dropped else ''}): "
              f"{str(description)[:70]!r}")

    # ------------------------------------------------------------------
    # PATCH 16 -- figures that do not survive a retry (measure-only)
    # ------------------------------------------------------------------

    def _request_text(self):
        """PATCH 29. The user's request as every agent prompt shows it:
        spec["raw_text"] with its whitespace collapsed, or None without a
        spec. Not deduped or capped like the goal referent -- it is the
        person's own words, and the phaser already caps it at 3000 chars."""
        raw_text = (self.spec or {}).get("raw_text")
        if not raw_text or not str(raw_text).strip():
            return None
        return " ".join(str(raw_text).split())

    def _flag_unsupplied_figures(self, task_id, description) -> None:
        """PATCH 22 (measure-only). A subtask description that states a
        figure the user's request does not.

        Run 8's root decomposer spawned "Allocate Rs. 9,600 total annual
        fees" on a request that said Rs. 9,000 -- copied from a phaser
        constraint, and from there into every descendant. Checked against
        raw_text only: the goal and constraints are model output and may be
        the very thing that is wrong. Only when the request supplies data;
        on a data-free problem PATCH 21 counts the answers instead.

        A figure here is not necessarily invented -- "450 per applicant" is
        9000/20 -- so this counts and lists, and does nothing else.
        """
        self.spawned_subtask_count += 1
        spec = self.spec or {}
        if not spec.get("supplies_data"):
            return
        extra, _ = figure_fidelity(spec.get("raw_text", ""), description,
                                   require_all=False)
        if not extra:
            return
        self.colony.record_verdict("subtask_states_unsupplied_figure")
        self.unsupplied_figure_subtasks.append((task_id, extra, description))
        print(f"  [data fidelity] {task_id} states figures the request does "
              f"not: {extra} (measure-only): {str(description)[:80]!r}")

    def _print_fidelity_report(self) -> None:
        """PATCH 22 ledger section: what the phaser did to the user's data,
        and how many spawned subtasks stated figures the user never gave."""
        spec = self.spec or {}
        print(chr(10) + "  PHASER DATA FIDELITY (PATCH 22)")
        goal = spec.get("goal_fidelity")
        if not goal:
            print("    goal : not checked (older spec, or the phaser fell back)")
        else:
            print(f"    goal : {goal['outcome']}  "
                  f"({len(goal['attempts'])} draw(s))")
            for i, attempt in enumerate(goal["attempts"], 1):
                problems = [f"figures not in request {attempt['extra']}" if attempt["extra"] else "",
                            f"request figures missing {attempt['missing']}" if attempt["missing"] else "",
                            f"{len(attempt['uncovered'])} part(s) not covered" if attempt["uncovered"] else "",
                            f"{len(attempt.get('added') or [])} part(s) not in the request (PATCH 40)"
                            if attempt.get("added") else "",
                            "degenerate draw (PATCH 40)" if attempt.get("degenerate") else ""]
                problems = "; ".join(p for p in problems if p) or "ok"
                print(f"      draw {i}: {problems}")
                for ask in attempt["uncovered"]:
                    print(f"        missing part: {ask[:90]!r}")
                for clause in attempt.get("added") or []:
                    print(f"        added part  : {clause[:90]!r}")
        constraints = spec.get("constraint_fidelity")
        if constraints:
            print(f"    constraints : {len(constraints['dropped'])} dropped for "
                  f"figures not in the request or over-long (PATCH 73)"
                  + (" (after one re-extraction)" if constraints["retried"] else ""))
            for item in constraints["dropped"]:
                print(f"      {item['extra']}  {item['constraint'][:80]!r}")
            # PATCH 30. .get: a spec from before the repair has no key.
            repaired = constraints.get("repaired", [])
            print(f"    constraints : {len(repaired)} repaired to the request's figure")
            for item in repaired:
                pairs = ", ".join(f"{a} -> {b}" for a, b in item["repairs"])
                print(f"      [{pairs}]  {item['repaired'][:80]!r}")
            if "extracted" in constraints:
                print(f"    constraints : {constraints['extracted']} extracted, "
                      f"{len(spec.get('requirement') or [])} kept (PATCH 31: the "
                      f"budget multiplier counts the extracted ones)")
        counts = self.request_prompt_counts
        print(f"    agents with the request verbatim in their prompt (PATCH 29) : "
              f"{counts['with_request']} of {counts['agents']}"
              + (f"  (request figures: {spec.get('supplied_figures')})"
                 if spec.get("supplied_figures") else ""))
        if spec.get("supplies_data"):
            hits = self.unsupplied_figure_subtasks
            print(f"    spawned subtasks stating figures the request does not : "
                  f"{len(hits)} of {self.spawned_subtask_count}  (measure-only)")
            for task_id, extra, description in hits:
                print(f"      {task_id}  {extra}  {str(description)[:60]!r}")

    def _promoted_reports_asserting_data(self):
        """PATCH 21 (measure-only). Every promoted REPORT -- root included --
        as (task_id, figures, identifiers), and the total promoted count.
        Read from the task graph at ledger time, so it is the text that was
        actually promoted and threaded onward, not a draft."""
        hits, total = [], 0
        for task_id, task in self.task_graph.tasks.items():
            if getattr(task, "status", None) != 2 or getattr(task, "result", None) is None:
                continue
            total += 1
            text = str(task.result)
            figs = asserted_figures(text)
            ids = asserted_identifiers(text)
            if figs or ids:
                hits.append((task_id, figs, ids))
        return hits, total

    def _print_data_free_report(self) -> None:
        """PATCH 21 ledger rows. Measure-only: nothing is rejected on it.

        When the request supplies no figure and no identifier, every
        specific number or ID in a promoted REPORT came from somewhere other
        than the user. Each hit's own figures are printed because some will
        be DERIVED from words ("more than half" -> 50%) rather than made up,
        and only a reader can tell those apart -- see supplied_data."""
        spec = self.spec or {}
        if "supplies_data" in spec:
            supplies = bool(spec.get("supplies_data"))
            source = "phaser"
        else:
            figs, ids = supplied_data(spec.get("raw_text", ""))
            supplies = bool(figs or ids)
            source = "raw_text, recomputed"
        print(chr(10) + "  DATA-FREE PROBLEM (PATCH 21, measure-only)")
        print(f"    problem supplies data : {'yes' if supplies else 'no'}  ({source})")
        if supplies:
            # PATCH 23 (measure-only). The request supplies data, so each
            # promoted REPORT's figures -- distinct values per REPORT --
            # are sorted into grounded / derivable / near-miss / neither
            # against raw_text. The same set PATCH 21 walks (status 2,
            # result not None, root and roll-ups included). Two passes: the
            # run's near-miss values feed the second one's trace annotation.
            from text_utils import (classify_figures, compact_figure,
                                    FIGURE_GROUNDED, FIGURE_DERIVABLE,
                                    FIGURE_NEAR_MISS, FIGURE_NEITHER)
            request = spec.get("raw_text", "")
            promoted = [(task_id, str(task.result))
                        for task_id, task in self.task_graph.tasks.items()
                        if getattr(task, "status", None) == 2
                        and getattr(task, "result", None) is not None]
            near = sorted({e["value"] for _, text in promoted
                           for e in classify_figures(request, text)
                           if e["class"] == FIGURE_NEAR_MISS})
            classes = (FIGURE_GROUNDED, FIGURE_DERIVABLE, FIGURE_NEAR_MISS,
                       FIGURE_NEITHER)
            counts = {c: 0 for c in classes}
            rows = {c: [] for c in classes}
            distinct = {c: set() for c in classes}
            with_figures = 0
            for task_id, text in promoted:
                entries = classify_figures(request, text, near_misses=near)
                with_figures += bool(entries)
                for e in entries:
                    counts[e["class"]] += 1
                    distinct[e["class"]].add(e["value"])
                    shown = compact_figure(e["value"])
                    if e["class"] == FIGURE_DERIVABLE:
                        rows[e["class"]].append(f"{task_id}  {e['detail']}")
                    elif e["class"] != FIGURE_GROUNDED:
                        rows[e["class"]].append(
                            f"{task_id}  {shown}"
                            + (f"  {e['detail']}" if e["detail"] else ""))
            print(f"    promoted REPORTs with figures : {with_figures} of {len(promoted)}")
            for c in classes:
                label = f"figures {c}".ljust(18)
                note = "   (not counting near-misses)" if c == FIGURE_NEITHER else ""
                print(f"    {label} : {counts[c]}{note}")
                for row in rows[c]:
                    print(f"        {row}")
            print("    run-level distinct values:")
            print("        " + "  ".join(
                f"{c} [{', '.join(compact_figure(v) for v in sorted(distinct[c]))}]"
                for c in classes))
            return
        hits, total = self._promoted_reports_asserting_data()
        print(f"    promoted REPORTs asserting figures or IDs anyway : "
              f"{len(hits)} of {total}")
        for task_id, figs, ids in hits:
            shown = (figs + ids)[:8]
            more = len(figs) + len(ids) - len(shown)
            print(f"      {task_id}  {shown}" + (f" +{more} more" if more > 0 else ""))

    def _print_final_answer_figures(self, final_answer) -> None:
        """PATCH 23 (measure-only). The FINAL ANSWER's figures, classified
        separately from the REPORTs: the text as shipped, after the exit
        guard and the partial banner. Called from terminate() on both exit
        paths -- not from _print_data_free_report, which runs before the
        partial-path synthesis exists. Silent on a data-free problem."""
        spec = self.spec or {}
        if "supplies_data" in spec:
            supplies = bool(spec.get("supplies_data"))
        else:
            figs, ids = supplied_data(spec.get("raw_text", ""))
            supplies = bool(figs or ids)
        if not supplies:
            return
        from text_utils import (classify_figures, compact_figure,
                                FIGURE_GROUNDED, FIGURE_DERIVABLE,
                                FIGURE_NEAR_MISS, FIGURE_NEITHER)
        print(chr(10) + "  FINAL ANSWER figures (PATCH 23):")
        if not isinstance(final_answer, str):
            print("      not a text answer, not classified")
            return
        distinct = {c: set() for c in (FIGURE_GROUNDED, FIGURE_DERIVABLE,
                                       FIGURE_NEAR_MISS, FIGURE_NEITHER)}
        for e in classify_figures(spec.get("raw_text", ""), final_answer):
            distinct[e["class"]].add(e["value"])
        print("      " + "  ".join(
            f"{c} [{', '.join(compact_figure(v) for v in sorted(vals))}]"
            for c, vals in distinct.items()))

    def _check_figure_divergence(self, task_id, agent_id, result):
        """
        PATCH 16 (measure-only). Compare this REPORT's figures against the
        last REPORT recorded for the SAME TASK, and log when almost none of
        them carried over.

        Keyed on the task, not the agent, and run at every REPORT rather than
        only at respawn -- which is what makes it see run 5's case at all.
        agent_ce16fd80 was not respawned between its three contradictory
        tallies for task_91dcc48e; it was WARNed twice by tier 2 and answered
        again as the same agent. A respawn-only check would have watched the
        agent that mattered and missed every comparison it made.

        Reads the UNTRIMMED payload, like the exemplar-echo and
        software-framing checks beside it: the 3-sentence report-trim keeps
        the answer and drops the tail, and run 5 put half of attempt 1's
        figures in the tail.

        Never fails a task, never respawns, never rejects. The point of this
        round is the count.
        """
        if not isinstance(result, str) or not task_id:
            return
        previous = self._task_last_report.get(task_id)
        self._task_last_report[task_id] = (agent_id, result)
        if previous is None:
            return
        divergence = figure_divergence(previous[1], result)
        if divergence is None:
            return
        self.colony.record_verdict("figure_divergence_detected")
        ratio = divergence["ratio"]
        print(f"  [figure divergence] {task_id}: this attempt ({agent_id}) "
              f"shares {divergence['overlap']:.0%} of its figures with the "
              f"previous one ({previous[0]}) -- same task, same inputs "
              f"(measure-only, nothing failed).")
        print(f"      was : {divergence['previous']}")
        print(f"      now : {divergence['current']}")
        print(f"      shared={divergence['shared'] or 'none'}"
              + (f"  largest-figure ratio={ratio:.1f}x" if ratio else ""))

    # ------------------------------------------------------------------
    # PATCH 35. Duplicate subtasks, removed at spawn time.
    # ------------------------------------------------------------------
    def _task_waits_on(self, start_id: str, target_id: str) -> bool:
        """True if open task `start_id` cannot close before `target_id` does:
        a path over open dependencies, open direct children and open
        borrowed tasks. Linking a spawner to such a task would deadlock it
        (the spawner waits on the task, the task waits on the spawner)."""
        seen = set()
        stack = [start_id]
        while stack:
            tid = stack.pop()
            if tid == target_id:
                return True
            if tid in seen:
                continue
            seen.add(tid)
            node = self.task_graph.tasks.get(tid)
            if node is None or node.status not in (0, 1):
                continue
            nxt = list(node.dependencies)
            nxt += [c.task_id for c in self.task_graph.direct_children(tid)]
            nxt += self.borrowed_tasks.get(tid, [])
            for n in nxt:
                n_node = self.task_graph.tasks.get(n)
                if n_node is not None and n_node.status in (0, 1):
                    stack.append(n)
        return False

    def _ancestor_task_ids(self, task_id: Optional[str]) -> set:
        """task_id and every task above it by parent_task_id."""
        out = set()
        while task_id and task_id not in out:
            out.add(task_id)
            node = self.task_graph.tasks.get(task_id)
            task_id = node.parent_task_id if node is not None else None
        return out

    def _subtask_matches(self, desc_a: str, emb_a, desc_b: str, emb_b,
                         threshold: float = SPAWN_DEDUP_COSINE,
                         allow_background: bool = False) -> Optional[float]:
        """The match score of two subtask descriptions, or None if they are
        not the same work: 1.0 on normalised-text equality, else the cosine
        when it clears `threshold` (SPAWN_DEDUP_COSINE unless told) and no
        figure, name or min/max word says they differ (asks_differ)."""
        if not desc_a or not desc_b:
            return None
        if (self._normalize_for_exemplar_match(desc_a)
                == self._normalize_for_exemplar_match(desc_b)):
            return 1.0
        raw_bg = (self.spec or {}).get("raw_text") if allow_background else None
        if same_question(desc_a, desc_b, background=raw_bg, allow_background=allow_background):
            return 1.0
        cos = _cosine(emb_a, emb_b)
        if cos is None or cos < threshold:
            return None
        # Below the usual bar the two are already known to share a request
        # part and desc_b is finished, so desc_a is kept only when it asks for
        # something desc_b did not.
        why = asks_differ(desc_a, desc_b, strict=threshold >= SPAWN_DEDUP_COSINE)
        if why:
            self.colony.record_verdict("spawn_dedup_different_question")
            print(f"  [spawn-dedup] kept apart at cosine {cos:.2f} ({why}): "
                  f"{desc_a[:60]!r} / {desc_b[:60]!r}")
            return None
        return cos

    def _find_duplicate_task(self, description: str, embedding,
                             spawner_task_id: Optional[str]) -> Optional[tuple]:
        """The live (status 0/1) or completed (2) task this subtask
        duplicates, as (task_id, score), or None. Completed matches win over
        live ones, then the higher score. Never the spawner's own task, an
        ancestor of it or the root, and never a live task that is itself
        waiting on the spawner -- any of those would deadlock."""
        excluded = self._ancestor_task_ids(spawner_task_id)
        if self.root_task_id:
            excluded.add(self.root_task_id)
        best = None
        # The lower bar is for a ROOT re-plan only: both tasks root children
        # on the same request part.
        part = (self._request_part_for(description, embedding)
                if self.root_task_id and spawner_task_id == self.root_task_id else None)
        for node in list(self.task_graph.tasks.values()):
            if node.task_id in excluded or node.status not in (0, 1, 2):
                continue
            threshold = SPAWN_DEDUP_COSINE
            if (part is not None and node.status == 2
                    and node.parent_task_id == self.root_task_id
                    and part == self._request_part_for(node.description,
                                                       node.description_embedding)):
                threshold = SPAWN_DEDUP_COMPLETED_COSINE
            score = self._subtask_matches(
                description, embedding, node.description, node.description_embedding,
                threshold=threshold, allow_background=(node.status == 2))
            if score is None:
                continue
            if (node.status != 2 and spawner_task_id
                    and self._task_waits_on(node.task_id, spawner_task_id)):
                continue
            key = (node.status == 2, score)
            if best is None or key > best[0]:
                best = (key, node.task_id, score)
        return (best[1], best[2]) if best else None

    def _reuse_existing_task(self, parent_id: Optional[str],
                             spawner_task_id: Optional[str], match_id: str):
        """Link `match_id` to the spawner in place of a new subtask."""
        match = self.task_graph.tasks.get(match_id)
        if match is None:
            return
        already_linked = False
        if spawner_task_id:
            existing = self.borrowed_tasks.get(spawner_task_id, [])
            already_linked = (match.parent_task_id == spawner_task_id or match_id in existing)
            if match.parent_task_id != spawner_task_id and match_id not in existing:
                self.borrowed_tasks.setdefault(spawner_task_id, []).append(match_id)
        parent_node = self.colony.get_agent(parent_id) if parent_id else None
        if parent_node is not None:
            parent_node.has_spawned = True
        if match.status == 2 and parent_id and not already_linked:
            self.messenger.push_event(
                "parent_notification",
                "orchestrator",
                {"parent_id": parent_id, "child_id": match_id,
                 "task_id": match_id, "result": match.result},
            )

    @staticmethod
    def _repoint_labels(label_to_id: dict, old_id: str, new_id: str) -> None:
        for key, val in list(label_to_id.items()):
            if val == old_id:
                label_to_id[key] = new_id

    # ---- questions already given up on ----
    # How many plans for one part of the request may fail before no further
    # plan for it is started. The attempt cap is per task, and a re-plan makes
    # a new task: r23 T4-07 gave up on the same question five times. In the
    # four saved g6 runs, 7 items had two or more failed plans; all 7 scored 0.
    MAX_FAILED_PLANS = 2
    # Stopped with its parent, or closed while still waiting to start: the
    # question itself was never fully tried.
    _NOT_TRIED_REASONS = frozenset({"parent stopped", "deadlock"})

    def _given_up_on(self, description: str, embedding, spawner_task_id: Optional[str]) -> Optional[tuple]:
        """(failed task id, why) when `spawner_task_id` may not start this
        subtask again, else None. Judged on the question, not its wording or
        its task id:
          * it asks what an abandoned child of the same task asked; or
          * MAX_FAILED_PLANS earlier batches for the same part of the request
            each had a child abandoned."""
        failed = [n for n in self.task_graph.direct_children(spawner_task_id)
                  if n.status == 3 and n.task_id in self.abandoned_tasks
                  and self.abandon_reasons.get(n.task_id) not in self._NOT_TRIED_REASONS]
        if not failed:
            return None
        key = redo_key(description)
        for n in failed:
            if key == redo_key(n.description) or self._subtask_matches(
                    description, embedding, n.description, n.description_embedding) is not None:
                return n.task_id, "the same question was already given up on"

        def part_of(text, vec):
            return self._request_part_for(text, vec) if spawner_task_id == self.root_task_id else None
        part = part_of(description, embedding)
        if part is None:
            raw = (self.spec or {}).get("raw_text") or ""
            # Only treat part=None as one shared part when the root itself is a
            # single-part request (where _request_part_for returns None by design).
            # Never lump unrelated failures under non-root decomposers or
            # unmatched subtasks of a multi-part root.
            if spawner_task_id != self.root_task_id or len(request_asks(raw)) >= 2:
                return None
        same = [n for n in failed if part_of(n.description, n.description_embedding) == part]
        plans = {self.spawn_plan_of.get(n.task_id, n.task_id) for n in same}
        if len(plans) >= self.MAX_FAILED_PLANS:
            return same[-1].task_id, f"{len(plans)} plans for this part have already failed"
        return None

    def _refuse_given_up(self, parent_id: Optional[str], prepared: list, label_to_id: dict) -> tuple:
        """Drop every entry _given_up_on refuses. Returns (kept, the failed
        tasks the dropped ones stand for): a sibling that needed a dropped one
        depends on that failed task, and is told it failed."""
        spawner_task_id = getattr(self.colony.get_agent(parent_id) if parent_id else None, "task_id", None)
        if not spawner_task_id:
            return prepared, set()
        kept, refused, stands_for = [], [], set()
        for sub, description, task_id in prepared:
            found = self._given_up_on(
                description, self._gate_description_embeddings.get(task_id), spawner_task_id)
            if found is None:
                kept.append((sub, description, task_id))
                continue
            failed_id, why = found
            self.colony.record_verdict("spawn_refused_given_up")
            print(f"  [given-up] {parent_id}: subtask \"{description[:60]}\" not started -- "
                  f"{why} ({failed_id}).")
            self._repoint_labels(label_to_id, task_id, failed_id)
            self._gate_description_embeddings.pop(task_id, None)
            refused.append(description)
            stands_for.add(failed_id)
        live_parent = self.live_agents.get(parent_id)
        if refused and live_parent is not None:
            names = "; ".join(f'"{d[:80]}"' for d in refused)
            note = (f"\n[ALREADY TRIED] These subtasks were NOT started because earlier "
                    f"agents tried them and were given up on: {names}. Do not SPAWN them "
                    f"again. Your final REPORT must say they were not answered.\n")
            live_parent.thought_process += note
            self.colony.debit_energy(parent_id, max(1, len(note) // 100), category="injection")
        return kept, stands_for

    def _stop_planning(self, parent_id: str, spawner) -> None:
        """Every subtask of a SPAWN was already given up on. Nothing is asked
        to plan it again: a decomposer with finished subtasks REPORTs them,
        one without any is stopped, with no respawn to repeat the plan."""
        if self._open_child_task_ids(parent_id):
            return
        live_parent = self.live_agents.get(parent_id)
        if live_parent is not None and self._has_completed_direct_child(spawner.task_id):
            if hasattr(live_parent, "spawn_closed"):
                live_parent.spawn_closed = True
                live_parent.spawn_closed_why = "nothing new"
            self._release_to_report(live_parent, (
                "The subtasks you asked for were already tried and given up on, so "
                "nothing was started. Do not SPAWN again. REPORT what your completed "
                "subtasks produced, and say plainly which did not complete."))
            return
        task_id, grandparent_id = spawner.task_id, spawner.parent_id
        reason = "every subtask it asked for had already been tried and given up on"
        self._retire_agent(parent_id, task_id, verdict={"verdict": "execute", "reason": reason})
        self._abandon_task(task_id, grandparent_id, parent_id,
                           self.respawn_counts.get(task_id, 0),
                           reason=reason, reason_label="nothing left to try")

    def _dedupe_spawn_batch(self, parent_id: Optional[str], prepared: list,
                            label_to_id: dict) -> tuple:
        """Drop every entry of a prepared SPAWN batch that duplicates a live
        or completed task, or an earlier entry of the same batch. Each dropped
        entry's labels are re-pointed at the task it matched, so a sibling
        that depended on it depends on that task instead.

        Returns (kept_prepared, reused_ids): reused_ids are existing task ids
        a kept sibling may legitimately depend on."""
        spawner = self.colony.get_agent(parent_id) if parent_id else None
        spawner_task_id = getattr(spawner, "task_id", None)
        kept = []
        reused_ids = set()
        for sub, description, task_id in prepared:
            embedding = self._gate_description_embeddings.get(task_id)
            if embedding is None and self.embed_model is not None:
                embedding = self._embed_description(description)
                if embedding is not None:
                    self._gate_description_embeddings[task_id] = embedding

            found = self._find_duplicate_task(description, embedding, spawner_task_id)
            if found is None:
                pasted = self._sibling_result_paste(description, spawner_task_id)
                if pasted is not None:
                    # PATCH 42: a subtask written as a copy of a completed
                    # sibling's REPORT re-asks for an answer already given.
                    self.colony.record_verdict("spawn_dedup_pasted_result")
                    print(f"  [spawn-dedup] {parent_id}: subtask \"{description[:60]}\" "
                          f"copies completed sibling {pasted}'s result "
                          f"(PATCH 42) -- linked as a dependency, not spawned.")
                    found = (pasted, None)
            if found is None:
                twin = next((kept_id for _, kept_text, kept_id in kept
                             if self._subtask_matches(
                                 description, embedding, kept_text,
                                 self._gate_description_embeddings.get(kept_id)) is not None), None)
                if twin is not None:
                    self.colony.record_verdict("spawn_dedup_same_batch")
                    print(f"  [spawn-dedup] {parent_id}: subtask \"{description[:60]}\" "
                          f"is in this batch twice -- spawned once.")
                    self._repoint_labels(label_to_id, task_id, twin)
                    self._gate_description_embeddings.pop(task_id, None)
                    continue
            if found is None:
                self._measure_sibling_redo(description, embedding, spawner_task_id, task_id)
                kept.append((sub, description, task_id))
                continue

            match_id, score = found
            match_node = self.task_graph.tasks[match_id]
            where = "completed" if match_node.status == 2 else "live"
            self._repoint_labels(label_to_id, task_id, match_id)
            self._gate_description_embeddings.pop(task_id, None)
            reused_ids.add(match_id)
            self._reuse_existing_task(parent_id, spawner_task_id, match_id)
            if score is None:
                continue  # PATCH 42 paste: already counted and printed above
            self.colony.record_verdict(f"spawn_dedup_{where}")
            print(f"  [spawn-dedup] {parent_id}: subtask \"{description[:60]}\" "
                  f"duplicates {where} task {match_id} "
                  f"(\"{match_node.description[:60]}\", score {score:.2f}) -- "
                  f"linked as a dependency, not spawned.")
        return kept, reused_ids

    # PATCH 44. A plan item at least this close (MiniLM cosine) to a request
    # part covers it even when the words differ. Not measured on a run yet:
    # every [request-coverage] line prints the closest cosine so run 19 can
    # set it.
    ASK_EMBED_COVERED = 0.55

    def _closest_plan_item(self, ask, prepared, parent_id=None):
        """PATCH 44 / D-17. (highest_cosine, task_id) between `ask` and a batch
        item, root child, queued overflow item, or borrowed root task, or
        (None, None) without an embedder. An item is compared ask by ask (not
        the background it quotes), and each of its asks speaks only for the
        request part it is closest to: questions in one request share their
        subject, so "find the doses for 1,600 residents" is also close to
        "find the nurse hours for the residents"."""
        if self.embed_model is None:
            return None, None
        ask_vec = self._embed_description(ask)
        if ask_vec is None:
            return None, None
        items = [(d, t) for _, d, t in prepared if d]
        items += [(n.description, n.task_id) for n in self.task_graph.tasks.values()
                  if n.parent_task_id == self.root_task_id and n.description]
        if parent_id:
            items += [(str(kw.get("description") or ""), kw.get("task_id"))
                      for kw in self.pending_overflow.get(parent_id, [])
                      if kw.get("description")]
        items += [(n.description, n.task_id)
                  for tid in self.borrowed_tasks.get(self.root_task_id, [])
                  for n in (self.task_graph.tasks.get(tid),)
                  if n is not None and n.description]
        parts = request_asks((self.spec or {}).get("raw_text") or "")
        for a in parts:
            if a not in self._ask_vectors:
                self._ask_vectors[a] = self._embed_description(a)
        best, best_tid = 0.0, None
        for description, tid in items:
            for piece in request_asks(description) or [description]:
                vec = self._embed_description(piece)
                score = _cosine(ask_vec, vec)
                if score is None:
                    continue
                if any((_cosine(self._ask_vectors[a], vec) or 0.0) > score for a in parts if a != ask):
                    continue
                if score > best:
                    best, best_tid = score, tid
        return (best, best_tid) if items else (None, None)

    def _closest_plan_item_cosine(self, ask, prepared):
        """PATCH 44. Highest cosine between `ask` and a batch item or an
        existing root child, or None without an embedder."""
        return self._closest_plan_item(ask, prepared)[0]

    # PATCH 63. A task belongs to one request part when that part is at least
    # this close by embedding and this much closer than the next (runs 20-21:
    # own part 0.44-0.82, margin 0.26+; the stem fallback takes the rest).
    ANCHOR_MIN_COSINE = 0.40
    ANCHOR_MIN_MARGIN = 0.10

    def _request_part_for(self, description, vec=None):
        """PATCH 63. The request part this description works on, or None
        when no single part clearly wins. `vec`: its embedding, if stored."""
        asks = request_asks((self.spec or {}).get("raw_text") or "")
        if len(asks) < 2 or not description:
            return None
        if vec is None and self.embed_model is not None:
            vec = self._embed_description(description)
        if vec is not None:
            for a in asks:
                if a not in self._ask_vectors:
                    self._ask_vectors[a] = self._embed_description(a)
            scored = sorted(((_cosine(vec, self._ask_vectors[a]) or 0.0, a) for a in asks),
                            reverse=True)
            if (scored[0][0] >= self.ANCHOR_MIN_COSINE
                    and scored[0][0] - scored[1][0] >= self.ANCHOR_MIN_MARGIN):
                return scored[0][1]
        covered = [a for a, _, ok in ask_coverage(asks, description, distinctive=True) if ok]
        return covered[0] if len(covered) == 1 else None

    def _anchored_description(self, part):
        """A request part as a task: the user's full words for it."""
        groups = request_ask_groups((self.spec or {}).get("raw_text") or "")
        text = next((full for g in groups for ask, full in g if ask == part), str(part)).strip()
        text = text[0].upper() + text[1:]
        return text if text.endswith((".", "?", "!")) else text + "."

    def _request_words_for(self, description, part):
        """The user's words for `part`, with the other questions of the same
        sentence that this task also asks. A note naming only the cost told a
        task that also owed the remaining budget to drop it."""
        groups = request_ask_groups((self.spec or {}).get("raw_text") or "")
        asks = [ask for g in groups for ask, _ in g]
        asked = {a for a, _, ok in ask_coverage(asks, asked_text(description), distinctive=True) if ok}
        for g in groups:
            if any(ask == part for ask, _ in g):
                words = [full for ask, full in g if ask == part or ask in asked]
                return self._anchored_description(", and ".join(w.rstrip(" .") for w in words))
        return self._anchored_description(part)

    def _anchor_task_to_request(self, task_node, why):
        """PATCH 63, reworked. A root child that failed is retried with the
        user's own words for its part shown beside its task: run 21's meal
        part had three wordings that changed the request's rule ("15k per meal
        type"); nine attempts, none accepted.

        The words used to REPLACE the task. A child is often one piece of a
        part, so two different siblings became the same task (g6 T4-04) or
        lost the criterion they were split by (T4-03), and all six tasks
        rewritten in r23 and r24 were abandoned. Only root children: a deeper
        task is a piece of a piece."""
        if task_node is None or task_node.parent_task_id != self.root_task_id:
            return False
        part = self._request_part_for(task_node.description, task_node.description_embedding)
        if part is None or task_node.task_id in self.request_part_notes:
            return False
        words = self._request_words_for(task_node.description, part)
        self.request_part_notes[task_node.task_id] = words
        print(f"  [retry-anchor] {task_node.task_id}: {why} -- shown the request's own "
              f"words for its part (PATCH 63): {words!r}; "
              f"its task stays {task_node.description[:80]!r}.")
        self.colony.record_verdict("retry_anchored")
        return True

    def _anchor_replanned_parts(self, parent_id, prepared):
        """PATCH 63, reworked. In a ROOT re-plan, every new subtask for a part
        whose earlier root child was abandoned is shown the request's words
        for that part. The batch itself is returned as the root wrote it."""
        spawner = self.colony.get_agent(parent_id) if parent_id else None
        if getattr(spawner, "task_id", None) != self.root_task_id or not self.root_task_id:
            return prepared
        completed_parts = {
            self._request_part_for(n.description, n.description_embedding)
            for n in self.task_graph.tasks.values()
            if n.status == 2 and n.parent_task_id == self.root_task_id
        }
        abandoned = {
            self._request_part_for(n.description, n.description_embedding)
            for n in self.task_graph.tasks.values()
            if n.status == 3 and n.parent_task_id == self.root_task_id
        } - completed_parts
        abandoned.discard(None)
        for _, description, task_id in prepared if abandoned else ():
            part = self._request_part_for(
                description, self._gate_description_embeddings.get(task_id))
            if part in abandoned:
                words = self._request_words_for(description, part)
                self.request_part_notes[task_id] = words
                self.colony.record_verdict("replan_anchored")
                print(f"  [retry-anchor] re-plan of an abandoned part -- {description[:80]!r} "
                      f"is shown the request's own words (PATCH 63): {words!r}.")
        return prepared

    def _fill_uncovered_asks(self, parent_id, prepared, label_to_id):
        """PATCH 44. When the ROOT decomposer SPAWNs, every part of the user's
        request (request_asks) must be covered by this batch or by a subtask
        the root already has (pending, running or completed). A part that is
        not -- under ASK_COVERAGE_MIN of its content stems in any of that
        text -- is appended as a subtask in the user's own words.

        Run 18's first batch covered fee, watering and inactive members but
        not "decide how to allocate plots fairly" (0.25 of its stems; run
        17's batch covered it at 0.75). The decomposer only reached it in a
        second SPAWN, which also redid finished work. A failed or abandoned
        subtask still counts as covering its part: retrying it is the
        decomposer's call, not this check's."""
        spawner = self.colony.get_agent(parent_id) if parent_id else None
        if (spawner is None or getattr(spawner, "role", None) != "decomposer"
                or not self.root_task_id
                or getattr(spawner, "task_id", None) != self.root_task_id
                or not self.spec):
            return prepared
        asks = request_asks(self.spec.get("raw_text") or "")
        if not asks:
            return prepared
        texts = [description for _, description, _ in prepared]
        texts += [n.description for n in self.task_graph.tasks.values()
                  if n.parent_task_id == self.root_task_id
                  and n.status in (0, 1, 2, 3) and n.description]
        texts += [str(kw.get("description") or "")
                  for kw in self.pending_overflow.get(parent_id, [])]
        texts += [n.description for tid in self.borrowed_tasks.get(self.root_task_id, [])
                  for n in (self.task_graph.tasks.get(tid),)
                  if n is not None and n.status in (0, 1, 2, 3) and n.description]
        covered_by_any = {}
        for text in texts:
            # Only what a subtask ASKS covers a part. One that quoted the
            # request's opening sentence ("... a budget, 10 nurses") used to
            # cover the nurse and budget questions nobody was working on.
            for ask, _, covered in ask_coverage(asks, asked_text(text), distinctive=True):
                covered_by_any[ask] = covered_by_any.get(ask, False) or covered
        missing, embed_makers = [], {}
        for i, ask in enumerate(asks):
            if ask not in covered_by_any or covered_by_any[ask]:
                continue  # unscorable (too few stems) or already covered
            # The stem match is lexical, so a paraphrase ("Work out what each
            # member should pay annually to break even" for the fee part)
            # reads as uncovered. When the embedder is up, a batch item or
            # root child this close to the part covers it.
            best, best_tid = self._closest_plan_item(ask, prepared, parent_id=parent_id)
            if best is not None and best >= self.ASK_EMBED_COVERED:
                if best_tid:
                    node = self.task_graph.tasks.get(best_tid)
                    if node is None or node.status in (0, 1, 2):
                        embed_makers.setdefault(i, []).append(best_tid)
                self.colony.record_verdict("root_request_part_paraphrased")
                print(f"  [request-coverage] part {ask[:60]!r} reads as uncovered "
                      f"by words but a plan item is {best:.3f} close by "
                      f"embedding -- not added (PATCH 44).")
                continue
            if best is not None:
                print(f"  [request-coverage] part {ask[:60]!r}: closest plan item "
                      f"cosine {best:.3f} (< {self.ASK_EMBED_COVERED}).")
            missing.append((i, ask))
        # In the user's full words. Parts the user put in one sentence stay one
        # subtask ("calculate the cost ..., and find the remaining budget"),
        # unless the whole request is that one sentence.
        groups = request_ask_groups(self.spec.get("raw_text") or "")
        sentence_of = {ask: k for k, g in enumerate(groups) for ask, _ in g}
        together, by_sentence = [], {}
        for i, ask in missing:
            key = sentence_of[ask] if len(groups) > 1 else i
            if key not in by_sentence:
                by_sentence[key] = []
                together.append(by_sentence[key])
            by_sentence[key].append((i, ask))
        full_words = {ask: full for g in groups for ask, full in g}
        added, added_parts = [], []
        for parts in together:
            i = parts[0][0]
            description = ", and ".join(full_words[ask].rstrip(" .") for _, ask in parts)
            description = self._anchored_description(description)
            task_id = self._generate_task_id()
            label = f"request_part_{i + 1}"
            sub = {"label": label, "role": self._enforce_child_role("executor", parent_id),
                   "task": description, "dependencies": [], "_request_part": True}
            label_to_id[label] = task_id
            added.append((sub, description, task_id))
            added_parts.append([p for p, _ in parts])
        # The user's parts go FIRST: admission cuts a batch from its tail
        # and the fan-out cap queues from it, so the decomposer's own items,
        # not the request's, are the ones deferred or dropped. Only the batch
        # items that an added part depends on (and their own prerequisites in
        # the batch, explicit or sequential-default) move ahead of `added`, so
        # unrelated filler items never push the user's request parts off the tail.
        needed_ids = self._link_added_parts(
            asks, added, added_parts, prepared, label_to_id,
            parent_id=parent_id, extra_makers=embed_makers,
        )
        if needed_ids:
            batch_idx = {tid: idx for idx, (_, _, tid) in enumerate(prepared)}
            explicit_labels = {str(s.get("label") or "").strip() for s, _, _ in prepared} - {""}
            lower_labels = {str(k).lower(): v for k, v in label_to_id.items()}
            stack = list(needed_ids)
            while stack:
                idx = batch_idx.get(stack.pop())
                if idx is None:
                    continue
                sub_entry = prepared[idx][0]
                if "dependencies" not in sub_entry:
                    if idx > 0:
                        prev_tid = prepared[idx - 1][2]
                        if prev_tid not in needed_ids:
                            needed_ids.add(prev_tid)
                            stack.append(prev_tid)
                else:
                    raw = sub_entry.get("dependencies")
                    raw_list = [raw] if isinstance(raw, str) else list(raw or ())
                    for dep in raw_list:
                        if not isinstance(dep, (str, int)):
                            continue
                        k = str(dep).strip()
                        if k.isdigit() and k not in explicit_labels and self._earlier_subtask_labelled(self.root_task_id, k):
                            continue
                        dep_tid = label_to_id.get(k) or lower_labels.get(k.lower())
                        if dep_tid in batch_idx and dep_tid not in needed_ids:
                            needed_ids.add(dep_tid)
                            stack.append(dep_tid)
            # Preserve sequential-default for any unmoved item whose original
            # predecessor moved ahead of `added`.
            for idx in range(1, len(prepared)):
                sub_entry, _, tid = prepared[idx]
                if tid not in needed_ids and "dependencies" not in sub_entry:
                    orig_prev = prepared[idx - 1][2]
                    if orig_prev in needed_ids:
                        sub_entry["dependencies"] = [orig_prev]
                        label_to_id.setdefault(orig_prev, orig_prev)
            before = [entry for entry in prepared if entry[2] in needed_ids]
            rest = [entry for entry in prepared if entry[2] not in needed_ids]
            prepared = before + list(added) + rest
        else:
            prepared = list(added) + list(prepared)
        added = [description for _, description, _ in added]
        for description in added:
            self.colony.record_verdict("root_request_part_added")
            print(f"  [request-coverage] root SPAWN left a part of the request "
                  f"uncovered -- added it as a subtask (PATCH 44): {description!r}")
        if asks:
            self.colony.record_verdict("root_spawn_coverage_checked")
        return prepared

    def _link_added_parts(self, asks, added, added_parts, prepared, label_to_id,
                          parent_id=None, extra_makers=None) -> set:
        """D-17. Makes each part the code added wait for the tasks that work out
        what it refers to ("the cheaper transport"), whoever planned them.
        Returns the set of batch task_ids that added parts wait on. Only an
        earlier part of the request is ever waited for, so two added parts
        cannot wait for each other."""
        request = self.spec.get("raw_text") or ""
        makers = {}                             # part of the request -> task ids
        for (_, _, task_id), parts in zip(added, added_parts):
            for part in parts:
                makers.setdefault(part, []).append(task_id)
        for part, tids in (extra_makers or {}).items():
            for tid in tids:
                makers.setdefault(part, []).append(tid)
        known = [(d, t) for _, d, t in prepared]
        known += [(n.description, n.task_id) for n in self.task_graph.direct_children(self.root_task_id)
                  if n.status in (0, 1, 2) and n.description]
        if parent_id:
            known += [(str(kw.get("description") or ""), kw.get("task_id"))
                      for kw in self.pending_overflow.get(parent_id, [])
                      if kw.get("description") and kw.get("task_id")]
        known += [(n.description, n.task_id)
                  for tid in self.borrowed_tasks.get(self.root_task_id, [])
                  for n in (self.task_graph.tasks.get(tid),)
                  if n is not None and n.status in (0, 1, 2) and n.description]
        ask_idx = {ask: idx for idx, ask in enumerate(asks)}
        short_asks = [(idx, content_stems(ask)) for idx, ask in enumerate(asks)
                      if len(content_stems(ask)) == 1]
        for description, task_id in known:
            asked = asked_text(description)
            for ask, _, covered in ask_coverage(asks, asked, distinctive=True):
                if covered:
                    makers.setdefault(ask_idx[ask], []).append(task_id)
            if short_asks:
                desc_stems = content_stems(asked)
                for idx, stems in short_asks:
                    if stems <= desc_stems:
                        makers.setdefault(idx, []).append(task_id)
        batch_ids = {t for _, _, t in prepared}
        needed_batch_ids = set()
        for (sub, description, task_id), parts in zip(added, added_parts):
            needs = asks_built_on(description, asks[:min(parts)], request)
            wanted = list(dict.fromkeys(t for part in needs for t in makers.get(part, []) if t != task_id))
            if not wanted:
                continue
            sub["dependencies"] = wanted
            for t in wanted:
                if t not in self.task_graph.tasks:
                    label_to_id.setdefault(t, t)    # resolved, and re-pointed, like any label
                if t in batch_ids:
                    needed_batch_ids.add(t)
            self.colony.record_verdict("request_part_linked")
            print(f"  [request-coverage] {description[:60]!r} builds on an earlier "
                  f"part -- it waits for {len(wanted)} subtask(s).")
        return needed_batch_ids

    # PATCH 42. A run of this many consecutive words (normalize_words) shared
    # with a completed sibling's result marks a subtask as that result pasted
    # back in. Run 18's task_eb1804be opened with 8 words verbatim from
    # task_1e843b47's accepted REPORT ("annual operational costs are rs 9 000
    # divided"); a task description that merely reuses the request's figures
    # shares far shorter runs.
    PASTED_RESULT_RUN_WORDS = 8

    def _completed_siblings(self, spawner_task_id):
        """Completed direct children of spawner_task_id (PATCH 42)."""
        if not spawner_task_id:
            return []
        return [n for n in self.task_graph.tasks.values()
                if n.parent_task_id == spawner_task_id and n.status == 2]

    # PATCH 42. A description word inside a run of this many words that the
    # request, the goal or the spawner's own task also states is an echo of
    # the user's words, and no 8-word run counted as pasted may contain one.
    PASTE_ECHO_RUN_WORDS = 5
    # PATCH 42. How many words may precede the copied run.
    PASTE_MAX_LEAD_WORDS = 2

    @staticmethod
    def _paste_words(text):
        """normalize_words, with digit groups rejoined ("9 000" -> "9000") so
        "9,000" and "9000" read as one figure (PATCH 42)."""
        norm = normalize_words(text)
        norm = re.sub(r"(?<![0-9])(\d{1,3})((?: \d{3})+)(?![0-9])",
                      lambda m: m.group(1) + m.group(2).replace(" ", ""), norm)
        return norm.split()

    def _sibling_result_paste(self, description, spawner_task_id):
        """PATCH 42. The completed sibling whose result this subtask
        description copies (a PASTED_RESULT_RUN_WORDS-word run in common that
        holds no word echoed from the request), or None."""
        n, k = self.PASTED_RESULT_RUN_WORDS, self.PASTE_ECHO_RUN_WORDS
        words = self._paste_words(description)
        if len(words) < n:
            return None
        # Every agent's prompt carries the request verbatim, so results and
        # subtasks restate it ("With 12 plots and 20 members who want one,
        # ..."). Words of the description inside any k-word run the request,
        # the goal or the spawner's task also states are masked; a pasted
        # answer is a run of n UNMASKED words. Masking words rather than
        # dropping whole n-word runs means one shared lead word ("With",
        # "Given") cannot carry an echoed clause past the filter.
        echoes = []
        if self.spec:
            echoes += [self.spec.get("raw_text"), self.spec.get("goal")]
        spawner_task = self.task_graph.tasks.get(spawner_task_id) if spawner_task_id else None
        if spawner_task is not None:
            echoes.append(spawner_task.description)
        echo_runs = set()
        for text in echoes:
            if text:
                ew = self._paste_words(text)
                echo_runs |= {" ".join(ew[i:i + k]) for i in range(len(ew) - k + 1)}
        masked = [False] * len(words)
        for i in range(len(words) - k + 1):
            if " ".join(words[i:i + k]) in echo_runs:
                for j in range(i, i + k):
                    masked[j] = True
        # The copied run must OPEN the description (allowing a lead word or
        # two -- "The", "Note:"), as run 18's paste did. A subtask that quotes
        # a sibling's finding as its input ("Using the finding that ...,
        # draw up a payment calendar") is new work and must be spawned.
        # Only UNMASKED words count against the lead: results routinely open
        # by restating the request ("With 12 plots and 20 members who want
        # one, members who stop tending their plot for 4 weeks get ...").
        starts, unmasked_before = [], 0
        for i in range(len(words) - n + 1):
            if unmasked_before > self.PASTE_MAX_LEAD_WORDS:
                break
            starts.append(i)
            unmasked_before += 0 if masked[i] else 1
        shingles = {" ".join(words[i:i + n]) for i in starts
                    if not any(masked[i:i + n])}
        if not shingles:
            return None
        for sibling in self._completed_siblings(spawner_task_id):
            result = " ".join(self._paste_words(sibling.result))
            if not result:
                continue
            padded = f" {result} "
            if any(f" {sh} " in padded for sh in shingles):
                return sibling.task_id
        return None

    def _measure_sibling_redo(self, description, embedding, spawner_task_id,
                              new_task_id):
        """PATCH 42 (measure-only). For a subtask spawned beside completed
        siblings, the cosine to the closest one. Run 18 re-planned the
        watering schedule (task_301a2f63) beside the completed task_441938b0
        in wording no stem or text rule catches, and run 18 gives no cosine to
        set a drop threshold from -- so this run collects the distribution."""
        siblings = self._completed_siblings(spawner_task_id)
        if not siblings or embedding is None:
            return
        best = None
        for sibling in siblings:
            cos = _cosine(embedding, sibling.description_embedding)
            if cos is not None and (best is None or cos > best[0]):
                best = (cos, sibling.task_id, sibling.description)
        if best is None:
            return
        if not hasattr(self, "sibling_redo_samples"):
            self.sibling_redo_samples = []
        self.sibling_redo_samples.append(
            (round(float(best[0]), 3), new_task_id, best[1], description[:60]))
        print(f"  [sibling-redo] {new_task_id} closest completed sibling "
              f"{best[1]} cosine={best[0]:.3f} (measure-only): "
              f"{description[:60]!r} vs {str(best[2])[:60]!r}")

    def _notify_borrowers(self, task_id: str, result) -> None:
        """A borrowed task closed: hand its result to every spawner that
        linked it, the same way a direct child's result reaches its parent,
        so a decomposer waiting on it resumes."""
        for spawner_task_id, ids in self.borrowed_tasks.items():
            if task_id not in ids:
                continue
            spawner_node = self.task_graph.tasks.get(spawner_task_id)
            borrower = getattr(spawner_node, "agent_id", None)
            if borrower and borrower in self.live_agents:
                self.messenger.push_event(
                    "parent_notification",
                    "orchestrator",
                    {"parent_id": borrower, "child_id": task_id,
                     "task_id": task_id, "result": result},
                )

    def _reject_spawn_from_non_decomposer(self, event: Event) -> bool:
        """
        Returns True if this SPAWN may proceed, False if it was rejected and
        rerouted. See handle_spawn for why this is enforced in code.
        """
        spawner_id = event.from_agent
        spawner = self.colony.get_agent(spawner_id) if spawner_id else None
        # Orchestrator-originated spawns (bootstrap, overflow drains) have no
        # agent record to check -- those are ours, not a model's request.
        if spawner is None or spawner.role == "decomposer":
            return True

        print(f"REJECT (structural) on {spawner_id}: a '{spawner.role}' agent "
              f"requested a SPAWN, which only a decomposer may do -- "
              f"rerouting to the TASK TOO LARGE respawn path.")

        spawner.fail_reason = (
            "Previous attempt was REJECTED: you issued a SPAWN, but only a "
            "decomposer may spawn subtasks. If the task is genuinely too big "
            "for one agent, DIE with a payload starting 'TASK TOO LARGE:' and "
            "it will be re-planned by a decomposer; otherwise do the work "
            "yourself with THINK/TOOL and REPORT the result."
        )
        self.messenger.push_event(
            "failure_request",
            spawner_id,
            {
                "task_id": spawner.task_id,
                "role": spawner.role,
                "parent_id": spawner.parent_id,
                "result": ("TASK TOO LARGE: the assigned agent tried to "
                           "decompose this task itself instead of executing "
                           "it."),
            },
        )
        return False

    def handle_spawn(self, event: Event):
        """Triggered when an existing agent requests sub-agents (children)."""
        unstarted_before = len(self.unstarted_tasks)
        if self._handle_spawn_request(event):
            self._release_spawner_if_nothing_started(
                event.payload.get("parent_id"),
                out_of_energy=len(self.unstarted_tasks) > unstarted_before,
            )

    def _release_spawner_if_nothing_started(self, parent_id: Optional[str],
                                            out_of_energy: bool = False):
        """
        Agent.request_spawn sets awaiting="children" as soon as a SPAWN has a
        plausible shape, before the orchestrator has created anything. If
        nothing was actually started -- every batch entry malformed and
        skipped, a single SPAWN with no task text, or no energy to start any
        child -- no child exists to ever send a parent_notification, and
        the deadlock watchdog skips awaiting agents, so the decomposer hung
        until the budget ran out. Hand it back with the reason instead, and
        charge the cycle: request_spawn's `awaiting` meant run() did not,
        so a decomposer repeating an unusable batch would otherwise loop
        outside the cycle cap.
        """
        live_parent = self.live_agents.get(parent_id) if parent_id else None
        if live_parent is None or live_parent.awaiting != "children":
            return
        if self._open_child_task_ids(parent_id):
            return

        parent_node = self.colony.get_agent(parent_id)
        parent_task_id = getattr(parent_node, "task_id", None)
        tally = self._direct_child_tally(parent_task_id)
        has_completed_child = self._has_completed_direct_child(parent_task_id)
        was_capped = getattr(live_parent, "cycles_capped", False)

        # PATCH 35. Nothing new started because the batch duplicated
        # subtasks that are already completed: their results are linked to
        # this task and on their way through parent_notification. Not a
        # failed SPAWN -- hand it back to REPORT (or SPAWN only what is
        # still uncovered).
        if self._last_spawn_reused and has_completed_child and not out_of_energy:
            # Partition and update messenger queue before delivering synchronously
            # so any events emitted during notification delivery are preserved.
            pending_events = list(getattr(self.messenger, "_events", []))
            if pending_events:
                to_deliver, kept_events = [], []
                for ev in pending_events:
                    if ev.type == "parent_notification" and ev.payload.get("parent_id") == parent_id:
                        to_deliver.append(ev)
                    else:
                        kept_events.append(ev)
                if to_deliver:
                    self.messenger._events = kept_events
                    for ev in to_deliver:
                        self.handle_parent_notification(ev)
            if parent_id not in self.live_agents:
                return
            refused = self._last_spawn_refused
            print(f"  [handle_spawn] {parent_id}'s SPAWN matched only "
                  f"completed subtasks{' and given-up ones' if refused else ''} -- "
                  f"results linked, releasing it to "
                  f"REPORT instead of re-running them.")
            reason = ("Every subtask you requested is already completed in the "
                      "colony; those results are now yours and listed under YOUR "
                      "SUBTASKS. Do not SPAWN them again. "
                      if not refused else
                      "The subtasks you requested are either already completed (their "
                      "results are under YOUR SUBTASKS) or were tried and given up "
                      "on. Do not SPAWN any of them again. ")
            # Told once; a second batch with nothing new in it ends planning.
            self._empty_spawns[parent_id] = self._empty_spawns.get(parent_id, 0) + 1
            if self._empty_spawns[parent_id] >= 2:
                if hasattr(live_parent, "spawn_closed"):
                    live_parent.spawn_closed = True
                    live_parent.spawn_closed_why = "nothing new"
                self.colony.record_verdict("spawn_closed_nothing_new")
                reason += "REPORT now, and say plainly which parts did not complete."
            else:
                reason += ("REPORT what they produced, or SPAWN only the parts of your "
                           "task that none of them covers.")
            self._release_to_report(live_parent, reason)
            return

        # Two cases where releasing it to try again cannot help, so it goes
        # down the normal DIE path (failure -> respawn or abandon) instead:
        #  * it was already at the cycle cap. Its SPAWN was its last allowed
        #    action; releasing it again let a batch that looks valid but
        #    starts nothing (e.g. {"subtasks": ["junk"]}) repeat forever
        #    past the cap.
        #  * no energy, and not one of its DIRECT subtasks completed. Another
        #    SPAWN is refused the same way, and there is nothing to REPORT:
        #    subtasks that were all abandoned or never started leave only
        #    [ABANDONED]/[NOT STARTED] markers, and a REPORT on those is the
        #    decomposer describing work that never happened. Run 3's root did
        #    exactly that with 0 of 3 subtasks completed, and was accepted.
        #    Counted from TaskGraph.direct_children -- not has_spawned (true
        #    once any child existed, whatever became of it), and not
        #    AgentNode.children (grandchildren adopted from a retired child
        #    decomposer land there).
        # `awaiting` stays set so it is not ticked before the failure event
        # is routed on the next tick.
        if was_capped or (out_of_energy and not has_completed_child):
            if not out_of_energy:
                why = "its final allowed SPAWN started no subtasks"
            elif tally["failed"]:
                why = (f"no energy left to start its subtasks, and none of its "
                       f"{tally['failed']} earlier subtask(s) completed")
            else:
                why = "no energy left to start its subtasks"
            if out_of_energy and not has_completed_child:
                self.colony.record_verdict("spawn_refused_no_completed_child")
            print(f"  [handle_spawn] {parent_id}'s SPAWN started no subtasks "
                  f"and it cannot usefully retry ({why}) -- routing to failure.")
            if parent_node is not None:
                parent_node.fail_reason = f"SPAWN Action Failed: {why}."
            self.messenger.push_event(
                "failure_request",
                parent_id,
                {
                    "task_id": live_parent.task_id,
                    "role": live_parent.role,
                    "parent_id": live_parent.parent_id,
                    "result": f"Cycle cap / spawn failure: {why}.",
                },
            )
            return

        print(f"  [handle_spawn] {parent_id}'s SPAWN started no subtasks -- "
              f"releasing it from awaiting instead of leaving it to hang.")
        if out_of_energy:
            # Asking for a corrected batch would only be refused again. Only
            # reached with at least one DIRECT subtask completed (status 2):
            # every out-of-energy case without one took the fail branch
            # above. So REPORT is on its menu and there is something real to
            # put in it; the YOUR SUBTASKS block in its prompt says which
            # subtasks completed and which did not.
            # Closed structurally, not just in the fail_reason: think() never
            # sees that text (it continues its KV cache) and decide() still
            # offered SPAWN, so the same batch came back at full think cost
            # every cycle until the cap. spawn_closed puts it on the capped
            # path now -- decide() only, REPORT/DIE.
            live_parent.fail_reason = (
                "SPAWN Action Failed: none of your requested subtasks were "
                "started because the colony is out of energy to start new "
                "agents. Do not SPAWN again. REPORT what your completed "
                "subtasks produced, and say plainly which did not complete."
            )
            if hasattr(live_parent, "spawn_closed"):
                live_parent.spawn_closed = True
                self.colony.record_verdict("spawn_closed_no_energy")
        else:
            live_parent.fail_reason = (
                "SPAWN Action Failed: none of your requested subtasks were "
                "started, so nothing is working on your behalf. Every subtask "
                "needs a non-empty \"task\" string; SPAWN a corrected batch, or "
                "DIE if the task cannot be decomposed."
            )
        live_parent.awaiting = None
        self._bump_non_terminal_cycle(live_parent, agent_node=parent_node)

    def _bump_non_terminal_cycle(self, live_agent, agent_node=None, refresh_active: bool = True) -> None:
        if refresh_active:
            node = agent_node if agent_node is not None else self.colony.get_agent(getattr(live_agent, "agent_id", None))
            if node is not None:
                node.last_active = self._now()
        if hasattr(live_agent, "non_terminal_cycles"):
            was_capped = getattr(live_agent, "cycles_capped", False)
            live_agent.non_terminal_cycles += 1
            if not was_capped and live_agent.cycles_capped and getattr(self, "colony", None) is not None:
                self.colony.record_verdict("cycle_cap_reached")

    def _release_to_report(self, live_parent, reason: str):
        """PATCH 35/76. Hand an awaiting decomposer back with `reason`,
        charging the cycle (request_spawn's `awaiting` meant run() did not)."""
        live_parent.fail_reason = reason
        live_parent.awaiting = None
        self._bump_non_terminal_cycle(live_parent)

    def _refuse_root_replan(self, event: Event) -> bool:
        """PATCH 76. True (and release root to REPORT) when the root SPAWNs
        again after every request part has a completed root child (none open)."""
        spawner = self.colony.get_agent(event.from_agent) if event.from_agent else None
        parent_id = event.payload.get("parent_id")
        live = self.live_agents.get(parent_id)
        if (spawner is None or spawner.role != "decomposer"
                or spawner.task_id != self.root_task_id or live is None
                or self._open_child_task_ids(parent_id)
                or not self._all_parts_answered()):
            return False
        root_children = [
            t for t in self.task_graph.tasks.values()
            if t.parent_task_id == self.root_task_id
        ]
        completed = [t for t in root_children if t.status == 2]
        completed.extend(
            self.task_graph.tasks[tid]
            for tid in self.borrowed_tasks.get(self.root_task_id, [])
            if tid in self.task_graph.tasks and self.task_graph.tasks[tid].status == 2
        )
        completed_descs = {
            " ".join(str(t.description or "").split()).lower()
            for t in completed
        }
        completed_parts = {
            self._request_part_for(t.description, t.description_embedding)
            for t in completed
        }
        completed_parts.discard(None)
        abandoned = getattr(self, "abandoned_tasks", set()) or set()
        for t in root_children:
            if t.status != 3 or t.task_id not in abandoned:
                continue
            part = self._request_part_for(t.description, t.description_embedding)
            if part is not None:
                if part not in completed_parts:
                    return False
            elif " ".join(str(t.description or "").split()).lower() not in completed_descs and not completed_parts:
                return False
        self.colony.record_verdict("root_replan_refused")
        print("[root-replan] every request part has an accepted answer -- root "
              "SPAWN refused, released to REPORT (PATCH 76).")
        if hasattr(live, "spawn_closed"):
            live.spawn_closed = True
        self._release_to_report(live, (
            "Every part of the request already has a completed subtask, listed "
            "under YOUR SUBTASKS. Do not SPAWN again. REPORT what they produced."
        ))
        return True

    @staticmethod
    def _topo_sort_spawn_entries(entries: list) -> list:
        """Order spawn kwargs chronologically by dependencies so prerequisites
        always appear ahead of dependents and ahead of any fan-out overflow cut."""
        import heapq

        n = len(entries)
        if n <= 1:
            return entries
        idx_by_id = {entry["task_id"]: idx for idx, entry in enumerate(entries)}
        batch_deps = []
        dependents = [[] for _ in range(n)]
        in_deg = [0] * n
        for idx, entry in enumerate(entries):
            seen = set()
            for dep_id in entry.get("dependencies") or ():
                dep_idx = idx_by_id.get(dep_id)
                if dep_idx is not None and dep_idx != idx and dep_idx not in seen:
                    seen.add(dep_idx)
                    dependents[dep_idx].append(idx)
            batch_deps.append(seen)
            in_deg[idx] = len(seen)

        heap = [idx for idx in range(n) if in_deg[idx] == 0]
        heapq.heapify(heap)
        placed = [False] * n
        ordered = []

        while len(ordered) < n:
            if not heap:
                # Break an intra-batch cycle deterministically at the earliest remaining item.
                for idx in range(n):
                    if not placed[idx]:
                        dropped_ids = {
                            entries[dep_idx]["task_id"]
                            for dep_idx in batch_deps[idx]
                            if not placed[dep_idx]
                        }
                        if dropped_ids:
                            entries[idx]["dependencies"] = [
                                d for d in (entries[idx].get("dependencies") or ())
                                if d not in dropped_ids
                            ]
                        in_deg[idx] = 0
                        heapq.heappush(heap, idx)
                        break
            u = heapq.heappop(heap)
            if placed[u]:
                continue
            placed[u] = True
            ordered.append(entries[u])
            for v in dependents[u]:
                if not placed[v]:
                    in_deg[v] -= 1
                    if in_deg[v] <= 0:
                        heapq.heappush(heap, v)

        return ordered

    def _handle_spawn_request(self, event: Event) -> bool:
        """Body of handle_spawn. Returns False only when the request was
        rejected and the spawner already routed to a respawn, or (PATCH 76)
        a root re-plan was refused and the root already released to REPORT;
        True in every other case (including when nothing ended up being
        spawned)."""
        payload = event.payload
        parent_id = payload.get("parent_id")
        self._last_spawn_reused = self._last_spawn_refused = 0

        if not self._reject_spawn_from_non_decomposer(event):
            return False
        if self._refuse_root_replan(event):
            return False

        subtasks = payload.get("subtasks")
        if not subtasks:
            single_desc = (
                payload.get("task")
                or payload.get("description")
                or payload.get("task_id")
            )
            if not isinstance(single_desc, str) or not single_desc.strip():
                print("Warning: Spawn request ignored due to missing task description in payload.")
                return True
            single_sub = {
                "task": single_desc,
                "role": payload.get("role") or "worker",
                "dependencies": payload.get("dependencies", []),
            }
            if payload.get("label"):
                single_sub["label"] = payload.get("label")
            subtasks = [single_sub]

        if not isinstance(subtasks, (list, tuple)):
            print(f"Warning: Spawn request ignored due to non-list subtasks payload ({type(subtasks).__name__}).")
            return True

        parent_node = self.colony.get_agent(parent_id) if parent_id else None
        cap = None
        if parent_node is not None and parent_node.role == "decomposer":
            cap = (
                self.MAX_SUBTASKS_ROOT if parent_node.generation == 0
                else self.MAX_SUBTASKS_NON_ROOT
            )

        prepared = []
        originals = []
        label_to_id, position_to_id = {}, {}
        for i, sub in enumerate(subtasks):
            if not isinstance(sub, dict):
                print(f"Warning: subtask entry at index {i} is not a dict ({sub!r}), skipping.")
                continue
            sub = self._normalize_subtask_keys(sub)
            description = sub.get("task", sub.get("description", ""))
            if not isinstance(description, str) or not description.strip():
                print("Warning: subtask entry missing non-empty string 'task'/'description', skipping.")
                continue
            original_description = description
            description = self._plain_subtask_description(description)
            sub["role"] = self._enforce_child_role(sub.get("role") or "worker", parent_id)
            task_id = self._generate_task_id()
            label = sub.get("label")
            position_to_id[str(i)] = task_id
            if label is not None and str(label).strip():
                label_to_id[str(label).strip()] = task_id
            prepared.append((sub, description, task_id))
            originals.append(original_description)

        if not prepared:
            return True
        # A position ("0", "1") names an item only where no label does. The two
        # used to share one dictionary, so in a batch labelled "1", "2", "3"
        # the second item's position took over the first item's label.
        # Keep track of positional-only keys so an earlier batch's explicit
        # numeric label ("0", "1") wins over this batch's fallback positions.
        positional_only = set(position_to_id) - set(label_to_id)
        label_to_id = {**position_to_id, **label_to_id}

        proceed, off_topic = self._screen_derived_subtask_batch(
            event, [description for _, description, _ in prepared], originals
        )
        if not proceed:
            return False
        if off_topic:
            self._drop_off_topic_subtasks(
                parent_id, [prepared[i][1] for i in off_topic])
            for i in off_topic:
                self._gate_description_embeddings.pop(prepared[i][2], None)
            prepared = [entry for i, entry in enumerate(prepared)
                        if i not in set(off_topic)]

        drifted = self._screen_goal_drift_batch(prepared)
        if drifted:
            self._drop_drifted_subtasks(
                parent_id, [prepared[i][1] for i in drifted])
            for i in drifted:
                self._gate_description_embeddings.pop(prepared[i][2], None)
            prepared = [entry for i, entry in enumerate(prepared)
                        if i not in set(drifted)]

        prepared = self._fill_uncovered_asks(parent_id, prepared, label_to_id)

        prepared, reused_ids = self._dedupe_spawn_batch(
            parent_id, prepared, label_to_id)
        self._last_spawn_reused = len(reused_ids)
        spawner = self.colony.get_agent(parent_id) if parent_id else None
        prepared, given_up_ids = self._refuse_given_up(parent_id, prepared, label_to_id)
        self._last_spawn_refused = len(given_up_ids)
        if given_up_ids and not prepared and not reused_ids:
            self._stop_planning(parent_id, spawner)
            return False
        reused_ids = reused_ids | given_up_ids
        prepared = self._anchor_replanned_parts(parent_id, prepared)  # PATCH 63

        if spawner is not None and prepared:
            admitted = self._admit_spawn_batch(
                spawner.task_id, [sub.get("role") for sub, _, _ in prepared])
            if admitted == 0:
                dropped_descs = [d for _, d, _ in prepared]
                for _, _, dropped_id in prepared:
                    self._gate_description_embeddings.pop(dropped_id, None)
                self._refuse_spawn_for_budget(parent_id, spawner, dropped=dropped_descs)
                return False
            if admitted < len(prepared):
                self._tell_parent_about_dropped_subtasks(
                    parent_id, [d for _, d, _ in prepared[admitted:]])
                for _, _, dropped_id in prepared[admitted:]:
                    self._gate_description_embeddings.pop(dropped_id, None)
                prepared = prepared[:admitted]
        admitted_ids = {task_id for _, _, task_id in prepared} | reused_ids

        resolved_entries = self._resolve_batch_dependencies(
            prepared, label_to_id, admitted_ids, parent_id,
            positional_keys=positional_only,
        )

        resolved_entries = self._topo_sort_spawn_entries(resolved_entries)
        self._spawn_plans += 1
        for entry in resolved_entries:
            self.spawn_plan_of[entry["task_id"]] = self._spawn_plans

        if cap is not None and len(resolved_entries) > cap:
            print(
                f"  [handle_spawn] batch of {len(resolved_entries)} subtasks "
                f"from a generation-{parent_node.generation} decomposer "
                f"exceeds the fan-out cap ({cap}) -- spawning the first "
                f"{cap} now and queueing the remaining "
                f"{len(resolved_entries) - cap} to spawn one at a time as this "
                f"decomposer's other children complete, instead of "
                f"bundling them into one child that's reliably too "
                f"large for a single agent."
            )

        for i, spawn_kwargs in enumerate(resolved_entries):
            if cap is not None and i >= cap:
                self.pending_overflow.setdefault(parent_id, []).append(spawn_kwargs)
            else:
                self._spawn_child_task(**spawn_kwargs)
        return True

    @staticmethod
    def _label_marks(label) -> list:
        """The numbers and lone letters that tell one label from the next."""
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label))
        text = text.lower().replace("_", " ").replace("-", " ")
        return re.findall(r"\d+|(?<![a-z])[a-z](?![a-z])", text)

    def _earlier_subtask_labelled(self, spawner_task_id: Optional[str], label: str) -> Optional[str]:
        """The subtask an earlier batch of this decomposer gave `label` (D-18):
        the newest one that did not fail, else the newest. Direct children only:
        a borrowed task carries the label its own spawner gave it, not ours."""
        key = str(self._short_label(label) or "").lower()
        found = [t for t in self.task_graph.direct_children(spawner_task_id)
                 if key and str(t.label or "").lower() == key] if spawner_task_id else []
        found = [t for t in found if t.status != 3] or found
        return found[-1].task_id if found else None

    def _resolve_batch_dependencies(self, prepared: list, label_to_id: dict,
                                    admitted_ids: set, parent_id: Optional[str],
                                    positional_keys: Optional[set] = None) -> list:
        spawner = self.colony.get_agent(parent_id) if parent_id else None
        spawner_task_id = getattr(spawner, "task_id", None)
        overflow_ids = {
            kw.get("task_id")
            for kw in self.pending_overflow.get(parent_id, [])
            if kw.get("task_id")
        } if parent_id else set()
        pos_keys = (
            set(positional_keys)
            if positional_keys is not None
            else ({k for k in label_to_id if str(k).isdigit()}
                  - {str(s.get("label") or "").strip() for s, _, _ in prepared})
        )
        explicit_lower = {
            str(k).lower(): v
            for k, v in label_to_id.items()
            if k not in pos_keys
        }
        resolved_entries = []
        for i, (sub, description, task_id) in enumerate(prepared):
            if "dependencies" in sub:
                raw_deps = sub.get("dependencies")
                if isinstance(raw_deps, str):
                    deps_raw = [raw_deps] if raw_deps.strip() else []
                elif isinstance(raw_deps, (list, tuple)):
                    deps_raw = list(raw_deps)
                else:
                    deps_raw = []
            elif i > 0:
                print(
                    f"  [handle_spawn] subtask '{description[:60]}...' "
                    f"omitted the required 'dependencies' field -- "
                    f"falling back to sequential-default (depends on "
                    f"the previous subtask in this batch)."
                )
                prev = next((tid for s, _, tid in reversed(prepared[:i])
                             if not s.get("_request_part")), None)
                if prev is not None:
                    label_to_id.setdefault(prev, prev)
                deps_raw = [prev] if prev is not None else []
            else:
                deps_raw = []

            resolved_deps = []
            for dep in deps_raw:
                if not isinstance(dep, (str, int)):
                    continue
                dep_key = str(dep).strip()
                if not dep_key:
                    continue
                # Priority: explicit current-batch label (exact, then case-insensitive),
                # exact task_id already in the graph, earlier-batch explicit label of
                # this decomposer, current-batch positional index, then fuzzy spelling.
                dep_id = label_to_id.get(dep_key) if dep_key not in pos_keys else None
                if dep_id is None:
                    dep_id = explicit_lower.get(dep_key.lower())
                if dep_id is None and (dep_key in self.task_graph.tasks or dep_key in overflow_ids):
                    dep_id = dep_key
                    admitted_ids.add(dep_id)
                if dep_id is not None and dep_id in overflow_ids:
                    admitted_ids.add(dep_id)
                if dep_id is None:
                    dep_id = self._earlier_subtask_labelled(spawner_task_id, dep_key)
                    if dep_id is not None:
                        admitted_ids.add(dep_id)
                if dep_id is None and dep_key in pos_keys:
                    dep_id = label_to_id.get(dep_key)
                if dep_id is None:
                    normalized_dep = normalize_identifier(
                        dep_key, list(label_to_id.keys()), cutoff=0.75, strip_chars=""
                    )
                    # A near spelling, never a neighbour: "item3" is not "item2".
                    if normalized_dep and (self._label_marks(normalized_dep)
                                           == self._label_marks(dep_key)):
                        dep_id = label_to_id.get(normalized_dep)
                if dep_id and dep_id == task_id:
                    continue
                if dep_id and spawner_task_id and self._task_waits_on(dep_id, spawner_task_id):
                    # Its parent, an ancestor, or a task held up by its parent:
                    # that one closes only after this one does.
                    self.colony.record_verdict("dependency_on_waiting_task_dropped")
                    print(f"  [handle_spawn] subtask '{description[:60]}...' depended on "
                          f"{dep_id}, which waits for this subtask's own parent -- "
                          f"dependency removed.")
                    continue
                if dep_id and dep_id not in admitted_ids:
                    print(
                        f"  [admission] subtask '{description[:60]}...' "
                        f"depended on a subtask that was dropped -- "
                        f"dependency removed."
                    )
                elif dep_id and dep_id not in resolved_deps:
                    resolved_deps.append(dep_id)
                elif not dep_id:
                    print(
                        f"Warning: subtask '{description[:60]}...' lists "
                        f"dependency '{dep}' which doesn't match any "
                        f"label/index in this SPAWN batch -- dropped."
                    )

            resolved_entries.append(dict(
                description=description,
                role=sub.get("role") or "worker",
                parent_id=parent_id,
                dependencies=resolved_deps,
                task_id=task_id,
                label=sub.get("label"),
            ))
        return resolved_entries

    # Opens the rejected output in an abandoned task's stored result.
    REJECTED_PARTIAL_LEAD = "Best partial output produced before abandonment"

    def handle_parent_notification(self, event: Event):
        """
        Delivers a completed child's result back into the parent's own live
        reasoning context, and clears the parent's `awaiting` gate so
        orchestrator._run_live_agents() resumes ticking it.
        """
        payload = event.payload
        parent_id = payload.get("parent_id")
        child_id = payload.get("child_id")
        result = payload.get("result")

        live_parent = self.live_agents.get(parent_id)
        if live_parent is None:
            return

        # FIX (#4, free-energy bug): this injection happens outside any
        # _run_live_agents() tick, so the per-tick energy debit (which only
        # measures thought_process growth across a single run() call) never
        # sees it -- confirmed via repro that injecting 5,000 characters
        # cost 0 energy. Capped at the same length
        # _build_dependency_context uses (consistency with the rest of the
        # "shared state" mechanism) and now explicitly debited using the
        # same chars-per-100 proxy used everywhere else in the energy model.
        # Scrubbed at injection too, like _build_dependency_context. A
        # promoted result is already clean. An abandoned task's salvaged
        # partial never passed through promotion, and this is where it would
        # otherwise enter the parent's prompt uncleaned.
        # Grounded by the child's TASK, carried in the payload: on the
        # success-cache and abandonment paths the child agent is already
        # unregistered, and resolving through it fell back to the goal alone
        # -- cutting a timestamp the task itself gave, which promotion kept.
        closed = self.task_graph.tasks.get(payload.get("task_id") or "")
        if closed is not None and closed.status == 3:
            # The marker only. The rejected value under it used to come along,
            # and once the prompt's 500-character window had cut the marker
            # off, it read as a normal child result.
            head, _, rest = str(result or "").partition("\n")
            if rest.startswith(self.REJECTED_PARTIAL_LEAD):
                result = f"{head} Its last output was rejected and is not shown."
                self.colony.record_verdict("child_failed_withheld")
        result_str = self._scrub_result(
            str(result).strip(), "parent_injection",
            task_id=payload.get("task_id") or child_id,
        )
        if len(result_str) > self.CHILD_EXCERPT_CHARS:
            result_str = result_str[:self.CHILD_EXCERPT_CHARS] + "..."
        injected_text = f"\n[CHILD RESULT - {child_id}]: {result_str}\n"
        live_parent.thought_process += injected_text

        injection_cost = max(1, len(injected_text) // 100)
        self.colony.debit_energy(parent_id, injection_cost, category="injection")

        # The ceiling, checked at bill time. An injection is billed to a
        # parent that is `awaiting` its children, and _run_live_agents skips
        # an awaiting agent -- so a decomposer's task could be pushed over
        # its ceiling by its children's results with nothing consulting the
        # line until the parent's own next cycle. Checked here, the task
        # stops on the debit that crossed it.
        parent_node = self.colony.get_agent(parent_id)
        parent_task_id = getattr(parent_node, "task_id", None) if parent_node else None
        if self._enforce_task_energy_ceiling(parent_id, parent_task_id):
            return

        # Resume the parent only once EVERY child is done. Clearing the gate
        # on the first result ticked a decomposer every heartbeat while its
        # siblings were still running -- a THINK per tick that used to only
        # waste energy, and with the per-agent cycle cap
        # (Agent.MAX_NON_TERMINAL_CYCLES) forces it onto REPORT with half its
        # children's results, which for the root ends the run early.
        still_open = self._open_child_task_ids(parent_id)
        if still_open:
            print(f"  [parent_notification] {parent_id} received {child_id}'s "
                  f"result; still waiting on {len(still_open)} child task(s).")
            return
        live_parent.awaiting = None
        if parent_node is not None:
            parent_node.last_active = self._now()
        resolved_parent_tid = parent_task_id or getattr(live_parent, "task_id", None)
        if self.memory_pool is not None and resolved_parent_tid:
            candidate_ids = [
                getattr(c, "task_id", None)
                for c in self.task_graph.direct_children(resolved_parent_tid)
            ]
            candidate_ids.extend(self.borrowed_tasks.get(resolved_parent_tid, []) or [])
            if parent_node is not None:
                for child_agent_id in getattr(parent_node, "children", ()) or ():
                    child_agent = self.colony.get_agent(child_agent_id)
                    if child_agent is not None:
                        candidate_ids.append(getattr(child_agent, "task_id", None))
            child_ids = list(dict.fromkeys(
                cid for cid in candidate_ids
                if cid and self.memory_pool.has(cid)
            ))
            if child_ids:
                live_parent.latent_pool = self.memory_pool
                live_parent.pending_latent_task_ids = child_ids

    def _open_child_task_ids(self, parent_id: str) -> list:
        """Task ids still IN FLIGHT under this agent -- status 0 (pending) or
        1 (running) -- plus overflow subtasks queued for it but not spawned.

        "Open" means "may still send this agent a parent_notification", and
        nothing more. A child that is not open is CLOSED, and closed is
        either completed (2) or failed / abandoned / never started (3). So
        "no open children" does NOT mean "the children succeeded": anything
        that needs to know whether something succeeded reads
        _direct_child_tally's `completed`, as the SPAWN-refusal fail
        predicate does. Status 3 stays closed rather than open on purpose --
        counted as open, a decomposer would wait forever on a child that
        will never report again.

        Two sources, unioned, so this and the fail predicate cannot disagree
        about a direct child:
          * the agent's task's direct children (TaskGraph.direct_children),
            the view the fail predicate counts;
          * the agent-level `children` list, which also holds grandchildren
            adopted when a child decomposer was retired
            (ColonyState.unregister_agent). Those report to this agent now,
            so it keeps waiting on them as before.
        A direct child from an earlier agent on the same task cannot be open
        here: a decomposer is never ticked -- so cannot REPORT or DIE --
        while a child is open, so its successor starts after they closed.
        """
        open_ids = []
        parent = self.colony.get_agent(parent_id)
        if parent is not None:
            for child in self.task_graph.direct_children(parent.task_id):
                if child.status in (0, 1):
                    open_ids.append(child.task_id)
            for child_id in parent.children:
                child = self.colony.get_agent(child_id)
                if child is None:
                    continue
                task = self.task_graph.tasks.get(child.task_id)
                if (task is not None and task.status in (0, 1)
                        and child.task_id not in open_ids):
                    open_ids.append(child.task_id)
            # PATCH 35: a live task linked in place of a duplicate subtask is
            # working on this agent's behalf too; _notify_borrowers sends its
            # result here when it closes.
            for borrowed_id in self.borrowed_tasks.get(parent.task_id, []):
                task = self.task_graph.tasks.get(borrowed_id)
                if (task is not None and task.status in (0, 1)
                        and borrowed_id not in open_ids):
                    open_ids.append(borrowed_id)
        for queued in self.pending_overflow.get(parent_id) or []:
            open_ids.append(queued.get("task_id"))
        return open_ids

    def _direct_child_tally(self, task_id: Optional[str]) -> Dict[str, int]:
        """How this task's DIRECT children stand: open (status 0/1),
        completed (2), failed (3: abandoned, never started, or failed by a
        cascade). The three always add up to len(direct_children)."""
        tally = {"open": 0, "completed": 0, "failed": 0}
        for child in self.task_graph.direct_children(task_id):
            if child.status in (0, 1):
                tally["open"] += 1
            elif child.status == 2:
                tally["completed"] += 1
            else:
                tally["failed"] += 1
        return tally

    def _has_completed_direct_child(self, task_id: Optional[str]) -> bool:
        """The one predicate shared by the SPAWN-refusal fail branch and the
        decomposer REPORT gate: did at least one DIRECT subtask complete?
        PATCH 35: a completed task linked in place of a duplicate subtask
        counts -- its result reached this task the same way."""
        if self._direct_child_tally(task_id)["completed"] > 0:
            return True
        return any(self.task_graph.tasks.get(t) is not None
                   and self.task_graph.tasks[t].status == 2
                   for t in self.borrowed_tasks.get(task_id, []))

    def _direct_child_status_label(self, child: TaskNode) -> str:
        if child.status == 2:
            return "completed"
        if child.status == 1:
            return "running"
        if child.status == 0:
            return "pending"
        if child.task_id in self.unstarted_tasks:
            return "not started"
        if child.task_id in self.abandoned_tasks:
            return "abandoned"
        return "failed"

    # How much of a completed subtask's result the YOUR SUBTASKS block shows.
    # The whole of any normal REPORT: this block is what the roll-up is written
    # from. At 140 it showed "nurses cost 10 x 5 x 1..." and the root made up the
    # rest; the injected copy is usually outside the 500-character thought window.
    CHILD_EXCERPT_CHARS = 900

    @staticmethod
    def _short_label(label) -> Optional[str]:
        """A SPAWN label worth showing back to its decomposer: a short
        string. Anything else (missing, a dict, a paragraph) is dropped."""
        if label is None or isinstance(label, (dict, list)):
            return None
        label = " ".join(str(label).split())
        return label if 0 < len(label) <= 40 else None

    def _direct_child_statuses(self, task_id: Optional[str]) -> list:
        """One row per DIRECT child of this task, read fresh from the graph:
        what Agent.child_status_fn hands a decomposer's prompt, so what it is
        told about its subtasks never depends on which injections are still
        inside its 500-character thought window -- run 3's root decided with
        all three [ABANDONED] injections pushed out of it."""
        rows = []
        # PATCH 35: tasks linked in place of a duplicate subtask are listed
        # too, marked as reused, so the decomposer sees them as covered.
        borrowed = [self.task_graph.tasks[t] for t in self.borrowed_tasks.get(task_id, [])
                    if t in self.task_graph.tasks]
        for child in self.task_graph.direct_children(task_id) + borrowed:
            status = self._direct_child_status_label(child)
            excerpt = None
            if status == "completed" and child.result:
                excerpt = " ".join(str(child.result).split())
                if len(excerpt) > self.CHILD_EXCERPT_CHARS:
                    excerpt = excerpt[:self.CHILD_EXCERPT_CHARS].rstrip() + "..."
            rows.append({"task": child.description or child.task_id,
                         "status": status,
                         "label": child.label,
                         "excerpt": excerpt,
                         "reused": child.parent_task_id != task_id})
        self._mark_replaced_children(rows)
        return rows

    # PATCH 39. A failed subtask counts as redone when a LATER completed
    # sibling has the same descriptive label (single letters like "a" are
    # reused across batches and do not count), or nearly the same wording:
    # this overlap AND at least REPLACED_CHILD_MIN_SHARED shared stems. At
    # 0.5, "fee per plot" vs "fee per member" and "summer" vs "winter
    # watering duty" matched -- different parts the decomposer still owed.
    REPLACED_CHILD_MIN_OVERLAP = 0.8
    REPLACED_CHILD_MIN_SHARED = 3
    REPLACED_CHILD_MIN_LABEL_CHARS = 3
    _FAILED_CHILD_LABELS = ("failed", "abandoned", "not started")

    def _mark_replaced_children(self, rows):
        """Relabels, in place, a failed row whose part a later completed
        sibling covered as status "replaced". Without this a decomposer that
        re-SPAWNed an abandoned part and got it done still listed the dead
        original as failed: PATCH 36 kept SPAWN on its menu, and a respawn
        of it was priced as planning (PATCH 39)."""
        for i, row in enumerate(rows):
            if row["status"] not in self._FAILED_CHILD_LABELS:
                continue
            label = str(row.get("label") or "").strip().lower()
            stems = content_stems(row["task"])
            later_candidates = (
                [r for j, r in enumerate(rows) if j != i]
                if row.get("reused")
                else rows[i + 1:]
            )
            for later in later_candidates:
                if later["status"] != "completed":
                    continue
                later_label = str(later.get("label") or "").strip().lower()
                if (len(label) >= self.REPLACED_CHILD_MIN_LABEL_CHARS
                        and label == later_label):
                    row["status"] = "replaced"
                    break
                later_stems = content_stems(later["task"])
                shared = len(stems & later_stems)
                if (stems and later_stems
                        and shared >= self.REPLACED_CHILD_MIN_SHARED
                        and shared / min(len(stems), len(later_stems))
                        >= self.REPLACED_CHILD_MIN_OVERLAP):
                    row["status"] = "replaced"
                    break

    # PATCH 38. The pre-judge trim for an executor's REPORT: one answer.
    REPORT_TRIM_SENTENCES = 3
    REPORT_TRIM_WORDS = 60
    # A decomposer's REPORT is a roll-up: one sentence per direct subtask,
    # plus one, at this many words each.
    ROLLUP_TRIM_WORDS_PER_SENTENCE = 25
    # Upper bound, so a task with many re-spawned children cannot hand the
    # judge an essay.
    ROLLUP_TRIM_MAX_SENTENCES = 16

    def _report_trim_budget(self, agent_id, task_id):
        """(max_sentences, max_words) for the pre-judge trim. Run 17's root
        covered all four parts in four sentences; the flat 3-sentence cap
        dropped the fourth before the judge read it."""
        node = self.colony.get_agent(agent_id) if agent_id else None
        if node is None or getattr(node, "role", None) != "decomposer":
            return self.REPORT_TRIM_SENTENCES, self.REPORT_TRIM_WORDS
        rows = [r for r in self._direct_child_statuses(task_id) if r["status"] != "replaced"]
        # As many sentences as the results it combines: at one per subtask, a
        # root's fourth part was cut before the judge read it.
        said = sum(max(1, len(split_sentences(r["excerpt"] or ""))) for r in rows)
        sentences = min(self.ROLLUP_TRIM_MAX_SENTENCES,
                        max(self.REPORT_TRIM_SENTENCES, said + 1))
        return sentences, max(self.REPORT_TRIM_WORDS,
                              sentences * self.ROLLUP_TRIM_WORDS_PER_SENTENCE)

    def handle_completion(self, event: Event):
        """PROMOTE: Routes completed results to parents, unblocks tasks, or triggers synthesizer."""
        payload = event.payload
        agent_id = event.from_agent
        task_id = payload.get("task_id")
        result = payload.get("result")

        if not task_id:
            print(f"Warning: completion_request from {agent_id} missing task_id, ignoring.")
            self._release_sender_latent_mem(agent_id)
            return

        # FIX (repetition-collapse bug): a REPORT payload can degenerate into
        # the same sentence/paragraph repeated 2+ times before trailing off
        # mid-sentence (confirmed via a real run -- greedy decoding locking
        # onto its own recent output). Previously only DIE text, ghost-context
        # goal lines, and EXECUTE critique text got this treatment; a
        # successful REPORT's result never did, so a degenerate-but-"passing"
        # result could get judged, stored, and promoted to a parent verbatim.
        # Deduped here, before the judge ever sees it, so the stored task
        # result and whatever gets handed to a parent via parent_notification
        # are both the cleaned version.
        if result:
            result = _dedupe_repeated_sentences(str(result), max_chars=2000)

        # Belt-and-braces companion to _ActionPayloadStop.REPORT_MAX_NEW_TOKENS.
        # That cap stops the model from GENERATING a 400-token REPORT; this
        # stops a long one that got through anyway from reaching the judge,
        # which reads padding as evidence the agent did not answer the
        # subtask. Trimming to the first 2-3 sentences keeps the part that
        # answers it and drops the trailing restatement. Code results are
        # exempt for the same reason they bypass the tier-2 similarity
        # check below: sentence boundaries mean nothing in source, and
        # "the first three sentences" of a function is a broken function.
        if result and not self._looks_like_code(result):
            # What feeds the trim below. The REPORT generation budget stops
            # the model mid-sentence (it has no closing token to wait for),
            # so without this the trim's last kept "sentence" can be a
            # stump. Walk back to the last complete sentence first, then
            # trim -- the trim decides how much the judge reads, this
            # decides where the text actually ended.
            completed = drop_incomplete_tail(str(result))
            if completed != str(result):
                self.colony.record_verdict("report_cut_mid_sentence")
                print(f"  [report-trim] {agent_id} REPORT dropped an "
                      f"incomplete trailing sentence "
                      f"({len(str(result))} -> {len(completed)} chars).")
            # PATCH 14. The prompt header read back out, cut before anything
            # else measures this REPORT. Run 5 ended agent_6ab689f1's root
            # REPORT on "Your turn. Your role: executor Your task: run member
            # voting...", which is the agent's own prompt, not the worked-
            # REPORT exemplar -- so is_exemplar_echo never saw it and the
            # structural-reject counter read 0 while it happened.
            #
            # CUT, NOT REJECTED, and this is the whole finding: in run 5 the
            # echo was only ever in the tail, behind a complete answer that
            # the 3-sentence trim below was going to keep and the echo to
            # drop. A reject here would have killed the root REPORT of the
            # run's first honest success over text that never reached a
            # single consumer. What was actually missing was the counter.
            #
            # Cut first, so the tail trimmers and the sentence trim below
            # work on the answer rather than on the prompt: "Your task: run
            # member voting on book selections" reads as an ordinary
            # sentence to both of them and can be kept as one of the three.
            unheaded, header_reason = cut_prompt_header_echo(completed)
            if header_reason is not None:
                self.colony.record_verdict("report_prompt_header_echo_detected")
                if unheaded.strip():
                    self.colony.record_verdict("report_prompt_header_echo_cut")
                    print(f"  [report-trim] {agent_id} REPORT cut at "
                          f"{header_reason} ({len(completed)} -> "
                          f"{len(unheaded)} chars).")
                    completed = unheaded
                else:
                    # The REPORT is prompt header from its first character.
                    # Left whole for the judge to reject, the same stance the
                    # status-report tail takes two comments down: blanking it
                    # here would hand the parent an empty answer instead of a
                    # rejected one.
                    self.colony.record_verdict("report_prompt_header_echo_whole")
                    print(f"  [report-trim] {agent_id} REPORT is {header_reason} "
                          f"from its first character -- left whole for the judge.")

            # Degenerate tails come off BEFORE the trim: closer runs,
            # restating fragments and status-report/deploy-log tails
            # ("Ready to deploy. Done. Go. Final state: COMPLETED."). The trim
            # can cut such a tail partway ("A. B. Exactly five. Done. Five."
            # -> "A. B. Exactly five."), and what is left no longer looks
            # like a tail, so the promotion scrub below let it through. They
            # only ever drop a tail, so the judge and the promoted result
            # still see the same answer. A REPORT that is nothing BUT a
            # status report is left whole for the judge to reject.
            untailed, _ = trim_degenerate_tails(completed, self._grounding_for(task_id))
            if not untailed.strip():
                untailed = completed
            if untailed != completed:
                self.colony.record_verdict("report_tail_trimmed")
                print(f"  [report-trim] {agent_id} REPORT dropped a degenerate "
                      f"tail ({len(completed)} -> {len(untailed)} chars).")
                completed = untailed
            max_sentences, max_words = self._report_trim_budget(agent_id, task_id)
            trimmed = trim_report(completed, max_sentences=max_sentences,
                                  max_words=max_words)
            if trimmed != str(result):
                print(f"  [report-trim] {agent_id} REPORT trimmed "
                      f"{len(str(result))} -> {len(trimmed)} chars before judging.")
                result = trimmed

        # PATCH 16 (measure-only). Recorded for EVERY REPORT, before the
        # structural rejects below: a rejected attempt is still an attempt,
        # and the figures it asserted are what the next one has to agree
        # with. Reads the untrimmed payload, like the checks below it.
        self._check_figure_divergence(task_id, agent_id, payload.get("result"))

        # PATCH 11. decide() returning nothing is not an answer, and the
        # string it substitutes is a constant this process wrote -- so an
        # identity comparison is exact and free, and no judge call is needed
        # to establish it. In run 4 it went the whole way: tier 1 passed it
        # (not empty, no trailing colon, not a heading, 52 alphanumeric
        # characters, and judge._PLACEHOLDER_REPORTS misses it because that
        # lookup strips " \t\n.-_*#" but not the square brackets), tier 2 was
        # skipped twice over (9 words, decomposer role), and tier 3 spent a
        # full deep_critique writing ~500 characters about a placeholder, for
        # 5 energy.
        #
        # Placed here with the other two pre-judge structural rejects, and
        # deliberately ABOVE last_partial_result: recorded below, this text
        # would become the salvaged "partial result" handed to the parent if
        # the task were later abandoned. Reads the raw payload, like the
        # checks around it -- report-trim rewrites the local `result`, not
        # payload["result"].
        empty_agent = self.colony.get_agent(agent_id)
        if empty_agent is not None and payload.get("result") == EMPTY_DECISION_PLACEHOLDER:
            self.colony.record_verdict("report_empty_generation_rejected")
            print(f"REJECT (structural) on {agent_id}/{task_id}: the REPORT is the "
                  f"empty-generation placeholder, not an answer -- rejected before "
                  f"the judge.")
            empty_agent.fail_reason = (
                "Previous attempt was REJECTED: your last response produced no "
                "content at all, so nothing was submitted. Write the answer to "
                "your task as plain sentences after 'PAYLOAD:'."
            )
            self._kill_and_respawn(
                agent_id, task_id, empty_agent.role, empty_agent.parent_id,
                verdict={"verdict": "execute", "reason": empty_agent.fail_reason},
            )
            return

        # The prompt's own worked example handed back as the answer. It is
        # domain-free by design, so it answers nothing: run 3 got it back as
        # agent_8d992982's whole REPORT, which was stopped only because tier 2
        # happened to run on its 14 words -- at 12 or fewer, or from a
        # decomposer, tier 2 is skipped and tier 3 alone would have read it.
        # Rejected here whatever the length or role, before the judge and
        # before last_partial_result, so it is never salvaged for a parent
        # either. Reads the untrimmed payload, like the check below. A REPORT
        # that quotes the example ONCE and then gives its own answer is not
        # rejected: the promotion scrub cuts the quoted sentence out of it.
        # Two or more copies IS rejected (PATCH 11, is_exemplar_echo).
        # The worked REPORT only: an echoed SPAWN placeholder still goes to
        # the judge, and the promotion scrub marks it if it gets that far.
        echo_agent = self.colony.get_agent(agent_id)
        if echo_agent is not None and is_exemplar_echo(payload.get("result"),
                                                       EXEMPLAR_REPORT_TEXTS):
            self.colony.record_verdict("report_exemplar_echo_rejected")
            print(f"REJECT (structural) on {agent_id}/{task_id}: the REPORT is the "
                  f"prompt's own worked example, not an answer -- rejected before "
                  f"the judge.")
            echo_agent.fail_reason = (
                "Previous attempt was REJECTED: your REPORT repeated the example "
                "answer from the instructions instead of answering your task. "
                "That example is not about your task. REPORT your own answer to "
                "YOUR task, in your own words."
            )
            self._kill_and_respawn(
                agent_id, task_id, echo_agent.role, echo_agent.parent_id,
                verdict={"verdict": "execute", "reason": echo_agent.fail_reason},
            )
            return

        # Software framing: a REPORT that is a file list, a function or a
        # made-up checksum on a project that never asked for software is not
        # an answer to it, however well the judge's similarity score rates
        # its vocabulary. Rejected before the judge and never promoted to a
        # parent -- and checked BEFORE last_partial_result below, or a task
        # later abandoned by the attempt cap would hand this exact text to
        # its parent as the salvaged answer anyway. Reads the untrimmed
        # payload: the 3-sentence report-trim above can cut the file list or
        # checksum line off and let the rest through.
        software_reason = self._software_framing_reason(payload.get("result"))
        if software_reason is not None:
            self.colony.record_verdict("software_framing_report_detected")
        framing_agent = self.colony.get_agent(agent_id)
        if (software_reason is not None and framing_agent is not None
                and "block" not in self.framing_levers):
            print(f"  [software-framing] REPORT from {agent_id} {software_reason} "
                  f"(block lever off).")
        elif software_reason is not None and framing_agent is not None:
            self.colony.record_verdict("software_framing_report_rejected")
            print(f"REJECT (software framing) on {agent_id}/{task_id}: REPORT "
                  f"{software_reason}, but this project never asked for software.")
            framing_agent.fail_reason = (
                f"Previous attempt was REJECTED: your answer "
                f"{_without_quoted_example(software_reason)}, "
                f"but nobody asked for a program. Give the answer itself in "
                f"plain sentences -- the decision, list, plan or text the task "
                f"asks for. No code, pseudocode, file names or function names."
            )
            self._kill_and_respawn(
                agent_id, task_id, framing_agent.role, framing_agent.parent_id,
                verdict={"verdict": "execute", "reason": framing_agent.fail_reason},
            )
            return

        agent_node = self.colony.get_agent(agent_id)

        # FIX (root-acceptance bug, widened to every decomposer): a
        # decomposer's answer is its children's work rolled up. With not one
        # DIRECT subtask completed there is nothing to roll up, so the REPORT
        # is the decomposer answering the task itself -- rejected
        # structurally, before the judge and its expensive tier-3 critique,
        # and respawned rather than allowed to fall through as a "result".
        #
        # On every path, not only at the end of a run: Agent.final_actions
        # withholds REPORT from a decomposer with nothing completed once it
        # is capped or SPAWN-closed, but a decomposer woken by its last
        # child's abandonment still has REPORT on its ordinary menu, and only
        # tier 3 read what it wrote. It also covers a decomposer that never
        # spawned at all, including an executor converted by TASK TOO LARGE.
        #
        # Same predicate as the SPAWN-refusal fail branch, over
        # TaskGraph.direct_children: AgentNode.children holds grandchildren
        # adopted from retired child decomposers, which is how run 3's root
        # passed the old root-only version of this gate with 0 of its 3
        # subtasks completed.
        #
        # Checked BEFORE last_partial_result below, like the two checks
        # above: recorded first, a task later abandoned would hand its parent
        # exactly the text rejected here as its salvaged answer.
        if (agent_node is not None and agent_node.role == "decomposer"
                and not self._has_completed_direct_child(task_id)):
            is_root = task_id == self.root_task_id
            self.colony.record_verdict("decomposer_report_no_completed_child")
            print(f"REJECT (structural) on {agent_id}/{task_id}: "
                  f"{'root ' if is_root else ''}decomposer REPORTed with no "
                  f"completed subtasks -- a decomposer submits what its "
                  f"children produced, it does not answer the task itself.")
            agent_node.fail_reason = (
                "Previous attempt was REJECTED: you REPORTed a final answer "
                "directly instead of decomposing the task. As the ROOT "
                "decomposer (generation 0) your job is to SPAWN subtasks, "
                "not answer the question yourself."
                if is_root else
                "Previous attempt was REJECTED: you REPORTed an answer of your "
                "own, but none of your subtasks completed, so there were no "
                "results to combine. SPAWN the work as subtasks, or DIE if it "
                "cannot be decomposed."
            )
            self._kill_and_respawn(
                agent_id, task_id, agent_node.role, agent_node.parent_id,
                verdict={"verdict": "execute", "reason": agent_node.fail_reason},
            )
            return

        # Remembered whatever the judge decides next: if this task is later
        # abandoned by the attempt cap, this is the salvage value handed to
        # the parent. Recorded before judging on purpose -- a rejected
        # REPORT is still more than nothing.
        if result and task_id:
            self.last_partial_result[task_id] = str(result)

        verdict = {"verdict": "promote", "reason": "no judge configured"}
        if self.judge is not None and agent_node is not None:
            output_embedding = None
            is_root = task_id == self.root_task_id

            # N2b: score against this task's OWN description, not the
            # colony's overall goal -- a subtask several decomposition
            # levels down was never going to read as semantically similar
            # to the whole project goal even when it's doing exactly the
            # right thing. The root task has no separate description to
            # target (its description already IS the goal), so it alone
            # keeps using colony.goal_embedding.
            if is_root:
                target_embedding = self.colony.goal_embedding
            else:
                completing_task_node = self.task_graph.tasks.get(task_id)
                target_embedding = (
                    completing_task_node.description_embedding
                    if completing_task_node is not None else None
                )

            word_count = len(str(result).split())
            # Tier 2 is a MiniLM cosine between the output and the task
            # description. Comparing Python source against an English task
            # description puts correct and useless answers within ~0.1 of
            # each other (measured: a plausible implementation scored 0.593,
            # 270 words of content-free filler scored 0.496) -- near enough
            # to noise that it strike-limits agents for being roughly right.
            # A code output is bypassed for the same reason a very short
            # answer already is: the score would not mean anything.
            looks_like_code = self._looks_like_code(result)
            # An executor root answers like any executor, so it is exempt the
            # same way (a short "2300 W" scores low against the whole question).
            skip_tier2 = (not is_root or self.root_role == "executor") and (
                word_count <= self.SHORT_ANSWER_WORD_THRESHOLD or looks_like_code
            )
            print(f"  [judge-bypass-check] agent={agent_id} word_count={word_count} "
                  f"threshold={self.SHORT_ANSWER_WORD_THRESHOLD} "
                  f"looks_like_code={looks_like_code} "
                  f"will_skip_tier2={skip_tier2} "
                  f"result={str(result)!r}")
            if (self.embed_model is not None and target_embedding is not None
                    and not skip_tier2):
                try:
                    output_embedding = self.embed_model.encode(str(result), convert_to_numpy=True)
                except Exception as e:
                    print(f"Warning: failed to embed output for judging: {e}")
            # PATCH 41. A byte-identical REPORT after a WARN never reaches
            # the critique: with one WARN per task it would otherwise be
            # escalated and could be promoted unchanged. Handed to the WARN
            # branch below, whose short-circuit respawns it as before.
            previous_warned = self.last_warned_report.get(agent_id)
            # PATCH 62 / 67. Figures the critique should check, and whether
            # every figure checked out (run 22's critique rejected a correct
            # "15,000 / 50 = 300 per person" as an arithmetic error).
            # PATCH 71. Request labels for the checked arithmetic, and the
            # agent's last tool output -- shown; under v2 also a grounding source.
            supplies_data = bool((self.spec or {}).get("supplies_data"))
            all_labels = (request_all_figure_labels((self.spec or {}).get("raw_text") or "")
                          if supplies_data else {})
            request_labels = [
                lbl for lst in all_labels.values() for lbl in lst
            ][:self.MAX_REQUEST_LABELS] or None
            derivations = []
            if supplies_data:
                try:
                    derivations = self._labelled_derivations(all_labels, str(result))
                except Exception:
                    derivations = []
            estimates = []  # PATCH 77: filled by _ungrounded_figures
            # The tool result lives on the LIVE agent; agent_node is the
            # colony's registry record, which never has one (gate run T3-01:
            # the printout reached neither the grounding nor the critique).
            live_agent = self.live_agents.get(agent_id)
            tool_holder = live_agent if live_agent is not None else agent_node
            figures = self._ungrounded_figures(result, task_id, estimates_out=estimates,
                                               tool_output=self._clean_tool_output(tool_holder))
            figures_follow = (figures == [] and supplies_data and not estimates
                              and any(v > 10 for v in figure_values(str(result))))
            # J-4. Figures only an earlier result supplies (directly or derived from it).
            # They passed the check above, so the judge was told every figure was found.
            earlier_figures = []
            support = self._supporting_completed_tasks(task_id) if serving.is_v2() else []
            if support and supplies_data:
                from text_utils import compact_figure
                said = {v for t in support for v in figure_values(str(t.result))}
                # An earlier figure typed into the code and printed is still only an earlier figure.
                # Ignore small integers (<= 10) such as loop counters or `total = 0`, matching typed_literal_note.
                code = self._all_successful_tool_code(tool_holder)
                typed = set(figure_values(_code_without_comments_or_asserts(code))) & said
                typed -= set(figure_values((self.spec or {}).get("raw_text") or ""))
                typed = {v for v in typed if not (float(v).is_integer() and abs(v) <= 10)}
                clean_tool = self._clean_tool_output(tool_holder)
                alone = self._ungrounded_figures(
                    result, task_id, earlier=False,
                    tool_output=None if typed else clean_tool)
                self_proved = self._self_proved_figures(result, task_id)
                tool_computed = set(figure_values(clean_tool)) if (clean_tool and not typed) else set()
                unproved_alone = [
                    f for f in (alone or [])
                    if not (set(figure_values(f.split(" = ", 1)[0])) <= self_proved)
                ]
                # Any non-small earlier figure echoed in the REPORT that neither the request,
                # the REPORT's own verified arithmetic, nor non-cheating tool code proved is
                # unproven (even if unrelated request figures coincidentally combine to it).
                direct = []
                for v in dict.fromkeys(figure_values(str(result))):
                    if float(v).is_integer() and abs(v) <= 10:
                        continue
                    if v in said and v not in self_proved and v not in tool_computed:
                        direct.append(compact_figure(v))
                only_from_earlier = [
                    f for f in unproved_alone
                    if " = " not in f and f not in (figures or [])
                ]
                earlier_figures = (direct or only_from_earlier)[:self.MAX_UNGROUNDED_FIGURES]
                if alone is None or unproved_alone or earlier_figures:
                    figures_follow = False
            if earlier_figures:
                # Never vouch for equations built on unproven earlier-agent figures
                # (directly or transitively): printing ARITHMETIC CHECKED BY CODE right
                # below FIGURES FROM OTHER AGENTS directly contradicted J-4.
                unproven_vals = set(figure_values(" ".join(str(f) for f in earlier_figures)))
                req_vals = set(figure_values((self.spec or {}).get("raw_text") or ""))
                if derivations and unproven_vals:
                    kept = list(derivations)
                    while True:
                        next_kept = []
                        grew = False
                        for d in kept:
                            lhs_val, _, rhs_expr = d.partition(" = ")
                            if (set(figure_values(lhs_val)) | set(figure_values(rhs_expr))) & unproven_vals:
                                before = len(unproven_vals)
                                unproven_vals |= {
                                    v for v in figure_values(lhs_val)
                                    if v not in req_vals and not (float(v).is_integer() and abs(v) <= 10)
                                }
                                grew = grew or len(unproven_vals) > before
                            else:
                                next_kept.append(d)
                        kept = next_kept
                        if not grew:
                            break
                    derivations = kept
                self.colony.record_verdict("report_on_unproven_figures")
                print(f"  [earlier-figures] {agent_id}/{task_id}: {', '.join(earlier_figures)} "
                      f"only from an earlier result (told to the critique).")
            tool_out_critique = self._tool_output_for_critique(
                tool_holder, result, agent_id, task_id)
            tool_code_critique = self._tool_code_for_critique(tool_holder)
            entity_note = ""
            if (
                self._entity_note_enabled()
                and supplies_data
                and request_labels
            ):
                task_node = self.task_graph.tasks.get(task_id)
                task_node_desc = (
                    getattr(task_node, "description", "")
                    or getattr(agent_node, "task", "")
                )
                is_subtask = bool(
                    task_node is not None and (
                        getattr(task_node, "parent_task_id", None) is not None
                        or (self.root_task_id is not None and task_id != self.root_task_id)
                    )
                )
                task_spec_arg = (
                    {"description": task_node_desc, "is_subtask": is_subtask}
                    if task_node is not None else task_node_desc
                )
                entity_note = self._missing_request_entity_note(
                    result, task_spec_arg, request_labels, tool_code=tool_code_critique or ""
                )
            # PATCH 81: a printout that only echoes a typed-in figure is no evidence.
            # "Given" is what _ungrounded_figures counts as source: the full
            # request (uncapped), the goal, this task's description and the
            # accepted results it builds on.
            literal_note = typed_literal_note(
                result, tool_code_critique, tool_out_critique,
                self._given_text_for_literals(task_id))
            false_note = self._false_equation_note(str(result)) if supplies_data else ""   # J-9
            subtotal_note = self._omitted_subtotal_note(str(result)) if supplies_data else ""
            if false_note:
                figures_follow = False   # never "every figure checked out" beside it
                self.colony.record_verdict("report_equation_false")
                print(f"  [false-equation] {agent_id}/{task_id}: {false_note} (told to the critique).")
            if subtotal_note:
                figures_follow = False
                self.colony.record_verdict("report_subtotal_omitted")
                print(f"  [subtotal-check] {agent_id}/{task_id}: {subtotal_note} (told to the critique).")
            code_note = "; ".join(n for n in (false_note, subtotal_note, entity_note, literal_note) if n)
            report_key = (" ".join(str(result).split()), str(tool_out_critique or ""), str(tool_code_critique or ""))
            verdict = ({"verdict": "warn", "tier": 2, "resubmission": True,
                        "reason": "identical REPORT resubmitted after a WARN"}
                       if previous_warned is not None and previous_warned == str(result)
                       else None) or self._root_gate_verdict(task_id) or self._same_report_verdict(
                task_id, report_key) or self.judge.decide(
                agent_node,
                output=result,
                output_type="text",
                output_embedding=output_embedding,
                target_embedding=target_embedding,
                # A8 STEP 2, re-enabled: tier 1 now closes the empty-answer
                # hole (see judge.fast_check), so a REPORT reaching
                # deep_critique is no longer a bare heading/colon/placeholder
                # by construction. Tools are enabled again (see
                # _run_live_agents's available_tools). Tier-3 note: if deep_critique itself is still
                # blocking subtask completion, the tier3_accept/tier3_reject
                # counters below will now actually populate and show it.
                needs_deep_check=True,
                # PATCH 8. Tier 3 judged against agent.task and nothing else,
                # so an ISBN-deduplication answer to an ISBN-deduplication
                # subtask was correctly scored as fully on-topic -- the
                # critique had no way to see that the subtask itself did not
                # belong to this project. The goal goes in as context for one
                # added question; the other three stay about agent.task.
                # goal_embedding is measure-only (see judge.decide): it
                # annotates a tier-2 verdict the task-level score already
                # reached, and gates nothing.
                # J-16: the request itself, as the agents see it. The goal line is cut at 600
                # characters or reworded: the judge then rejected right answers for using
                # facts it had not been shown.
                project_goal=self._request_text() or self._project_goal_text(),
                goal_embedding=self.colony.goal_embedding,
                # PATCH 41. WARNs this task drew on EARLIER agents; the
                # judge adds the current agent's own warning_count.
                prior_warnings=max(0, getattr(self, "task_warn_counts", {}).get(task_id, 0)
                                   - int(getattr(agent_node, "warning_count", 0) or 0)),
                ungrounded_figures=figures or [],
                labelled_estimates=estimates or None,
                figures_follow=figures_follow,
                derivations_checked=derivations or None,
                request_labels=request_labels,
                # Evaluated only when decide is actually called.
                tool_output=tool_out_critique,
                critique_check=((lambda reason, _tid=task_id, _to=tool_out_critique:
                                 self._critique_unfounded(reason, result, task_id=_tid, tool_output=_to))
                                if supplies_data else None),
                **({"code_note": code_note} if code_note else {}),
                # P3 (v2): what the output builds on, shown to the critique,
                # and the code behind a printout (gate run T4-01 shipped a
                # printed 706 from code that set p, q = 3, 5 for 3/5, 2/5).
                **({"built_on": self._built_on_results(task_id, output=result),
                    "earlier_figures": earlier_figures, "tool_code": tool_code_critique}
                   if serving.is_v2() else {}),
            )

            if task_id == self.root_task_id:
                # PATCH 78: the guard protects only a root answer the critique passed
                # (PATCH 68's root gate accepts the roll-up unchecked, tier 0).
                self._root_answer_critiqued = (verdict.get("tier") == 3
                                               and verdict.get("verdict") == "promote")
            # J-6. No ruling is not a reject: it stops the REPORT, but is counted
            # and worded as its own outcome everywhere below.
            no_verdict = bool(verdict.get("no_verdict"))
            ruling = ("no verdict" if no_verdict else
                      "accepted" if verdict.get("verdict") == "promote" else "rejected")
            if (verdict.get("tier") == 3 and ruling == "rejected" and task_id
                    and not verdict.get("same_report")):
                self.rejected_reports.setdefault(task_id, {})[report_key] = {
                    k: verdict.get(k) for k in ("reason", "full_reason")}
            for c in verdict.get("critiques") or ():
                if c.get("asked_again"):
                    self.colony.record_verdict("tier3_asked_again")
                # One line, uncut: the shown reason is capped and can lose the ruling.
                print(f"  [judge-full] {agent_id}/{task_id}: " + json.dumps(
                    {k: c.get(k) for k in ("verdict", "asked_again", "added", "capped", "tokens", "critique")},
                    ensure_ascii=False))

            if literal_note and verdict.get("tier") == 3 and not verdict.get("same_report"):   # PATCH 81: the critique saw it
                self.colony.record_verdict("tool_typed_literal")
                print(f"  [typed-literal] {agent_id}/{task_id}: {literal_note} "
                      f"({ruling}, PATCH 81).")

            # PATCH 71. A reject whose ground code found false, critiqued once more.
            recheck = verdict.get("arith_recheck") if verdict.get("tier") == 3 else None
            if recheck:
                self.colony.record_verdict("tier3_arith_recheck")
                if recheck["verdict"] == "accept":
                    self.colony.record_verdict("tier3_arith_recheck_accept")
                print(f"  [arith-recheck] {agent_id}/{task_id}: critique ground unfounded "
                      f"({recheck['note']}) -- re-critiqued: {recheck['verdict']} (PATCH 71).")
                # The first critique's call; the tier-3 debit below covers the second.
                recheck_cost = max(1, int(recheck.get("first_reason_chars", 0)) // 100)
                self.colony.debit_energy(agent_id, recheck_cost, category="tier3_recheck")

            # PATCH 69, MEASURE-ONLY. Every figure checked out and the critique
            # rejected on arithmetic of its own. Counted, not overruled: when
            # both sides use derivable numbers (a wrong 900 x 45 against a
            # right 900 x 50) this cannot tell which side is right.
            if (verdict.get("tier") == 3 and verdict.get("verdict") == "execute"
                    and not no_verdict and figures_follow and not verdict.get("same_report")
                    and self._critique_disputes_arithmetic(verdict.get("reason"), result)):
                self.colony.record_verdict("tier3_arith_dispute")
                print(f"  [arith-dispute] {agent_id}/{task_id}: every figure in the REPORT "
                      f"checked out and the critique rejected on its own arithmetic "
                      f"(PATCH 69, measure-only -- reject kept).")

            if verdict.get("tier") == 3 and verdict.get("ungrounded_figures"):
                rejected = ruling == "rejected"
                self.colony.record_verdict("tier3_ungrounded_shown")
                if rejected:
                    self.colony.record_verdict("tier3_ungrounded_reject")
                print(f"  [ungrounded figures] {agent_id}/{task_id}: critique shown "
                      f"{verdict['ungrounded_figures']} -- "
                      f"{ruling} (PATCH 62).")

            if verdict.get("tier") == 3 and verdict.get("labelled_estimates"):
                rejected = ruling == "rejected"
                self.colony.record_verdict("tier3_estimates_shown")
                if rejected:
                    self.colony.record_verdict("tier3_estimates_reject")
                print(f"  [estimates] {agent_id}/{task_id}: labelled estimate(s) shown to "
                      f"the critique: {verdict['labelled_estimates']} -- "
                      f"{ruling} (PATCH 77).")

            if verdict.get("floor_escalated"):
                # PATCH 79: a short answer under the drift floor, critiqued instead of killed.
                self.last_warned_report.pop(agent_id, None)
                if not no_verdict:
                    self.colony.record_verdict("drift_floor_escalated_accept" if ruling == "accepted"
                                               else "drift_floor_escalated_reject")
                print(f"  [drift-floor] {agent_id}/{task_id}: short answer at similarity "
                      f"{verdict.get('similarity'):.3f} sent to the deep critique instead of "
                      f"being executed ({ruling}) (PATCH 79).")
            elif verdict.get("escalated"):
                self.last_warned_report.pop(agent_id, None)
                self.colony.record_verdict("warn_escalated")
                if not no_verdict:
                    self.colony.record_verdict("warn_escalated_accept" if ruling == "accepted"
                                               else "warn_escalated_reject")
                sim = verdict.get("similarity")
                print(f"  [warn-escalate] {agent_id}/{task_id}: similarity "
                      f"{sim:.3f} after an earlier WARN on this task -- sent to "
                      f"the deep critique instead of warning again "
                      f"({ruling}).")

            if verdict.get("tier") == 3 and not verdict.get("same_report"):
                critique_cost = max(1, len(str(verdict.get("reason", ""))) // 100)
                self.colony.debit_energy(agent_id, critique_cost, category="tier3_critique")
                print(f"  [judge tier-3 cost] agent={agent_id} deep_critique "
                      f"debited {critique_cost} energy (previously untracked).")

                # Step 1: count the tier-3 split explicitly. decide() maps
                # deep_critique's accept -> "promote" and reject ->
                # "execute", so the tier-3 verdict has to be read back off
                # that mapping here. Without this the accept rate is only
                # inferrable by eyeballing log lines; with it, the final
                # report states it as a number.
                self.colony.record_verdict(
                    "tier3_no_verdict" if no_verdict else
                    "tier3_accept" if verdict["verdict"] == "promote" else "tier3_reject"
                )

        if verdict["verdict"] == "warn":
            if verdict.get("resubmission"):
                print(f"  [resubmission] {agent_id}/{task_id}: {verdict['reason']} "
                      f"-- not judged (PATCH 41).")
            else:
                print(f"Judge WARN on {agent_id}/{task_id}: {verdict['reason']}")
            if not verdict.get("resubmission"):  # PATCH 41: not a new WARN
                self.colony.record_verdict("judge_warn")
                counts = self.__dict__.setdefault("task_warn_counts", {})
                counts[task_id] = counts.get(task_id, 0) + 1

            # A WARN is a non-terminal cycle by the same definition the agent
            # already applies to THINK: nothing finished and it is going back
            # around. This was the one decision point in the system that
            # counted nothing -- a task has respawn_counts, an agent has
            # non_terminal_cycles, a WARN had neither -- so REPORT -> WARN ->
            # REPORT ran for as long as the wording kept changing, and at full
            # price: report() clears the KV cache, and think() resets
            # _total_generated whenever the cache is None, so
            # MAX_TOTAL_THINK_TOKENS restarted on every pass instead of
            # bounding the loop. Charging the cycle puts the loop under the
            # per-agent cap that already exists rather than adding another.
            live_agent = self.live_agents.get(agent_id)
            if live_agent is not None:
                was_capped = live_agent.cycles_capped
                live_agent.non_terminal_cycles += 1
                # The same tally _run_live_agents keeps when run() crosses the
                # cap, repeated here because a WARN crosses it OUTSIDE run():
                # the branch below respawns the agent in this same call, so
                # _run_live_agents never sees a capped agent and the ledger
                # reported zero agents reaching a cap that had just cut four
                # warn loops. Guarded the same way it is there, so an agent
                # that already capped on a THINK is not counted twice.
                if live_agent.cycles_capped and not was_capped:
                    self.colony.record_verdict("cycle_cap_reached")

            # A WARN sends the agent back to try again. If it comes back with
            # a byte-identical REPORT, it is not converging -- it has already
            # shown it will re-derive the same string, and a third strike
            # spent to arrive at the same place is a wasted cycle (observed:
            # one agent burning two WARNs on one identical string). Skip
            # straight to the respawn the strikes would have produced.
            previous = self.last_warned_report.get(agent_id)
            if previous is not None and previous == str(result):
                print(f"  [warn-short-circuit] {agent_id} REPORTed a "
                      f"byte-identical result after a WARN -- respawning now "
                      f"instead of spending another strike on the same string.")
                if agent_node is not None:
                    agent_node.fail_reason = (
                        "Previous attempt was REJECTED: you submitted exactly "
                        "the same REPORT twice after being asked to revise it. "
                        "Repeating the same output is not a revision -- change "
                        "the approach, not the wording."
                    )
                self.last_warned_report.pop(agent_id, None)
                role = getattr(agent_node, "role", "worker") if agent_node else "worker"
                parent_id = getattr(agent_node, "parent_id", None) if agent_node else None
                self._kill_and_respawn(agent_id, task_id, role, parent_id, verdict=verdict)
                return

            # Out of cycles and still not accepted. Sending it back again is
            # what made this a loop rather than a retry: the cap narrows
            # decide() to REPORT/DIE, but REPORT is exactly what a WARN
            # answers, so a capped agent kept re-REPORTing with its counter
            # climbing past the cap and nothing reading it. A WARN at the cap
            # is an EXECUTE in everything but name -- routed the same way,
            # which is also the only path that consults MAX_TASK_ATTEMPTS.
            if live_agent is not None and live_agent.cycles_capped:
                self.colony.record_verdict("warn_cycle_cap_respawn")
                print(f"  [warn-cycle-cap] {agent_id} spent its "
                      f"{live_agent.non_terminal_cycles} cycles without an "
                      f"accepted REPORT -- respawning instead of warning again.")
                if agent_node is not None:
                    agent_node.fail_reason = (
                        "Previous attempt was REJECTED: review sent your REPORT "
                        "back to be revised and you ran out of attempts without "
                        "an acceptable answer. Do not restate the task or pad "
                        "the result -- give the answer itself."
                    )
                self.last_warned_report.pop(agent_id, None)
                role = getattr(agent_node, "role", "worker") if agent_node else "worker"
                parent_id = getattr(agent_node, "parent_id", None) if agent_node else None
                self._kill_and_respawn(agent_id, task_id, role, parent_id, verdict=verdict)
                return

            # The task's cumulative energy, checked before the agent is let
            # back around. A WARN is the one decision point that continues an
            # agent without routing through _kill_and_respawn, so this loop --
            # REPORT -> WARN -> REPORT, each pass paying for a full cycle plus
            # the judge's own tier-3 critique -- is how a task crossed its
            # ceiling mid-agent with no respawn boundary to be caught at,
            # as task_ac3e5d85 did. Reproduced in
            # test_the_warn_loop_is_stopped_mid_agent_not_at_the_respawn_boundary:
            # without this check the loop ran to 106 against a ceiling of 81
            # and was closed by the respawn-time check, as before.
            # Placed after the short-circuit and cycle-cap branches above so
            # their _kill_and_respawn keeps its own precedence (success cache,
            # then attempt cap, then ceiling), and after the judge has ruled,
            # so the REPORT being abandoned is one already rejected -- and one
            # already recorded in last_partial_result, so it is salvaged for
            # the parent rather than discarded.
            if self._enforce_task_energy_ceiling(agent_id, task_id):
                return

            # Now that these passes are counted, they have to be worth
            # spending: the agent was previously re-ticked with no idea a WARN
            # had happened at all -- same prompt, same fail_reason, one more
            # sentence of its own thoughts -- so it re-derived the same answer
            # and burned the cycle for nothing. One clause, prefixed as a
            # verdict, is the same shape the EXECUTE branch below uses, and
            # for the same reason: judge prose at full length reads as more of
            # the agent's own reasoning rather than as a ruling on it.
            if agent_node is not None:
                warn_text = first_clause(
                    _dedupe_repeated_sentences(str(verdict.get("reason", ""))),
                    max_chars=120,
                )
                agent_node.fail_reason = (
                    f"SENT BACK BY REVIEW -- {warn_text}" if warn_text else
                    "SENT BACK BY REVIEW -- your last REPORT was not accepted."
                )

            if task_id:
                self.task_had_rejection.add(task_id)
            self.last_warned_report[agent_id] = str(result)
            return

        if verdict["verdict"] == "execute" and verdict.get("no_verdict"):
            # J-6. Nobody found an error, so the replacement is told exactly that;
            # _retire_agent and _kill_and_respawn store no lesson or failed outcome.
            print(f"Judge NO VERDICT on {agent_id}/{task_id}: {verdict['reason']}")
            if agent_node is not None:
                agent_node.fail_reason = (
                    "NOT REVIEWED -- the reviewer of the previous attempt never gave a "
                    "verdict, so no error was found in it. Work the task out afresh.")
            role = getattr(agent_node, "role", "worker") if agent_node else "worker"
            parent_id = getattr(agent_node, "parent_id", None) if agent_node else None
            count_attempt = True
            if task_id:
                nv = self.no_verdict_counts.get(task_id, 0)
                if nv < self.MAX_NO_VERDICT_RETRIES:
                    self.no_verdict_counts[task_id] = nv + 1
                    self.colony.record_verdict("no_verdict_respawn_uncounted")
                    count_attempt = False
            self._kill_and_respawn(agent_id, task_id, role, parent_id, verdict=verdict,
                                   count_attempt=count_attempt)
            return

        if verdict["verdict"] == "execute":
            if task_id:
                self.task_had_rejection.add(task_id)
            print(f"Judge EXECUTE on {agent_id}/{task_id}: {verdict['reason']}")

            # Compute code-verified correction before PATCH 74 drops sentences that
            # happen to mention an unverified intermediate step in the same sentence.
            correction = self._checked_correction(verdict, result) if agent_node is not None else ""

            # PATCH 74. The respawn hint and the ghost lesson get the reason
            # without the critique's own equations that the REPORT does not
            # bear out (run 23: "900*45=40,500" spread into the final
            # answer). The copy goes down to _retire_agent's ghost write.
            told = verdict.get("reason", "")
            if verdict.get("tier") == 3:
                # J-15: the note is picked from the whole critique, same filter.
                told, hidden = self._drop_unverified_judge_equations(
                    verdict.get("full_reason") or verdict.get("reason"), result)
                if hidden and not complaint_clause(told):
                    told = "the reviewer disputed the arithmetic."
                lesson, dropped = self._drop_unverified_judge_equations(
                    verdict.get("reason"), result)
                if dropped:
                    print(f"  [ghost] {agent_id}: dropped {dropped} judge equation(s) "
                          f"not in the REPORT from the lesson (PATCH 74).")
                    verdict = dict(verdict, reason=lesson)

            if agent_node is not None:
                # The critique used to be pasted in at up to 400 chars of the
                # judge's own flowing prose. Sitting in the next prompt a few
                # lines above "Your Previous Thoughts", prose of that length
                # and register is indistinguishable from the agent's own
                # reasoning -- so the model did not act on it as a verdict, it
                # continued it as thought. One clause, prefixed as a verdict,
                # cannot be read that way. J-15: the clause that says what is
                # wrong, not the opening one.
                agent_node.fail_reason = self._format_reject_fail_reason(
                    told, correction, tier3=(verdict.get("tier") == 3))
                if verdict.get("tier") == 3:
                    print(f"  [retry-note] {agent_id}/{task_id}: {agent_node.fail_reason}")

            role = getattr(agent_node, "role", "worker") if agent_node else "worker"
            parent_id = getattr(agent_node, "parent_id", None) if agent_node else None
            self._kill_and_respawn(agent_id, task_id, role, parent_id, verdict=verdict)
            return

        # Accepted. This `result` becomes the canonical one: stored, set on
        # the task node, sent to the parent, written to the success cache,
        # and read by every dependent sibling. The dedupe and report-trim
        # above only shaped what the judge read. A tail like "Exactly five.
        # Done." or a sentence that started looping survived both, got
        # accepted, and went everywhere from here. Scrubbing once, before
        # any of those consumers, follows judge.py's rule that every
        # consumer gets clean text from the origin. A success-cache hit in
        # _kill_and_respawn re-promotes a value written below, so it is
        # covered without a check of its own.
        result = self._scrub_result(result, "promotion", task_id=task_id)

        print(
            f"SUBTASK COMPLETE: {agent_id}/{task_id} -- "
            f"\"{self.task_graph.tasks.get(task_id).description if self.task_graph.tasks.get(task_id) else '?'}\" "
            f"-- verdict={verdict['verdict']} ({verdict.get('reason', 'no judge configured')})"
        )

        # The ceiling, checked after judging. A REPORT cycle is exempt from
        # the per-cycle check so a possibly-good result reaches the judge
        # instead of being thrown away unread -- which leaves this, the
        # promotion, as the one exit from that exemption with no check at
        # all (the tier-3 critique above is billed on this same path). The
        # result has been produced and accepted, so abandoning it now would
        # waste finished work; it is kept, and the overrun recorded instead.
        overrun = self._task_energy_overrun(task_id)
        if overrun is not None:
            spent, ceiling = overrun
            self.completed_over_ceiling[task_id] = (spent, ceiling)
            print(f"  [energy-ceiling] {agent_id} completed task {task_id} at "
                  f"{spent} energy against a ceiling of {ceiling} -- result "
                  f"kept, flagged as completed over ceiling.")

        unblocked = self.task_graph.complete_task(task_id)
        self._refresh_unblocked_agents(unblocked)
        self.colony.store_result(task_id, result)

        task_node = self.task_graph.tasks.get(task_id)
        if task_node:
            task_node.result = result

        # PATCH 57. A promoted agent is finished: drop it from live_agents
        # and free its KV cache. Run 19 ended with all 5 promoted agents
        # still live (reserved VRAM 4.8 -> 6.3 GB). Not _retire_agent: that
        # writes a failure ghost and unregisters the agent, which is for an
        # agent that died. The colony registry keeps it for the ledger.
        self.last_warned_report.pop(agent_id, None)
        self._latent_step_energy_rem.pop(agent_id, None)
        finished = self.live_agents.pop(agent_id, None)
        self._record_agent_think_stats(finished)
        if self.memory_pool is not None:
            if (
                finished is not None
                and getattr(finished, "latent_mem", None) is not None
                and task_id != self.root_task_id
            ):
                mem_to_pool = finished.latent_mem
                finished.latent_mem = None
                finished._latent_last_h = None
                finished._latent_last_logits = None
                if getattr(mem_to_pool, "slots", 0) <= 0:
                    latent_bridge.AgentMemoryBridge.free(mem_to_pool)
                else:
                    pool_parent = self._pool_parent_key(
                        task_node, getattr(finished, "parent_id", None)
                    )
                    try:
                        self.memory_pool.put(task_id, mem_to_pool, parent_id=pool_parent)
                    except Exception:
                        latent_bridge.AgentMemoryBridge.free(mem_to_pool)
            self.memory_pool.release_children(task_id)
            if agent_id:
                self.memory_pool.release_children(agent_id)
            if task_id == self.root_task_id:
                self.memory_pool.clear()
        if finished is not None:
            finished.KV_Cache = None
            finished.last_hidden_state = None
            try:  # same release _retire_agent does, so reserved VRAM drops too
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        # Thread results and latent handoff IDs after pooling `task_id`'s memory
        # so `self.memory_pool.has(task_id)` is already True for unblocked siblings.
        self._thread_results_to_unblocked_dependents(task_node)

        # Root completion check
        if task_id == self.root_task_id:
            print("Root task completed! Triggering Synthesizer...")
            if self.root_role == "executor":
                # G4's executor path: the root answered in person and has no
                # children for the synthesizer to combine -- its REPORT is
                # the answer.
                final_answer = result
            elif self.synthesizer is not None:
                goal_text = self._synthesis_problem_text()
                try:
                    final_answer = self.synthesizer.run(
                        self.colony, self.task_graph, goal_text,
                        root_task_id=self.root_task_id,
                        # PATCH 75: the "Not completed:" line follows the banner's list.
                        abandoned_ids=set(self._unanswered_abandoned()),
                    )
                    # PATCH 78: the rewrite may not change the root's settled answer.
                    kept_reason = None
                    if getattr(self, "_root_answer_critiqued", False):
                        final_answer, kept_reason = keep_root_answer(final_answer, result)
                    # Read by terminate()'s partial banner: True when this answer
                    # is a synthesis, not the root agent's raw REPORT. Set after
                    # the guard so an exception cannot leave it claiming one.
                    self._final_spec_synthesized = kept_reason is None
                    if kept_reason is not None:
                        self.synthesizer._record_trim("root_answer_kept")
                        self.colony.record_verdict("synthesis_root_answer_kept")
                        print(f"  [synthesis-guard] synthesis changed the root's answer "
                              f"({kept_reason}) -- shipping the root's REPORT instead (PATCH 78).")
                except Exception:
                    print(f"Warning: Synthesizer failed on root completion -- "
                          f"falling back to the raw agent result instead of crashing.\n"
                          f"{traceback.format_exc()}")
                    final_answer = result
            else:
                final_answer = result
            self.colony.results["final_spec"] = final_answer
            self.colony.update_status(agent_id, "completed")
            return

        # FIX (smaller #1): the old fallback
        # `... if agent_node else payload.get("parent_id")` could never fire
        # -- the next line already required `agent_node` truthy regardless.
        # Simplified to be honest about that instead of carrying dead code.
        # If you actually want the payload fallback to work, loosen the
        # `if agent_node and parent_id:` gate below to `if parent_id:`.
        parent_id = getattr(agent_node, 'parent_id', None) if agent_node else None

        # This child just genuinely completed -- a real fan-out slot under
        # its direct decomposer parent opened up. Drain one queued overflow
        # subtask into it only when this task was its direct child.
        if self._is_direct_child_of_parent(task_node, parent_id):
            self._drain_pending_overflow(parent_id)
        self._notify_borrowers(task_id, result)

        if agent_node and parent_id:
            self.messenger.push_event(
                "parent_notification",
                "orchestrator",
                {"parent_id": parent_id, "child_id": agent_id, "task_id": task_id,
                 "result": result}
            )

        self.colony.update_status(agent_id, "completed")

        # "promote"/"pass" from judge.decide is an accepted REPORT. The "no
        # judge configured" default is only an acceptance when there really
        # is no judge; with a judge and no agent node, nothing ruled on it.
        unjudged = self.judge is not None and agent_node is None
        self._write_cache_outcome(task_node, task_id, result,
                                  "unjudged" if unjudged else CACHE_OUTCOME_ACCEPTED)

    @staticmethod
    def _cache_outcome(verdict: Optional[Dict[str, Any]]) -> str:
        """Failure outcome a _kill_and_respawn records in the success cache.
        verdict is None only for a DIE: nothing sets judge_verdict."""
        if verdict is None:
            return "die"
        if verdict.get("verdict") == "warn":
            return "warn_exhausted"
        tier = verdict.get("tier")
        if tier == 3:
            return "tier3_reject"
        if tier in (1, 2):
            return f"tier{tier}_execute"
        return "structural_reject"  # software framing / root structural

    def _write_cache_outcome(self, task_node, task_id, result, outcome: str):
        """Every terminal outcome goes into the success cache with its
        outcome recorded. Only CACHE_OUTCOME_ACCEPTED is ever served; a
        negative entry carries no result, so there is nothing in it to serve."""
        if self.memory_store is None or task_node is None:
            return
        accepted = outcome == CACHE_OUTCOME_ACCEPTED
        try:
            self.memory_store.write("success", task_node.description, {
                "result": result if accepted else None,
                "task_id": task_id,
                "outcome": outcome,
            })
        except Exception:
            print(f"Warning: failed writing success cache for {task_id}:\n"
                  f"{traceback.format_exc()}")
            return
        self.colony.record_verdict(
            "cache_write_positive" if accepted else f"cache_write_negative_{outcome}")

    def handle_failure(self, event: Event):
        """EXECUTE: Harvest context, kill agent, and respawn a smarter version."""
        payload = event.payload
        agent_id = event.from_agent
        task_id = payload.get("task_id")
        role = payload.get("role") or "worker"
        parent_id = payload.get("parent_id")
        verdict = payload.get("judge_verdict")
        if payload.get("tool_cap_fallback"):
            self.colony.record_verdict("tool_cap_fallback_hit")

        die_text = payload.get("result", "") or ""
        # A DIE's text becomes the dead agent's fail_reason (Agent.die), and
        # extract_agent_ghost hands that to the respawn as ghost context. So
        # a "TASK TOO LARGE: split into scheduler.py, scorer.py, ..." would
        # seed the replacement decomposer with the very software breakdown
        # it should not make. With the "block" lever on, the reason is
        # replaced by a plain note before the respawn reads it; the DIE
        # itself (and the TASK TOO LARGE re-plan below) still proceeds.
        software_reason = self._software_framing_reason(die_text)
        if software_reason is not None:
            self.colony.record_verdict("software_framing_die_detected")
            dead_node = self.colony.get_agent(agent_id)
            if "block" in self.framing_levers and dead_node is not None:
                self.colony.record_verdict("software_framing_die_scrubbed")
                too_large = die_text.startswith("TASK TOO LARGE:")
                dead_node.fail_reason = (
                    f"Previous attempt DIED{' (task too large)' if too_large else ''}. "
                    f"Its stated reason {_without_quoted_example(software_reason)} "
                    f"and was withheld, "
                    f"because this project never asked for software. Treat "
                    f"the task as decisions, lists, plans or writing, in "
                    f"plain sentences."
                )
                print(f"  [software-framing] DIE from {agent_id} {software_reason} "
                      f"-- withheld from the respawn's ghost context.")
            else:
                print(f"  [software-framing] DIE from {agent_id} {software_reason} "
                      f"(block lever off).")
        too_deep = False
        if verdict is None and role == "executor" and die_text.startswith("TASK TOO LARGE:"):
            dead = self.colony.get_agent(agent_id)
            dead_generation = (dead.generation if dead is not None
                               else self._task_depth(task_id))
            # An executor root (G4) is not converted either: it would turn
            # the executor path into a full colony.
            executor_root = self.root_role == "executor" and task_id == self.root_task_id
            if executor_root or not may_convert_to_decomposer(dead_generation):
                # D4. Converting here would put the decomposer's children past
                # MAX_AGENT_GENERATION. The prompt does not offer TASK TOO
                # LARGE at this depth, so this is the safety net: respawn an
                # executor told to answer in one pass.
                too_deep = True
                if dead is not None:
                    dead.fail_reason = (
                        "Previous attempt said the task was too large, but this "
                        "task is answered by one executor and is not split. "
                        "Answer it directly in one pass."
                        if executor_root else
                        "Previous attempt said the task was too large, but the "
                        "colony is already at its maximum depth and cannot split "
                        "it further. Answer the task directly in one pass.")
                self.colony.record_verdict("executor_root_conversion_refused" if executor_root
                                           else "depth_conversion_refused")
                print(f"  [depth] {agent_id} (generation {dead_generation}) said "
                      f"TASK TOO LARGE at the depth cap -- respawning as an "
                      f"executor, not converting.")
        converting_to_decomposer = (
            verdict is None and role == "executor" and not too_deep
            and die_text.startswith("TASK TOO LARGE:")
        )

        count_attempt = True
        if payload.get("derived_subtask_rejection") and task_id:
            rejections = self.derived_rejection_counts.get(task_id, 0)
            if rejections < self.MAX_DERIVED_REJECTIONS:
                self.derived_rejection_counts[task_id] = rejections + 1
                self.colony.record_verdict("derived_subtask_respawn_uncounted")
                count_attempt = False

        self._kill_and_respawn(agent_id, task_id, role, parent_id, verdict=verdict,
                               count_attempt=count_attempt,
                               converting_to_decomposer=converting_to_decomposer)

    def _judge_equation_holds(self, claim, stated, report_claims):
        """J-8. True when a judge's own equation may go into a lesson: the
        arithmetic is right, every operand is the request's or the REPORT's,
        none is a per-person rate (code cannot see who was left out: "900 * 45"
        without the 5 teachers, run 23), and the REPORT has no right equation
        of its own on the same numbers (code cannot say which one is meant)."""
        operands = claim[2]
        if self._claim_right(claim) is None:
            return False
        request = (getattr(self, "spec", None) or {}).get("raw_text") or ""
        if not set(operands) <= stated | set(figure_values(request)):
            return False
        labels = request_figure_labels(request)
        if any(self._PER_PERSON_RATE_RE.search(labels.get(v, "")) for v in operands):
            return False
        return not any(set(operands) & set(c[2]) and self._claim_right(c) is not None for c in report_claims)

    @staticmethod
    def _format_reject_fail_reason(reason, correction="", tier3=True):
        """Build agent_node.fail_reason for a reject so `Checked by code:`
        never gets silently dropped by Agent.GHOST_REASON_MAX_CHARS (300).
        Tier-3 prose critiques go through complaint_clause (J-15); Tier-1/2
        machine error strings keep their first clause verbatim."""
        budget = Agent.GHOST_REASON_MAX_CHARS
        raw = str(reason or "")
        raw = _dedupe_repeated_sentences(raw, max_chars=len(raw) + 1)   # uncut: J-15
        pick = complaint_clause if tier3 else first_clause
        critique_text = pick(raw)
        head = "REJECTED BY REVIEW -- "
        base = (
            f"{head}{critique_text}"
            if critique_text else
            "REJECTED BY REVIEW -- output did not satisfy the subtask."
        )
        corr = " ".join(str(correction or "").split()).rstrip(".")
        if not corr:
            return base if critique_text else base[:-1] + "; the reviewer did not say why."
        suffix = f"Checked by code: {corr}."

        def _join(prefix_text):
            p = prefix_text.rstrip(". ")
            sep = " " if p.endswith(("!", "?")) else ". "
            return f"{p}{sep}{suffix}"

        full = _join(base)
        if len(full) <= budget:
            return full
        room = budget - len(head) - 2 - len(suffix)
        if room >= 20 and raw:
            short = pick(raw, max_chars=room, **({"joined_chars": room} if tier3 else {})).rstrip(". ")
            if len(short) > room:
                short = short[:room].rsplit(" ", 1)[0].rstrip(",;:-. ") or short[:room].rstrip(". ")
            if short:
                full = _join(f"{head}{short}")
                if len(full) <= budget:
                    return full
        short_full = f"{head}{suffix}"
        if len(short_full) <= budget:
            return short_full
        # Extremely long equation: drop the repeated wrong LHS before dropping the true value.
        if ", but " in corr:
            tail = corr.split(", but ", 1)[1]
            cand = f"{head}Checked by code: {tail}."
            if len(cand) <= budget:
                return cand
            corr = tail
        if " = " in corr:
            rhs = corr.rsplit(" = ", 1)[1]
            keep = f" = {rhs}."
            lhs_room = budget - len(head) - len("Checked by code: ") - len("...") - len(keep)
            if lhs_room > 0:
                lhs = corr.rsplit(" = ", 1)[0][:lhs_room].rstrip()
                return f"{head}Checked by code: {lhs}...{keep}"
            return f"{head}Checked by code: result is {rhs}."[:budget]
        return short_full[:budget - 3].rstrip() + "..."

    @classmethod
    def _redoes_claim(cls, report_claim, judge_claim):
        """True when judge_claim evaluates the same expression (operand multiset,
        percent mode, and computed value) as report_claim."""
        if sorted(report_claim[2]) != sorted(judge_claim[2]) or bool(report_claim[4]) != bool(judge_claim[4]):
            return False
        rv = cls._percent_values(report_claim[0], report_claim[3], report_claim[2], report_claim[4])
        jv = cls._percent_values(judge_claim[0], judge_claim[3], judge_claim[2], judge_claim[4])
        return any(abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)) for a in rv for b in jv)

    @classmethod
    def _is_whole_rounding(cls, claim):
        """True when a non-integer calculation was rounded to a whole number
        within < 1 (e.g. '1,760 / 600 = 3 vans') -- a rounding choice, not a sum error."""
        lhs, claimed, operands, values, percent = claim
        if claimed.places != 0:
            return False
        return any(
            not float(v).is_integer() and abs(claimed - v) < 1
            for v in cls._percent_values(lhs, values, operands, percent)
        )

    def _checked_correction(self, verdict, report):
        """J-8. The right figure for a rejected REPORT, or "". The one clause the
        next agent gets usually stops before it ("...claims the sum is 1,400").
        Only what code computed: a false equation of the REPORT, else the judge's
        own equation if it redoes a non-right, non-whole-rounded sum of the REPORT
        and _judge_equation_holds. A true step of a wrong argument ("90 - 30 = 60")
        must not look vouched for."""
        if verdict.get("tier") != 3 or not (self.spec or {}).get("supplies_data"):
            return ""
        note = self._false_equation_note(str(report))
        if note:
            return note.replace("the OUTPUT", "the REPORT")
        stated = set(figure_values(str(report or "")))
        report_claims = self._arith_claims(report)
        for claim in self._arith_claims(verdict.get("reason")):
            matched = [c for c in report_claims if self._redoes_claim(c, claim)]
            if not matched:
                continue
            if any(self._claim_right(c) is not None or self._is_whole_rounding(c) for c in matched):
                continue
            if claim[1] not in stated and self._judge_equation_holds(claim, stated, matched):
                return f"{claim[0]} = {self._show_value(claim[1])}" + ("%" if claim[4] else "")
        return ""

    def _drop_unverified_judge_equations(self, reason, report):
        """PATCH 74. (reason without its unverified equations, number dropped).
        A sentence goes when it states an equation whose result the REPORT
        does not: "900*46=41400" against 45,000 is the judge's own arithmetic,
        and as a ghost lesson it taught the next agent the wrong figure.
        J-8. Unless code can vouch for it (see _judge_equation_holds): "the
        sum of 420 + 380 + 510 + 290 = 1600" against 800 is the correction
        the next agent needs."""
        text = str(reason or "")
        stated = set(figure_values(str(report or "")))
        report_claims = self._arith_claims(report)
        kept, dropped = [], 0
        # Abbreviation-aware ("= Rs. 40,500" is one sentence), per line.
        sentences = [s for line in text.strip().split("\n") for s in split_sentences(line)]
        for sentence in sentences:
            unread = []
            claims = self._arith_claims(sentence, unread)
            unverified = sum(1 for c in unread if c not in stated) + sum(
                1 for claim in claims if claim[1] not in stated
                and not self._judge_equation_holds(claim, stated, report_claims))
            if unverified:
                dropped += unverified
                continue
            kept.append(sentence)
        if not dropped:
            return text, 0
        return (" ".join(kept) or "the reviewer disputed the arithmetic."), dropped

    def _retire_agent(self, agent_id: str, task_id: Optional[str],
                      verdict: Optional[Dict[str, Any]] = None,
                      record_ghost: bool = True) -> dict:
        """Take an agent off the colony: ghost record, VRAM, registry.

        Extracted from _kill_and_respawn so the two ways an agent can be
        stopped -- respawned onto the same task, or stopped outright
        because its task is finished with -- tear it down identically.
        Returns the ghost context, which only the respawn path uses.
        """
        live_agent = self.live_agents.pop(agent_id, None)
        self._latent_step_energy_rem.pop(agent_id, None)
        self._record_agent_think_stats(live_agent)
        self.last_warned_report.pop(agent_id, None)

        # Overflow queued under this agent dies with it. It is keyed by
        # agent_id, so nothing else ever consumes it: a respawn on the same
        # task re-plans from k=0 under a new id, yet committed_energy kept
        # reserving every entry for the rest of the run, and a child of the
        # old agent completing would still drain one under a dead parent.
        dropped = self.pending_overflow.pop(agent_id, None)
        if dropped:
            print(f"  [admission] {agent_id} retired with {len(dropped)} queued "
                  f"overflow subtask(s) -- dropped, releasing their reservation.")
            for item in dropped:
                self._gate_description_embeddings.pop(item.get("task_id"), None)
                self.colony.record_verdict("overflow_dropped_parent_retired")

        if self.memory_store is not None and record_ghost and not (verdict or {}).get("no_verdict"):
            try:
                ghost_source = live_agent if live_agent is not None else self.colony.get_agent(agent_id)
                if ghost_source is not None:
                    record = ghost_extractor.extract(ghost_source, verdict)
                    self.memory_store.write("ghost", record.get("task", task_id or ""), record)
            except Exception:
                print(f"Warning: failed writing ghost record for {agent_id}:\n"
                      f"{traceback.format_exc()}")

        if live_agent is not None:
            release_fn = getattr(live_agent, "_release_latent_mem", None)
            if callable(release_fn):
                release_fn()
            live_agent.KV_Cache = None
            live_agent.last_hidden_state = None

        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        ghost_context = self.colony.extract_agent_ghost(agent_id)
        self.colony.unregister_agent(agent_id)
        return ghost_context

    def _note_root_cache_lookup(self, task_node, task_id: str) -> None:
        """Count a root cache lookup that was not served, and say whether an
        accepted entry WOULD have completed the root had it been.

        The probe is read-only -- get_success_cache queries the index and
        builds a result, writing nothing -- and it deliberately touches none
        of the cache's own counters: those belong to the serving path above,
        where they keep counting only lookups that could actually serve.
        """
        self.colony.record_verdict("root_cache_lookup_skipped")
        try:
            lookup = self.memory_store.get_success_cache(task_node.description,
                                                         task_id=task_id)
        except Exception:
            print(f"Warning: root success-cache probe failed for {task_id}:\n"
                  f"{traceback.format_exc()}")
            return
        hit = getattr(lookup, "hit", None)
        if hit is None or hit.get("outcome") != CACHE_OUTCOME_ACCEPTED:
            return
        self.colony.record_verdict("root_cache_hit_withheld")
        print(f"  [success-cache] {task_id} is the ROOT: an accepted entry "
              f"(donor {hit.get('task_id')}, score "
              f"{getattr(lookup, 'hit_score', 0.0):.2f}) would have completed it "
              f"-- withheld. The root is never completed from the cache.")

    def _measure_ghost_lessons(self, agent_id: str, task_id: str, task_node) -> None:
        """PATCH 33, MEASURE-ONLY: would the persistent ghost memory have had
        an earlier lesson for this respawn?

        Queries the ghost index with the task's description, keeps hits at
        or above GHOST_LESSON_THRESHOLD, and drops the ghost _retire_agent
        just wrote for agent_id -- a task must not "find" its own fresh
        death. Prints what it found and counts ghost_lessons_available /
        ghost_lessons_none. Nothing it finds reaches ghost_context or any
        prompt; injection is a later patch. Never raises.
        """
        query_ghosts = getattr(self.memory_store, "query_ghosts", None)
        if not callable(query_ghosts):
            return  # a store with no ghost index (test fakes): nothing to measure
        try:
            # One extra neighbour: the agent's own fresh ghost scores ~1.0
            # against its task and would otherwise take one of the slots.
            raw = query_ghosts(task_node.description, top_k=GHOST_LESSON_TOP_K + 1) or []
            hits = []
            for h in raw:
                meta = h.get("metadata") or {}
                if meta.get("agent_id") == agent_id:
                    continue
                if float(h.get("score", 0.0)) < GHOST_LESSON_THRESHOLD:
                    continue
                hits.append((float(h.get("score", 0.0)), meta))
            hits = hits[:GHOST_LESSON_TOP_K]
        except Exception:
            print(f"Warning: ghost read-back failed for {task_id}:\n"
                  f"{traceback.format_exc()}")
            return
        if not hits:
            self.colony.record_verdict("ghost_lessons_none")
            return
        self.colony.record_verdict("ghost_lessons_available")
        print(f"  [ghost-memory] {task_id}: {len(hits)} earlier failure(s) on similar tasks")
        for score, meta in hits:
            reason = " ".join(str(meta.get("failure_reason") or "").split())
            if len(reason) > 100:
                reason = reason[:97] + "..."
            print(f"      {score:.2f}  {meta.get('failure_type') or 'unknown'}  {reason!r}")

    def _kill_and_respawn(self, agent_id: str, task_id: Optional[str], role: str,
                           parent_id: Optional[str], verdict: Optional[Dict[str, Any]] = None,
                           count_attempt: bool = True,
                           converting_to_decomposer: bool = False):
        """
        Shared kill/ghost/respawn path used by both a self-reported DIE
        (handle_failure) and a judge-triggered EXECUTE (handle_completion).

        count_attempt=False is a respawn after a derived-subtask batch
        rejection (see MAX_DERIVED_REJECTIONS): no agent executed the task,
        so it neither spends an attempt nor records a failed outcome for
        the task in the success cache. The energy ceiling still applies.
        """
        ghost_context = self._retire_agent(agent_id, task_id, verdict)

        if not task_id:
            print(f"Agent {agent_id} failed with no task_id -- cannot respawn.")
            return

        task_node = self.task_graph.tasks.get(task_id)
        if count_attempt and not (verdict or {}).get("no_verdict"):   # J-6: nothing failed
            self._write_cache_outcome(task_node, task_id, None, self._cache_outcome(verdict))
        if (self.memory_store is not None and task_node is not None
                and task_id == self.root_task_id):
            # The root is never completed from the cache. Serving it here
            # would end the run on a donor task's answer with no synthesis at
            # all: handle_completion's root branch is the only caller of the
            # synthesizer and is not on this path, so
            # colony.results["final_spec"] stays empty and terminate() ships
            # the cached string whole. A root that fails, fails. This path
            # became reachable when the SPAWN-refusal fail branch started
            # routing a root whose subtasks all failed down the DIE path.
            self._note_root_cache_lookup(task_node, task_id)
        elif self.memory_store is not None and task_node is not None:
            lookup = self.memory_store.get_success_cache(task_node.description,
                                                         task_id=task_id)
            cached = getattr(lookup, "hit", None)
            negatives = getattr(lookup, "negative_count", 0)
            blocked = getattr(lookup, "cross_task_below_threshold", 0)
            if blocked:
                print(f"  [success-cache] {task_id}: {blocked} accepted entry(ies) "
                      f"from other tasks below the cross-task threshold -- not served. "
                      f"scores/donors={getattr(lookup, 'cross_task_blocked', [])}")
                self.colony.record_verdict("cache_cross_task_below_threshold")
            if negatives:
                print(f"  [success-cache] {task_id}: {negatives} failed outcome(s) on "
                      f"record for this subtask or a near match "
                      f"({getattr(lookup, 'negative_outcomes', {})}).")
            # Never complete a node off anything but an accepted entry,
            # whatever the store handed back.
            if cached is not None and cached.get("outcome") != CACHE_OUTCOME_ACCEPTED:
                cached = None
            if cached is None and negatives:
                self.colony.record_verdict("cache_miss_negative_match")
            if cached is not None:
                self.colony.record_verdict("cache_hit_served")
                if cached.get("task_id") != task_id:
                    self.colony.record_verdict("cache_hit_served_cross_task")
                print(f"Success cache hit for task {task_id} -- skipping respawn "
                      f"(donor {cached.get('task_id')}, score "
                      f"{getattr(lookup, 'hit_score', 0.0):.2f}).")
                unblocked = self.task_graph.complete_task(task_id)
                self._refresh_unblocked_agents(unblocked)
                cached_result = cached.get("result")
                self.colony.store_result(task_id, cached_result)
                task_node.result = cached_result
                if self.memory_pool is not None:
                    self.memory_pool.release_children(task_id)
                    if agent_id:
                        self.memory_pool.release_children(agent_id)
                self._thread_results_to_unblocked_dependents(task_node)

                if self._is_direct_child_of_parent(task_node, parent_id):
                    self._drain_pending_overflow(parent_id)
                self._notify_borrowers(task_id, cached_result)
                if parent_id:
                    self.messenger.push_event(
                        "parent_notification",
                        "orchestrator",
                        {"parent_id": parent_id, "child_id": agent_id, "task_id": task_id,
                         "result": cached_result}
                    )
                return

        # A2 attempt cap. Checked here, after the success-cache shortcut
        # (a cache hit is a completion, not another attempt) and before the
        # respawn it would otherwise authorise.
        attempts = self.respawn_counts.get(task_id, 0)
        if count_attempt and attempts >= self.MAX_TASK_ATTEMPTS:
            self._abandon_task(task_id, parent_id, agent_id, attempts)
            return

        # Per-task energy ceiling -- independent of the attempt count above.
        # The same check also runs every cycle in _run_live_agents; this one
        # stays because a respawn is the other way a task can acquire more
        # spend, and it must not be authorised past the line either.
        overrun = self._task_energy_overrun(task_id)
        if overrun is not None:
            # Counted separately from the mid-agent stop so the ledger can
            # say WHICH check is doing the work. Both label the task
            # "energy ceiling" in the abandoned list, which is the right
            # thing for a reader of that list and useless for deciding
            # whether the per-cycle check earns its place.
            self.colony.record_verdict("energy_ceiling_at_respawn")
            self._abandon_task(
                task_id, parent_id, agent_id, attempts,
                reason=self._energy_ceiling_reason(*overrun),
                reason_label="energy ceiling",
            )
            return

        # A2: run TASK TOO LARGE conversion admission only after cache, attempt cap,
        # and pre-conversion ceiling gates have passed.
        saved_conv_res = None
        if converting_to_decomposer and task_id:
            res_obj = self._reservation(task_id)
            saved_conv_res = (
                res_obj.kind, res_obj.k, res_obj.spawned, res_obj.sunk, res_obj.conv_sunk
            )
            if not self._admit_conversion(task_id):
                print(f"Agent {agent_id} reported its task as too large, but the "
                      f"uncommitted budget cannot fund decomposing it -- closing "
                      f"the task instead of converting.")
                self._abandon_task(
                    task_id, parent_id, agent_id, attempts,
                    reason=("it was too large for one agent and there was not "
                            "enough uncommitted energy to decompose it further"),
                    reason_label="admission",
                )
                return
            print(f"Agent {agent_id} reported its task as too large -- "
                  f"respawning as a decomposer for the same task instead of an executor.")
            role = "decomposer"

        # PATCH 33: ghost read-back, measure-only. Counted once per respawn,
        # here where the respawn is certain to be attempted (cache hits and
        # abandonments above return first). ghost_context is not touched.
        if self.memory_store is not None and task_node is not None:
            self._measure_ghost_lessons(agent_id, task_id, task_node)

        if count_attempt and role != "decomposer":
            self._anchor_task_to_request(task_node, "retry after a failed attempt")  # PATCH 63
        if count_attempt:
            print(f"Agent {agent_id} failed. Respawning {role} with ghost context "
                  f"(attempt {attempts + 2} of {self.MAX_TASK_ATTEMPTS + 1} for this task).")
            self.respawn_counts[task_id] = attempts + 1
        elif (verdict or {}).get("no_verdict"):
            print(f"Agent {agent_id}'s report received no verdict from review. "
                  f"Respawning {role} (unreviewed retry "
                  f"{self.no_verdict_counts.get(task_id, 0)} of "
                  f"{self.MAX_NO_VERDICT_RETRIES}; not counted as a task attempt).")
        else:
            print(f"Agent {agent_id}'s subtask batch was rejected. Respawning {role} "
                  f"with ghost context (rejection "
                  f"{self.derived_rejection_counts.get(task_id, 0)} of "
                  f"{self.MAX_DERIVED_REJECTIONS}; not counted as a task attempt).")
        if self.spawn_agent(role=role, task_id=task_id, parent_id=parent_id,
                            ghost_context=ghost_context) is None:
            if count_attempt:
                if attempts == 0:
                    self.respawn_counts.pop(task_id, None)
                else:
                    self.respawn_counts[task_id] = attempts
            if saved_conv_res is not None:
                res_obj.kind, res_obj.k, res_obj.spawned, res_obj.sunk, res_obj.conv_sunk = saved_conv_res
                self._admitted_conversions.discard(task_id)
            refusal = getattr(self, "_last_spawn_refusal_reason", None)
            if refusal == "admission":
                reason_text = "the colony had no uncommitted budget to respawn an agent for it"
            else:
                reason_text = "the colony had no energy left to respawn an agent for it"
            self._abandon_task(
                task_id, parent_id, agent_id, attempts,
                reason=reason_text,
                reason_label="no energy to respawn",
            )

    # ------------------------------------------------------------------
    # Energy reservation (see RESERVE_* / ADMISSION_* in __init__)

    def _reservation(self, task_id: str) -> TaskReservation:
        """The task's reservation record, created on first use. A task that
        reached the graph without going through spawn admission (the root
        before bootstrap, recovery spawns, hand-built test graphs) is
        classified from its agent's role, or its required_role."""
        res = self.task_reservations.get(task_id)
        if res is not None:
            return res
        task = self.task_graph.tasks.get(task_id)
        agent = (self.colony.get_agent(task.agent_id)
                 if task is not None and task.agent_id else None)
        role = (getattr(agent, "role", None)
                or getattr(task, "required_role", None) or "executor")
        if task_id == self.root_task_id and self.root_role != "executor" and role != "executor":
            kind = "root"
        elif role == "decomposer":
            kind = "decomposer"
        else:
            kind = "executor"
        res = TaskReservation(kind=kind)
        if kind != "executor" and agent is not None and agent.children:
            res.spawned, res.k = True, len(agent.children)
        self.task_reservations[task_id] = res
        return res

    def _own_cost(self, res: TaskReservation) -> float:
        """One attempt's cost to its own task. A decomposer that has not
        SPAWNed yet is priced at k=1, its cheapest decomposition."""
        if res.kind == "executor":
            return self.RESERVE_EXECUTOR
        k = res.k if res.spawned else 1
        cost = self.RESERVE_DECOMPOSER_BASE + self.RESERVE_PER_CHILD * k
        if res.kind == "root":
            cost += self.RESERVE_ROOT_EXTRA
        return cost

    @staticmethod
    def _child_kind(res: TaskReservation) -> str:
        # The one child an unspawned decomposer's k=1 pricing assumes. The
        # root's children may be decomposers (PATCH 37: whichever role the
        # root asks for), so the root reserves the dearer kind; every other
        # decomposer's children are priced as executors. D4 (review): a
        # generation-1 decomposer may now plan decomposer children too; this
        # pre-spawn estimate still assumes an executor (left as is so the
        # calibrated energy model is unchanged -- _admit_spawn_batch prices
        # the real batch, decomposer children included, at spawn time).
        return "decomposer" if res.kind == "root" else "executor"

    def _unspawned_children_reservation(self, res: TaskReservation) -> float:
        """A decomposer that has not SPAWNed yet also reserves the one child
        its k=1 pricing assumes, so its parent cannot admit work the child
        will then be unable to afford."""
        if res.kind == "executor" or res.spawned:
            return 0.0
        return self._new_task_reservation(self._child_kind(res))

    def _new_task_reservation(self, kind: str) -> float:
        """Full reservation of a task about to be created (nothing spent)."""
        res = TaskReservation(kind=kind)
        return self._own_cost(res) + self._unspawned_children_reservation(res)

    @staticmethod
    def _reservation_kind(role: Optional[str]) -> str:
        return "decomposer" if role == "decomposer" else "executor"

    def _remaining_reservation(self, task_id: str) -> float:
        res = self._reservation(task_id)
        spent = self.colony.task_energy_spent.get(task_id, 0)
        return (max(0.0, res.sunk + self._own_cost(res) - spent)
                + self._unspawned_children_reservation(res))

    def committed_energy(self) -> float:
        """Spent so far plus everything still reserved: every unfinished
        task's remaining reservation, and every queued overflow subtask
        (reserved when its batch was admitted, not yet a task)."""
        total = float(self.colony.starting_budget - self.colony.budget_remaining)
        for task_id, task in self.task_graph.tasks.items():
            if task.status in (0, 1):
                total += self._remaining_reservation(task_id)
        for queue in self.pending_overflow.values():
            for spawn_kwargs in queue:
                total += self._new_task_reservation(
                    self._reservation_kind(spawn_kwargs.get("role")))
        return total

    def _admits(self, extra: float = 0.0) -> bool:
        """The admission rule, evaluated with any hypothetical change already
        applied to task_reservations and `extra` for work not yet created."""
        if not self.ADMISSION_CONTROL:
            return True
        limit = self.colony.starting_budget - self.ADMISSION_FLOOR
        return self.committed_energy() + extra <= limit

    def _admit_spawn_batch(self, parent_task_id: str, child_roles: list) -> int:
        """How many of this batch's children (in order) may be created: the
        largest k whose reservation fits. 0 means not even one. On success
        the parent's reservation is re-priced at that k."""
        res = self._reservation(parent_task_id)
        saved = (res.k, res.spawned)
        base_k = saved[0] if saved[1] else 0
        extras = [self._new_task_reservation(self._reservation_kind(r)) for r in child_roles]
        for k in range(len(child_roles), 0, -1):
            res.k, res.spawned = base_k + k, True
            if self._admits(sum(extras[:k])):
                return k
        res.k, res.spawned = saved
        return 0

    def _task_energy_records(self) -> list:
        """One record per task: what the RESERVE_* figures are re-fitted
        from (sims/reservation_formula/refit_from_runs.py). A task that
        completed on its first attempt with no conversion is one clean sample
        of what an attempt of its kind -- at its k -- costs."""
        records = []
        for task_id, task in self.task_graph.tasks.items():
            res = self._reservation(task_id)
            records.append({
                "task_id": task_id,
                "kind": res.kind,
                "k": res.k if res.spawned else None,
                "attempts": res.attempts,
                "converted": res.conv_sunk > 0,
                "conv_sunk": res.conv_sunk,
                "spent": self.colony.task_energy_spent.get(task_id, 0),
                "ceiling": self.task_energy_ceiling(task_id),
                "status": task.status,
                "abandon_reason": self.abandon_reasons.get(task_id),
                "description": (task.description or "")[:80],
            })
        return records

    @staticmethod
    def _int_attr(obj, *names: str) -> int:
        if obj is None:
            return 0
        for name in names:
            val = getattr(obj, name, None)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(val)
        return 0

    @classmethod
    def _agent_forward_counts(cls, live_agent) -> tuple:
        if live_agent is None:
            return 0, 0, 0, 0
        think_fwds = cls._int_attr(live_agent, "think_forwards")
        decide_fwds = cls._int_attr(live_agent, "decide_forwards")
        explicit_fp = getattr(live_agent, "forward_passes", None)
        if isinstance(explicit_fp, (int, float)) and not isinstance(explicit_fp, bool):
            fp = max(int(explicit_fp), think_fwds + decide_fwds)
        else:
            fp = think_fwds + decide_fwds
        peak_kv = max(
            cls._int_attr(live_agent, "peak_kv_slots"),
            cls._int_attr(getattr(live_agent, "latent_mem", None), "slots"),
        )
        return fp, think_fwds, decide_fwds, peak_kv

    def _record_agent_forward_stats(self, live_agent) -> None:
        """Snapshot/accumulate forward passes and peak KV slots once per agent."""
        if live_agent is None:
            return
        key = getattr(live_agent, "agent_id", None)
        if key is None:
            key = id(live_agent)
        if key in self._counted_agent_forwards:
            return
        fp, think_fwds, decide_fwds, peak_kv = self._agent_forward_counts(live_agent)
        self.forward_passes_total += fp
        self.think_forwards_total += think_fwds
        self.decide_forwards_total += decide_fwds
        if peak_kv > self.peak_agent_kv_slots:
            self.peak_agent_kv_slots = peak_kv
        self._counted_agent_forwards.add(key)

    def _record_agent_think_stats(self, live_agent) -> None:
        """Accumulate latent steps, text think tokens, and forward stats once per live agent."""
        if live_agent is None:
            return
        self._record_agent_forward_stats(live_agent)
        if getattr(live_agent, "_think_stats_recorded", False):
            return
        steps = max(
            self._int_attr(live_agent, "latent_think_steps"),
            self._int_attr(live_agent, "latent_steps_taken"),
        )
        self.latent_steps_total += steps
        tokens = getattr(live_agent, "total_think_tokens", None)
        if tokens is None:
            tokens = getattr(live_agent, "_total_generated", 0)
        if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
            self.text_think_tokens_total += int(tokens)
        live_agent._think_stats_recorded = True

    @staticmethod
    def _entity_note_enabled() -> bool:
        """The missing-entity code_note reaches the judge only with
        HIVE_ENTITY_NOTE=1: off by default so the judge input on the frozen
        path stays what every baseline was measured with."""
        return os.environ.get("HIVE_ENTITY_NOTE", "0").strip() == "1"

    def _build_latent_telemetry(self) -> Dict[str, Any]:
        """Build latent execution telemetry for the energy ledger and JSON trace."""
        mode = latent_bridge.get_latent_mode()
        pstats = self._final_pool_stats or (
            self.memory_pool.stats() if self.memory_pool is not None else {}
        )
        latent_steps = self.latent_steps_total
        text_tokens = self.text_think_tokens_total
        forward_passes = self.forward_passes_total
        think_forwards = self.think_forwards_total
        decide_forwards = self.decide_forwards_total
        peak_agent_kv = self.peak_agent_kv_slots
        for live_agent in self.live_agents.values():
            if live_agent is None:
                continue
            if not getattr(live_agent, "_think_stats_recorded", False):
                latent_steps += max(
                    self._int_attr(live_agent, "latent_think_steps"),
                    self._int_attr(live_agent, "latent_steps_taken"),
                )
                tok = getattr(live_agent, "total_think_tokens", None)
                if tok is None:
                    tok = getattr(live_agent, "_total_generated", 0)
                if isinstance(tok, (int, float)) and not isinstance(tok, bool):
                    text_tokens += int(tok)
            key = getattr(live_agent, "agent_id", None)
            if key is None:
                key = id(live_agent)
            if key not in self._counted_agent_forwards:
                fp, tf, df, pkv = self._agent_forward_counts(live_agent)
                forward_passes += fp
                think_forwards += tf
                decide_forwards += df
                if pkv > peak_agent_kv:
                    peak_agent_kv = pkv
        verdicts = getattr(self.colony, "verdict_counts", {}) or {}
        accepts = int(verdicts.get("tier3_accept", 0) or 0)
        rejects = int(verdicts.get("tier3_reject", 0) or 0)
        checked = accepts + rejects
        tier3_accept_rate = (accepts / checked) if checked > 0 else None
        try:
            executor_mode = latent_bridge.get_latent_mode_for_role("executor")
        except ValueError:
            executor_mode = "invalid"
        nonfinite = int(getattr(latent_bridge, "NONFINITE_LOGIT_EVENTS", 0) or 0) - int(
            getattr(self, "_nonfinite_logit_start", 0) or 0)
        return {
            "mode": mode,
            "executor_latent_mode": executor_mode,
            "nonfinite_logit_events": max(0, nonfinite),
            "latent_steps_total": latent_steps,
            "text_think_tokens_total": text_tokens,
            "forward_passes_total": forward_passes,
            "think_forwards_total": think_forwards,
            "decide_forwards_total": decide_forwards,
            "peak_agent_kv_slots": peak_agent_kv,
            "kv_joins": int(pstats.get("joins_performed", 0)),
            "kv_compressions": int(pstats.get("compressions_performed", 0)),
            "peak_kv_slots_gpu": int(pstats.get("peak_gpu_slots", 0)),
            "peak_kv_slots_cpu": int(pstats.get("peak_cpu_slots", 0)),
            "oom_fallbacks": int(pstats.get("oom_fallbacks", 0)),
            "tier3_accept_rate": tier3_accept_rate,
        }

    def _write_energy_trace(self, outcome: str) -> None:
        """Append this run's energy picture as one JSON line to
        energy_trace_path. Off (None) unless set -- tests call terminate()."""
        if not self.energy_trace_path:
            return
        import json
        line = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outcome": outcome,
            "budget": self.colony.starting_budget,
            "spent": self.colony.starting_budget - self.colony.budget_remaining,
            "ticks": self.tick_count,
            "budget_source": "override" if self.budget_override is not None else "phaser",
            "params": {
                "e": self.RESERVE_EXECUTOR, "alpha": self.RESERVE_DECOMPOSER_BASE,
                "beta": self.RESERVE_PER_CHILD, "sigma": self.RESERVE_ROOT_EXTRA,
                "A": self.TASK_CEILING_ATTEMPTS, "floor": self.ADMISSION_FLOOR,
                "admission": self.ADMISSION_CONTROL,
            },
            "verdicts": dict(self.colony.verdict_counts),
            "ledger": dict(self.colony.energy_ledger),
            "tasks": self.run_trace.get("task_energy", []),
            "latent": self._build_latent_telemetry(),
        }
        if getattr(self, "item_id", None) is not None:
            line["item_id"] = self.item_id
        try:
            with open(self.energy_trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
            print(f"[energy-trace] appended this run to {self.energy_trace_path}")
        except Exception as e:
            print(f"Warning: failed writing energy trace to {self.energy_trace_path}: {e}")

    def _admit_conversion(self, task_id: str) -> bool:
        """Re-price a TASK TOO LARGE task as a decomposer and admit it or not.
        The executor's spend so far is carried as sunk (and conv_sunk, which
        the ceiling adds on top) instead of eating the decomposer's share."""
        res = self._reservation(task_id)
        saved = (res.kind, res.k, res.spawned, res.sunk, res.conv_sunk)
        spent = self.colony.task_energy_spent.get(task_id, 0)
        res.kind, res.k, res.spawned = "decomposer", 0, False
        res.sunk = res.conv_sunk = spent
        if self._admits():
            self._admitted_conversions.add(task_id)
            return True
        res.kind, res.k, res.spawned, res.sunk, res.conv_sunk = saved
        self.colony.record_verdict("admission_conversion_refused")
        return False

    def _refuse_spawn_for_budget(self, parent_id: str, spawner, dropped: Optional[list] = None) -> None:
        """Not even one child fits. Handled exactly like a batch whose
        children could not be started for lack of energy: a decomposer with
        finished children is released to REPORT them, one with open children is
        notified and has spawn_closed set, and one without goes down the DIE
        path (where respawn admission decides whether anything more is spent on the task)."""
        print(f"  [admission] {parent_id}'s SPAWN refused: not one subtask fits "
              f"the uncommitted budget (committed "
              f"{self.committed_energy():.0f} against a limit of "
              f"{self.colony.starting_budget - self.ADMISSION_FLOOR}: budget "
              f"{self.colony.starting_budget} minus the {self.ADMISSION_FLOOR} floor).")
        self.colony.record_verdict("admission_spawn_refused")
        live_parent = self.live_agents.get(parent_id)
        if live_parent is not None:
            if self._open_child_task_ids(parent_id):
                if dropped:
                    self._tell_parent_about_dropped_subtasks(parent_id, dropped)
                if hasattr(live_parent, "spawn_closed") and not live_parent.spawn_closed:
                    live_parent.spawn_closed = True
                    self.colony.record_verdict("spawn_closed_no_energy")
                return
            self._release_spawner_if_nothing_started(parent_id, out_of_energy=True)
            return
        spawner.fail_reason = ("SPAWN refused: the colony has no uncommitted "
                               "energy left to start any subtask.")
        self.messenger.push_event(
            "failure_request",
            parent_id,
            {
                "task_id": spawner.task_id,
                "role": spawner.role,
                "parent_id": spawner.parent_id,
                "result": "No energy budget left to decompose this task.",
            },
        )

    def _tell_parent_about_dropped_subtasks(self, parent_id: str, dropped: list) -> None:
        """Truncation is only honest if the decomposer knows: its roll-up
        must say what was not covered instead of presenting a partial plan as
        the whole one. Delivered into its context like a child result, and
        billed the same way."""
        for _ in dropped:
            self.colony.record_verdict("admission_subtasks_dropped")
        names = "; ".join(f'"{d[:80]}"' for d in dropped)
        print(f"  [admission] {parent_id}: dropped {len(dropped)} subtask(s) the "
              f"budget cannot cover: {names}")
        live_parent = self.live_agents.get(parent_id)
        if live_parent is None:
            return
        note = (f"\n[BUDGET] These subtasks were NOT started because the colony "
                f"cannot afford them: {names}. Your final REPORT must say they "
                f"were not covered.\n")
        live_parent.thought_process += note
        self.colony.debit_energy(parent_id, max(1, len(note) // 100), category="injection")

    def _energy_ceiling_reason(self, spent: int, ceiling: int) -> str:
        """The abandonment reason line, shared by both ceiling checks so a
        task stopped mid-agent and one stopped at a respawn decision read
        identically in the log and in the partial handed to the parent."""
        return (f"its agents used {spent} energy, at or over the per-task "
                f"ceiling of {ceiling}")

    def _task_energy_overrun(self, task_id: Optional[str]):
        """(spent, ceiling) if this task is at or over its energy ceiling,
        else None."""
        if not task_id:
            return None
        spent = self.colony.task_energy_spent.get(task_id, 0)
        ceiling = self.task_energy_ceiling(task_id)
        # Once per task: spend that got past the line before a check saw it
        # (checks run after a round is charged). Counted for the summary.
        if spent > ceiling and task_id not in self.ceiling_overshoot_logged:
            self.ceiling_overshoot_logged.add(task_id)
            self.colony.record_verdict("ceiling_overshoot")
            print(f"  [CEILING OVERSHOOT] task={task_id} spent={spent} ceiling={ceiling}")
        return (spent, ceiling) if spent >= ceiling else None

    def _enforce_task_energy_ceiling(self, agent_id: str,
                                     task_id: Optional[str]) -> bool:
        """Stop a task that crossed its energy ceiling mid-agent.

        The ceiling used to be consulted only where MAX_TASK_ATTEMPTS is,
        on the respawn decision -- so a task whose agent kept going without
        reaching one had no boundary to be caught at, and sailed past the
        line uncaught (task_ac3e5d85).

        Called from both places an agent is let continue after a cycle:
          * _run_live_agents, for a cycle that reached no terminal action
            at all -- a THINK, a refused TOOL/SPAWN, or a crash under
            MAX_CONSECUTIVE_CRASHES;
          * handle_completion's WARN branch, for a REPORT the judge sent
            back, which is the loop that actually produced the overshoot;
          * handle_parent_notification, right after a child's result is
            billed to its waiting parent -- the one debit that lands on an
            agent _run_live_agents is not ticking.
        Between them the overshoot is bounded by one cycle rather than by
        one whole agent's remaining budget.

        Ends in the same abandon-and-release-dependents path the attempt
        cap uses: the task is marked failed, its best partial goes to the
        parent with a marker, and its dependents are released.

        Returns True if the task was abandoned (the caller must stop
        touching this agent).
        """
        if not task_id or task_id in getattr(self, "abandoned_tasks", ()):
            return False
        if getattr(self, "task_graph", None) is None or getattr(self, "colony", None) is None:
            return False
        task_node = self.task_graph.tasks.get(task_id)
        if task_node is None or task_node.status != 1:
            # Already completed, failed or not running: nothing to stop,
            # and abandoning it would overwrite a real disposition.
            return False
        overrun = self._task_energy_overrun(task_id)
        if overrun is None:
            return False
        spent, ceiling = overrun

        # Read off the colony node before _retire_agent unregisters it.
        agent_node = self.colony.get_agent(agent_id)
        parent_id = getattr(agent_node, "parent_id", None) if agent_node else None
        attempts = self.respawn_counts.get(task_id, 0)

        print(f"  [energy-ceiling] {agent_id} took task {task_id} to {spent} "
              f"energy against a ceiling of {ceiling} without reaching a "
              f"respawn decision -- stopping it here.")
        self.colony.record_verdict("energy_ceiling_midagent")
        self._retire_agent(
            agent_id, task_id,
            verdict={"verdict": "execute",
                     "reason": self._energy_ceiling_reason(spent, ceiling)},
        )
        self._abandon_task(
            task_id, parent_id, agent_id, attempts,
            reason=self._energy_ceiling_reason(spent, ceiling),
            reason_label="energy ceiling",
        )
        return True

    def task_energy_ceiling(self, task_id: Optional[str] = None) -> int:
        """Most energy this task's agents may spend, all attempts together:
        conv_sunk + TASK_CEILING_ATTEMPTS * own_cost. See __init__.

        Priced at the task's OWN cost -- role and batch size -- because a
        decomposer's attempt grows with k and the root's carries sigma; one
        flat figure fitted only executors. With no task_id, the executor
        ceiling (the reference figure the ledger prints).

        A decomposer is priced at _ceiling_k, never below its fan-out cap,
        so its ceiling is always above an executor's. See __init__.
        """
        res = (self._reservation(task_id) if task_id
               else TaskReservation(kind="executor"))
        if res.kind != "executor":
            res = replace(res, k=self._ceiling_k(res), spawned=True)
        return int(res.conv_sunk + self.TASK_CEILING_ATTEMPTS * self._own_cost(res))

    def _ceiling_k(self, res: TaskReservation) -> int:
        """The batch size a decomposer's ceiling is priced at: its fan-out
        cap, or the largest batch it has had admitted if that is bigger
        (queued overflow counts). Never the k=1 admission prices an
        unspawned decomposer at, and never lower after a respawn resets k."""
        cap = (self.MAX_SUBTASKS_ROOT if res.kind == "root"
               else self.MAX_SUBTASKS_NON_ROOT)
        return max(cap, res.k_peak, res.k if res.spawned else 0)

    def _stop_open_descendants(self, task_id: str) -> None:
        """Close all unfinished work below a task that was given up on.

        Nobody is left to read it. The agents used to be handed to the
        grandparent (ColonyState.unregister_agent), which then waited for them
        while they went on using the GPU. Work that a task outside this
        subtree still needs is left running."""
        below, inside = [], {task_id}
        for node in self.task_graph.tasks.values():      # parents are added before children
            if node.parent_task_id in inside and node.task_id != task_id:
                inside.add(node.task_id)
                below.append(node)
        if not any(n.status in (0, 1) for n in below):
            return
        needed, stack = set(), []
        for node in self.task_graph.tasks.values():
            if node.task_id not in inside and node.status in (0, 1):
                stack += [t for t in (*node.dependencies, *self.borrowed_tasks.get(node.task_id, []))
                          if t in inside]
        while stack:
            tid = stack.pop()
            if tid in needed or tid == task_id or tid not in self.task_graph.tasks:
                continue
            needed.add(tid)
            stack += self.task_graph.tasks[tid].dependencies
            stack += [c.task_id for c in self.task_graph.direct_children(tid)]
            stack += self.borrowed_tasks.get(tid, [])
        stopping = [n for n in below if n.status in (0, 1) and n.task_id not in needed]
        text = "[STOPPED -- the task this subtask belonged to was given up on, so it was not finished.]"
        for node in stopping:          # all closed first, so stopping one never starts another
            node.status, node.result = 3, text
            self.colony.store_result(node.task_id, text)
            self.abandoned_tasks.add(node.task_id)
            self.abandon_reasons[node.task_id] = "parent stopped"
            self.colony.record_verdict("stopped_with_parent")
        for node in stopping:
            if node.agent_id and (node.agent_id in self.live_agents
                                  or self.colony.get_agent(node.agent_id) is not None):
                self._retire_agent(node.agent_id, node.task_id, record_ghost=False)
            if self.memory_pool is not None:
                self.memory_pool.release_children(node.task_id)
                self.memory_pool.release(node.task_id)
        for node in stopping:
            self._release_dependents(node)
            self._thread_results_to_unblocked_dependents(node)
        if stopping:
            print(f"  [stopped] {len(stopping)} unfinished subtask(s) below {task_id} closed with it.")

    def _abandon_task(self, task_id: str, parent_id: Optional[str],
                       agent_id: Optional[str], attempts: int,
                       reason: Optional[str] = None,
                       reason_label: str = "attempt cap"):
        """
        Terminal disposition for a task that has burned through
        MAX_TASK_ATTEMPTS respawns without ever satisfying the judge.

        Deliberately NOT task_graph.fail_task: that cascades status=3 down
        every dependent, which throws away work that could still complete
        from a partial input. This marks only this task failed, hands the
        parent the best partial result it produced with an explicit
        abandonment marker so the parent can reason about the gap instead of
        stalling on `awaiting`, and releases the dependents the same way a
        completion would.
        """
        self.abandoned_tasks.add(task_id)
        self.abandon_reasons[task_id] = reason_label
        task_node = self.task_graph.tasks.get(task_id)
        description = task_node.description if task_node is not None else "<unknown task>"

        partial = self.last_partial_result.get(task_id)
        if partial is None and task_node is not None:
            partial = task_node.result
        if partial is None:
            partial = self.colony.results.get(task_id)
        partial_text = str(partial).strip() if partial else ""

        marker = (
            f"[ABANDONED after {attempts + 1} attempt(s) -- {reason}.]"
            if reason else
            f"[ABANDONED after {attempts + 1} attempt(s) -- no agent assigned to "
            f"this subtask produced an acceptable result, so it was stopped "
            f"rather than recycled further.]"
        )
        if partial_text:
            not_reviewed_only = (
                task_id in getattr(self, "no_verdict_counts", {})
                and task_id not in getattr(self, "task_had_rejection", ())
            )
            detail = (
                "(unverified -- the reviewer never returned a verdict for it)"
                if not_reviewed_only else
                "(unverified -- it was rejected by review at least once)"
            )
            abandoned_result = (
                f"{marker}\n{self.REJECTED_PARTIAL_LEAD} {detail}:\n"
                f"{partial_text}"
            )
        else:
            abandoned_result = f"{marker}\nNo usable output was produced for this subtask."

        print("=" * 62)
        print(f"TASK ABANDONED: {task_id} -- \"{description}\"")
        if reason:
            print(f"  After {attempts + 1} attempt(s): {reason}. Marking failed "
                  f"and releasing dependents.")
        else:
            print(f"  {attempts + 1} attempt(s) exhausted (cap MAX_TASK_ATTEMPTS="
                  f"{self.MAX_TASK_ATTEMPTS}). Marking failed and releasing dependents.")
        print(f"  Salvaged partial: {'yes' if partial_text else 'none'}")
        print("=" * 62)

        if task_node is not None:
            task_node.status = 3
            task_node.result = abandoned_result
        self.colony.store_result(task_id, abandoned_result)
        self._stop_open_descendants(task_id)

        self._release_dependents(task_node)
        self._thread_results_to_unblocked_dependents(task_node)

        # A freed fan-out slot is a freed slot whether the child succeeded or
        # was abandoned -- otherwise a decomposer's queued overflow never
        # spawns at all once one of its children dies permanently.
        if self._is_direct_child_of_parent(task_node, parent_id):
            self._drain_pending_overflow(parent_id)
        self._notify_borrowers(task_id, abandoned_result)
        if self.memory_pool is not None:
            self.memory_pool.release_children(task_id)
            if agent_id and agent_id != "orchestrator":
                self.memory_pool.release_children(agent_id)
            self.memory_pool.release(task_id)

        if parent_id:
            self.messenger.push_event(
                "parent_notification",
                "orchestrator",
                {"parent_id": parent_id, "child_id": agent_id, "task_id": task_id,
                 "result": abandoned_result}
            )

        if task_id == self.root_task_id:
            # Nothing further can be attempted on the root. tick() sees
            # status==3 and stops the loop, which lands in terminate()'s
            # partial-synthesis path instead of spinning to energy death.
            print("  The ABANDONED task is the ROOT task -- ending the run and "
                  "synthesizing whatever subtasks did complete.")

    @staticmethod
    def _summarize_tool_result(result) -> str:
        """
        The single string an agent actually gets to read about its tool call.

        The previous `result.get("data") or result.get("message") or str(result)`
        had two holes that both ended with the agent unable to act:
          - a successful run whose script printed nothing has data == "",
            which is falsy, so the agent was handed the raw dict repr;
          - an error carried its "reason" ("script_crash", "timeout",
            "output_overflow") only inside that repr, so a condensed
            TracebackSummarizer line arrived with no marker saying it WAS a
            failure -- easy for the model to read as ordinary output.
        Status is now stated explicitly and the reason is kept alongside the
        message.
        """
        if not isinstance(result, dict):
            return str(result)

        status = result.get("status")
        if status == "success":
            data = result.get("data")
            if data is None:
                data = result.get("message")
            if data is None or str(data).strip() == "":
                return ("SUCCESS: the tool ran without error but produced no "
                        "output. If you expected output, your code did not "
                        "print anything -- add a print() of the value you "
                        "need.")
            return f"SUCCESS: {data}"

        reason = result.get("reason")
        message = result.get("message") or result.get("data") or str(result)
        reason_str = f" ({reason})" if reason else ""
        return f"ERROR{reason_str}: {message}"

    def _tool_request_allowed(self, event: Event) -> bool:
        """
        Returns True if this tool request may run, False if it was refused.

        Decomposers are not offered TOOL in their prompt (see
        agent_node.role_may_use_tools); prompt-only enforcement of a
        structural rule does not hold (see handle_spawn), so it is refused
        here too. The refusal is NOT routed through receive_tool_result: the
        tool never ran, so it must not count toward the agent's
        consecutive-tool-failure circuit breaker.
        """
        agent_id = event.from_agent
        live_agent = self.live_agents.get(agent_id)
        colony = getattr(self, "colony", None)
        if not getattr(self, "tools_enabled", True):
            tool_name = event.payload.get("tool_name")
            print(f"REJECT (tool_policy=forbidden) on {agent_id}: tools disabled for this run.")
            if colony is not None:
                colony.record_verdict("tool_refused_disabled")
            if live_agent is not None:
                live_agent.fail_reason = (
                    f"TOOL is disabled for this run (tool_policy=forbidden; requested '{tool_name}'). "
                    f"Solve without calling tools and REPORT/DIE."
                )
                self._bump_non_terminal_cycle(live_agent, refresh_active=False)
            return False
        record = colony.get_agent(agent_id) if colony is not None and agent_id else None
        role = live_agent.role if live_agent is not None else getattr(record, "role", None)
        # Orchestrator-originated requests have no agent record to check.
        if role is None or role_may_use_tools(role):
            return True

        tool_name = event.payload.get("tool_name")
        print(f"REJECT (structural) on {agent_id}: a '{role}' agent requested "
              f"TOOL '{tool_name}', which its role may not call -- not executed.")
        if live_agent is not None:
            live_agent.fail_reason = (
                f"Previous attempt was REJECTED: you issued TOOL '{tool_name}', "
                f"but a {role} never calls tools -- it SPAWNs the work to "
                f"executors. SPAWN a subtask for it, or REPORT/DIE."
            )
            self._bump_non_terminal_cycle(live_agent, refresh_active=False)
        return False

    # A tool round's cost is the think round that reads its result, billed
    # after the tool has already run. About 8 energy per round.
    TOOL_ROUND_THINK_COST = 8

    def _tool_round_would_cross_ceiling(self, agent_id: str, tool_name) -> bool:
        """True (and the agent set to REPORT on its next run) if one more
        think round after this tool would take the task past its ceiling."""
        live_agent = self.live_agents.get(agent_id)
        task_id = getattr(live_agent, "task_id", None)
        if live_agent is None or not task_id:
            return False
        spent = self.colony.task_energy_spent.get(task_id, 0)
        ceiling = self.task_energy_ceiling(task_id)
        if spent + self.TOOL_ROUND_THINK_COST <= ceiling:
            return False
        print(f"  [energy-ceiling PRE-TOOL] task={task_id} spent={spent} "
              f"ceiling={ceiling} -- one more think round (~{self.TOOL_ROUND_THINK_COST}) "
              f"would cross it; not running '{tool_name}', agent {agent_id} must REPORT.")
        self.colony.record_verdict("tool_skipped_for_ceiling")
        live_agent.forced_report_reason = "Task energy ceiling reached"
        return True

    def handle_tool_request(self, event: Event):
        """Handles external tool execution requests from agents."""
        payload = event.payload
        agent_id = event.from_agent
        tool_name = payload.get("tool_name")
        args = payload.get("args", {}) or {}
        domain = self.spec.get("domain", "General Discourse") if self.spec else "General Discourse"

        if not self._tool_request_allowed(event):
            return
        if self._tool_round_would_cross_ceiling(agent_id, tool_name):
            return

        print(f"Executing tool '{tool_name}' for agent {agent_id}...")

        self.tool_calls_executed = getattr(self, "tool_calls_executed", 0) + 1
        with usage.call("tool"):
            result = ToolRegistry.execute(tool_name, args, domain=domain, agent_id=agent_id)

        canon_tool = normalize_identifier(tool_name, TOOL_ALLOWLIST, cutoff=0.75) or tool_name
        output_type = "tool_result" if isinstance(result, dict) else "text"
        if canon_tool == "run_code":
            output_type = "code_result"
        elif canon_tool == "verify_math":
            output_type = "math_result"

        fast_result = {"pass": True, "error": None}
        if self.judge is not None:
            fast_result = self.judge.fast_check(result, output_type)

        if isinstance(result, dict) and result.get("reason") == "timeout":
            self.colony.record_verdict("tool_timeout")

        summary = self._summarize_tool_result(result)

        # Whether the call succeeded is decided by the tool's own status
        # first, and only then narrowed by the judge. Reading it off
        # fast_result alone had two failure modes that both told the agent an
        # error was a success -- clearing its fail_reason and (since the
        # consecutive-failure circuit breaker counts these) letting a call
        # that fails every time run to the 15-attempt ceiling:
        #   - with no judge configured, fast_result was hardcoded to pass;
        #   - for any tool other than run_code/verify_math, output_type is
        #     "text", and fast_check's text branch only asks "is this
        #     non-empty?" -- an error dict is non-empty, so a failed
        #     write_file/safe_read_file/query_dataframe passed.
        tool_ok = not (isinstance(result, dict) and result.get("status") == "error")
        success = tool_ok and bool(fast_result["pass"])

        live_agent = self.live_agents.get(agent_id)
        if live_agent is not None:
            # Set with the result, not at dispatch: a call the energy ceiling
            # skips above never ran, so its code must not sit beside the
            # earlier printout the critique sees.
            live_agent.last_tool_args = args
            history = getattr(live_agent, "tool_history", None)
            if history is None:
                history = []
                live_agent.tool_history = history
            history.append({
                "tool_name": tool_name,
                "args": dict(args) if isinstance(args, dict) else {},
                "summary": summary,
                "success": bool(success),
            })
            prev_len = len(getattr(live_agent, "thought_process", "") or "")
            live_agent.receive_tool_result(tool_name, summary, success)
            added_chars = max(0, len(getattr(live_agent, "thought_process", "") or "") - prev_len)
            colony = getattr(self, "colony", None)
            if added_chars > 0 and colony is not None:
                tool_inj_cost = max(1, added_chars // 100)
                colony.debit_energy(agent_id, tool_inj_cost, category="tool_injection")
                if hasattr(self, "task_energy_ceiling"):
                    self._enforce_task_energy_ceiling(
                        agent_id, getattr(live_agent, "task_id", None))

    def merge_agents(self):
        """MERGE: Consolidation placeholder (no-op until redesigned with TaskGraph)."""
        return []

    def handle_deadlock(self):
        """
        Runs systemic watchdog checks to detect and resolve system bottlenecks or silent agents.
        """
        ready_tasks = self.task_graph.get_ready_tasks()
        root_task = self.task_graph.tasks.get(self.root_task_id)
        root_incomplete = root_task is not None and root_task.status not in (2, 3)

        if self.messenger.peek() == 0 and len(ready_tasks) == 0 and root_incomplete:
            now = self._now()
            running_tasks = [t for t in self.task_graph.tasks.values() if t.status == 1]

            active_agents = []
            stuck_agents = []

            for task in running_tasks:
                if task.agent_id:
                    agent = self.colony.get_agent(task.agent_id)
                    if agent:
                        if agent.awaiting is not None:
                            continue

                        if now - agent.last_active > self.MAX_SILENT_TICKS:
                            stuck_agents.append((agent, task))
                        else:
                            active_agents.append(agent)

            if not stuck_agents and len(active_agents) > 0:
                return

            print("System deadlock confirmed! Investigating state nodes...")

            if stuck_agents:
                for agent, task in stuck_agents:
                    silence = now - agent.last_active
                    print(f"Deadlock Watchdog: Agent {agent.agent_id} on Task {task.task_id} "
                          f"is non-responsive for {silence} heartbeats. Forcing respawn.")
                    agent.fail_reason = (
                        f"Deadlock watchdog: agent non-responsive for {silence} heartbeats"
                    )
                    self.messenger.push_event(
                        "failure_request",
                        agent.agent_id,
                        {
                            "task_id": task.task_id,
                            "role": agent.role,
                            "parent_id": agent.parent_id
                        }
                    )
            else:
                pending_unassigned_tasks = [
                    t for t in self.task_graph.tasks.values()
                    if t.status == 0 and t.agent_id is None and t.in_degree == 0
                ]
                if pending_unassigned_tasks:
                    print(f"Deadlock Watchdog: Recovered {len(pending_unassigned_tasks)} unassigned pending tasks. Spawning workers...")
                    for task in pending_unassigned_tasks:
                        pid = self._parent_agent_id_for_task(task)
                        ghost_ctx = self._child_ghost_context(self._context_dependencies(task))
                        if self.spawn_agent(role=task.required_role, task_id=task.task_id,
                                            parent_id=pid, ghost_context=ghost_ctx) is None:
                            self._close_unstartable_child(task.task_id, pid)
                    return

                unstuck_parents = []
                for aid, live in list(self.live_agents.items()):
                    if getattr(live, "awaiting", None) == "children" and not self._open_child_task_ids(aid):
                        live.awaiting = None
                        ag = self.colony.get_agent(aid)
                        if ag is not None:
                            ag.last_active = now
                        unstuck_parents.append(aid)
                if unstuck_parents:
                    print(f"Deadlock Watchdog: Cleared stale awaiting gate on parent(s) {unstuck_parents} with no open children.")
                    return

                if self.pending_overflow:
                    drained = False
                    for pid in list(self.pending_overflow.keys()):
                        if pid not in self.live_agents:
                            dropped = self.pending_overflow.pop(pid, None) or ()
                            for item in dropped:
                                self._gate_description_embeddings.pop(item.get("task_id"), None)
                        else:
                            self._drain_pending_overflow(pid)
                            drained = True
                            break
                    if drained or not self.pending_overflow:
                        print("Deadlock Watchdog: Advanced stalled pending_overflow queue.")
                        return

                blocked_pending = [
                    t for t in self.task_graph.tasks.values()
                    if t.status == 0 and t.in_degree > 0
                ]
                if blocked_pending:
                    print(f"Deadlock Watchdog: Abandoning {len(blocked_pending)} permanently blocked task(s) with unsatisfied dependencies.")
                    for task in blocked_pending:
                        if task.status != 0 or task.in_degree <= 0:
                            continue
                        pid = self._parent_agent_id_for_task(task)
                        aid = task.agent_id
                        if aid:
                            self._retire_agent(aid, task.task_id)
                        self._abandon_task(
                            task.task_id,
                            pid,
                            aid or "orchestrator",
                            self.respawn_counts.get(task.task_id, 0),
                            reason="task remained permanently blocked with unsatisfied dependencies",
                            reason_label="deadlock",
                        )
                    return

                print("Deadlock Watchdog: System is stable. No actionable stalls detected.")

    def tick(self) -> bool:
        """Processes a single heartbeat of the orchestrator loop."""
        self.tick_count += 1
        if self.tick_count % self.LEDGER_EVERY_TICKS == 0:
            self._print_energy_report(header=f"MID-RUN tick {self.tick_count}")
        rem_energy = self._check_energy()
        status = self._get_energy_status(rem_energy)
        self.peak_live_agents = max(self.peak_live_agents, len(self.live_agents))

        try:
            import torch
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 ** 2)
                reserved = torch.cuda.memory_reserved() / (1024 ** 2)
                print(f"[VRAM:tick] allocated={allocated:.1f}MB reserved={reserved:.1f}MB "
                      f"live_agents={len(self.live_agents)}")
        except Exception:
            pass
        
        if status == "death":
            print(f"Critical failure. Colony energy depleted ({rem_energy} remaining).")
            return False

        self.handle_deadlock()

        events = self.messenger.drain()
        self._route_events(events)
        self._process_unblocked_tasks()

        self._run_live_agents()
        
        root_task = self.task_graph.tasks.get(self.root_task_id)
        # status 3 as well as 2: the root can now be ABANDONED by the
        # attempt cap, and there is nothing left to tick once it is.
        if root_task and root_task.status in (2, 3):
            return False
    
        return True

    def _print_energy_report(self, header: str = "final"):
        """Prints the energy ledger, credits, reconciliation, and respawn counts.

        A1 deliverable: answers "where did the budget go, and which tasks
        cycled?" at the end of every run. Read-only -- it must never be able
        to change the outcome of a run, hence the broad guard at the bottom.
        """
        try:
            ledger = dict(getattr(self.colony, "energy_ledger", {}) or {})
            credits = dict(getattr(self.colony, "energy_credits", {}) or {})
            start = getattr(self.colony, "starting_budget", None)
            remaining = getattr(self.colony, "budget_remaining", 0)

            total_debits = sum(ledger.values())
            total_credits = sum(credits.values())

            print(chr(10) + "=" * 62)
            print(f"ENERGY LEDGER [{header}] (where the budget went)")
            print("=" * 62)

            if not ledger:
                print("  (no energy was debited this run)")
            else:
                print(f"  {'category':<20}{'total':>10}{'% of start':>14}")
                for category, total in sorted(ledger.items(), key=lambda kv: -kv[1]):
                    pct = f"{(100.0 * total / start):.1f}%" if start else "n/a"
                    print(f"  {category:<20}{total:>10}{pct:>14}")
                print(f"  {'-' * 44}")
                print(f"  {'TOTAL DEBITED':<20}{total_debits:>10}")

            print("\n  CREDITS (refunds)")
            if not credits:
                print("    (none)")
            else:
                for category, total in sorted(credits.items(), key=lambda kv: -kv[1]):
                    print(f"    {category:<18}{total:>10}")
                print(f"    {'TOTAL CREDITED':<18}{total_credits:>10}")

            # These three must agree. If they don't, there is an energy path
            # writing budget_remaining directly instead of going through
            # debit_energy/credit_energy -- find it before tuning anything.
            expected = (start - total_debits + total_credits) if start is not None else None
            print("\n  RECONCILIATION")
            print(f"    starting budget            : {start}")
            print(f"    start - debits + credits   : {expected}")
            print(f"    colony.budget_remaining    : {remaining}")
            if expected is None:
                print("    [WARN] no starting_budget recorded -- cannot reconcile.")
            elif expected != remaining:
                print(f"    [MISMATCH] delta = {remaining - expected} -- there is an "
                      f"energy path bypassing debit_energy/credit_energy.")
            else:
                print("    [OK] ledger reconciles with the remaining budget.")

            print(chr(10) + "  TIER-3 VERDICTS (deep_critique accept/reject)")
            if header == "final":
                # Catch any overshoot no in-run check happened to see.
                for task_id in list(self.colony.task_energy_spent):
                    self._task_energy_overrun(task_id)
            verdicts = dict(getattr(self.colony, "verdict_counts", {}) or {})
            accepts = verdicts.get("tier3_accept", 0)
            rejects = verdicts.get("tier3_reject", 0)
            tier3_total = accepts + rejects
            no_ruling = verdicts.get("tier3_no_verdict", 0)
            if no_ruling or verdicts.get("tier3_asked_again", 0):
                print(f"    critiques with no verdict line, asked again : "
                      f"{verdicts.get('tier3_asked_again', 0)}  (still no verdict {no_ruling})")
            if tier3_total == 0:
                print("    (deep_critique never ran this run)" if not no_ruling else
                      "    (no critique gave a verdict)")
            else:
                rate = 100.0 * accepts / tier3_total
                print(f"    accept : {accepts}")
                print(f"    reject : {rejects}")
                shown = verdicts.get("tier3_ungrounded_shown", 0)
                print(f"    shown ungrounded figures (P62) : {shown}"
                      f"  (rejected {verdicts.get('tier3_ungrounded_reject', 0)})")
                print(f"    shown labelled estimates (P77) : "
                      f"{verdicts.get('tier3_estimates_shown', 0)}"
                      f"  (rejected {verdicts.get('tier3_estimates_reject', 0)})")
                print(f"    rejects disputing figures that checked out (P69, measure-only) : "
                      f"{verdicts.get('tier3_arith_dispute', 0)}")
                print(f"    rejects on an unfounded ground, re-critiqued (P71) : "
                      f"{verdicts.get('tier3_arith_recheck', 0)}"
                      f"  (accepted {verdicts.get('tier3_arith_recheck_accept', 0)})")
                print(f"    a rejected REPORT handed in again, not asked (J-10) : "
                      f"{verdicts.get('tier3_same_report', 0)}")
                print(f"    accept rate : {accepts}/{tier3_total} ({rate:.1f}%)")
            print(f"    root roll-up accepted without critique (P68) : "
                  f"{verdicts.get('root_gate_accepted', 0)}")
            # PATCH 34. "Caught" = a tier-3 reject; printed even at 0/0 so
            # every run's log carries the line.
            print(f"    {rejects} caught / {tier3_total} checked")

            print(chr(10) + "  SUCCESS CACHE (outcome-gated)")
            neg = {k[len("cache_write_negative_"):]: v for k, v in verdicts.items()
                   if k.startswith("cache_write_negative_")}
            print(f"    positive writes             : {verdicts.get('cache_write_positive', 0)}")
            print(f"    negative writes             : {sum(neg.values())} {neg if neg else ''}")
            print(f"    servable hits               : {verdicts.get('cache_hit_served', 0)}")
            print(f"      of which cross-task donor : {verdicts.get('cache_hit_served_cross_task', 0)}")
            print(f"    misses on a negative match  : {verdicts.get('cache_miss_negative_match', 0)}")
            print(f"    cross-task below threshold  : {verdicts.get('cache_cross_task_below_threshold', 0)}")
            # The root is never served from the cache (see
            # _note_root_cache_lookup). The second line is what a hit would
            # have completed the run with, had it been allowed to.
            print(f"    root lookups not served     : {verdicts.get('root_cache_lookup_skipped', 0)}")
            print(f"      would have hit            : {verdicts.get('root_cache_hit_withheld', 0)}")
            # PATCH 33, measure-only: nothing found here reaches a prompt.
            ghost_avail = verdicts.get('ghost_lessons_available', 0)
            ghost_total = ghost_avail + verdicts.get('ghost_lessons_none', 0)
            print(f"    ghost memory: respawns with earlier lessons available : "
                  f"{ghost_avail} of {ghost_total}")

            # decide() turns a TOOL past the cap into a REPORT before it can
            # reach request_tool, so this should read 0. Anything above 0
            # means that early check is broken.
            print(chr(10) + "  TOOL CAP (Agent.MAX_TOOL_ATTEMPTS_PER_AGENT)")
            print(f"    fallback hits (expect 0) : {verdicts.get('tool_cap_fallback_hit', 0)}")

            print(chr(10) + "  CYCLE CAP (Agent.MAX_NON_TERMINAL_CYCLES)")
            # Read these three together. "decisions at the cap" is the number
            # that proves enforcement ran: each one is a decide() whose menu
            # had THINK/SPAWN stripped. "forced" is the subset where the model
            # ignored that menu and the backstop overrode it -- so 0 forced
            # with decisions > 0 is the strip WORKING, not failing. Reached
            # with 0 decisions means every capped agent was respawned before
            # it made one (the WARN-at-cap path), so the menu never came up.
            # Decisions by a decomposer whose SPAWN was closed for lack of
            # energy (spawn_closed) run the same reduced menu and count here.
            decisions = verdicts.get('cycle_cap_decisions', 0)
            coerced = verdicts.get('cycle_cap_coerced', 0)
            print(f"    agents that reached it   : {verdicts.get('cycle_cap_reached', 0)}")
            print(f"    decisions at the cap     : {decisions}")
            print(f"      model kept to the menu : {max(0, decisions - coerced)}")
            print(f"      actions forced by the cap: {coerced}")
            # A WARN is a non-terminal cycle too (see handle_completion). These
            # two lines are what says whether REPORT -> WARN -> REPORT is still
            # running long: warns far above respawns means agents are revising
            # and converging, warns clustered just under the cap per agent
            # means they are looping and being cut off.
            warns = verdicts.get('judge_warn', 0)
            print(f"    judge WARNs issued      : {warns}")
            print(f"    warn loops cut at the cap: "
                  f"{verdicts.get('warn_cycle_cap_respawn', 0)}")
            print(f"    WARNs escalated to critique (PATCH 41): "
                  f"{verdicts.get('warn_escalated', 0)}  (accepted "
                  f"{verdicts.get('warn_escalated_accept', 0)}, rejected "
                  f"{verdicts.get('warn_escalated_reject', 0)})")
            print(f"    short answers under the drift floor critiqued (PATCH 79): accepted "
                  f"{verdicts.get('drift_floor_escalated_accept', 0)}, rejected "
                  f"{verdicts.get('drift_floor_escalated_reject', 0)}")

            print(chr(10) + "  SOFTWARE FRAMING (code-shaped work on a non-software request)")
            if not self._software_framing_guard_active:
                print("    (guard off -- the request asked for software, or there was none)")
            else:
                print(f"    levers on: {sorted(self.framing_levers) or 'none (baseline)'}")
                print("    detected (counted whatever the levers):")
                print(f"      subtasks in code-coded wording : {verdicts.get('software_framing_subtask_codeword', 0)}")
                print(f"      code-shaped subtasks           : {verdicts.get('software_framing_spawn_detected', 0)}")
                print(f"      code-shaped THINK cycles       : {verdicts.get('software_framing_think_detected', 0)}")
                print(f"      code-shaped REPORTs            : {verdicts.get('software_framing_report_detected', 0)}")
                print(f"      code-shaped DIEs               : {verdicts.get('software_framing_die_detected', 0)}")
                print("    acted on:")
                print(f"      subtasks reworded      : {verdicts.get('software_framing_subtask_reworded', 0)}")
                print(f"      SPAWN batches rejected : {verdicts.get('software_framing_spawn_rejected', 0)}")
                print(f"      REPORTs rejected       : {verdicts.get('software_framing_report_rejected', 0)}")
                print(f"      DIE reasons withheld   : {verdicts.get('software_framing_die_scrubbed', 0)}")

                print("    software-shaped TASKS (PATCH 10, measure-only):")
                print(f"      subtasks that ASK for software : "
                      f"{verdicts.get('software_shaped_task_detected', 0)}")
                print("      (counted, never blocked this round -- these are "
                      "subtasks whose own text uses the vocabulary that would "
                      "have switched the guard on had the USER written it)")

            # PATCH 7. The distribution, so a threshold can be chosen from
            # data rather than guessed. Nothing in this run was gated on any
            # of these numbers.
            print(chr(10) + "  ARTIFACT MANUFACTURING (PATCH 15, measure-only)")
            if not self._artifact_guard_active:
                print("    (guard off -- the request named a document or deliverable, or there was none)")
            else:
                artifact_hits = verdicts.get("artifact_shaped_task_detected", 0)
                both = verdicts.get("artifact_shaped_task_also_drift_dropped", 0)
                print(f"      subtasks that ASK for a document : {artifact_hits}")
                print(f"      of those, also dropped by the drift gate : {both}")
                print(f"      caught ONLY by this check : {artifact_hits - both}"
                      f"  (the cases PATCH 12 cannot see)")
                print("      (counted, never blocked this round -- PATCH 12's gate "
                      "went live in the same run, and two new gates firing at "
                      "once leaves no way to attribute what changed)")

            print(chr(10) + "  GOAL DRIFT AT SPAWN (PATCH 7 measures; PATCH 12's gate "
                  + ("ACTING" if GOAL_DRIFT_GATE_ACTS else "MEASURE-ONLY") + ")")
            samples = getattr(self, "goal_drift_samples", []) or []
            if not samples:
                print("    (no subtasks spawned this run)")
            else:
                goal_vals = [s["goal_drift"] for s in samples if s["goal_drift"] is not None]
                parent_vals = [s["parent_drift"] for s in samples if s["parent_drift"] is not None]
                gated = [s for s in samples if s.get("gated")]
                verb = ("dropped by the gate" if GOAL_DRIFT_GATE_ACTS
                        else "below threshold, started anyway")
                spawned = len(samples) - (len(gated) if GOAL_DRIFT_GATE_ACTS else 0)
                print(f"    subtasks measured : {len(goal_vals)} of {len(samples)} "
                      f"scored ({spawned} spawned, {len(gated)} {verb})")
                print(f"    gate : below {GOAL_DRIFT_GATE_FRACTION:g} x the run's "
                      f"observed max goal-cosine"
                      + (f" (= {GOAL_DRIFT_GATE_FRACTION * max(goal_vals):.3f} "
                         f"against a max of {max(goal_vals):.3f})" if goal_vals else "")
                      + f", once {GOAL_DRIFT_GATE_MIN_SAMPLES} scores exist")
                print(f"      subtasks {'dropped        ' if GOAL_DRIFT_GATE_ACTS else 'that WOULD drop'} : "
                      f"{verdicts.get('goal_drift_gate_dropped', 0)}")
                print(f"      whole batches spared    : "
                      f"{verdicts.get('goal_drift_gate_whole_batch_spared', 0)}"
                      f"  (every subtask under threshold -- counted, not dropped)")
                unmeasurable = verdicts.get("spawn_drift_goal_unmeasurable", 0)
                if unmeasurable:
                    # All-or-nothing in practice: a zero-norm goal vector is
                    # the phaser's np.zeros fallback, which affects the whole
                    # run, not one task.
                    print(f"    goal-cosine unmeasurable : {unmeasurable} "
                          f"(missing or zero-norm vector -- see "
                          f"problem_phaser.py:601/:636)")
                clause_vals = [s["clause_drift"] for s in samples
                               if s.get("clause_drift") is not None]
                for name, vals in (("cosine to GOAL   (cumulative)", goal_vals),
                                   ("cosine to CLAUSE (max, P17)  ", clause_vals),
                                   ("cosine to PARENT (per hop)   ", parent_vals)):
                    if not vals:
                        print(f"    {name} : (none measurable)")
                        continue
                    print(f"    {name} : min={min(vals):.3f}  "
                          f"median={statistics.median(vals):.3f}  "
                          f"max={max(vals):.3f}  n={len(vals)}")
                if goal_vals:
                    print("    5 lowest by goal-cosine (furthest from the project):")
                    ranked = sorted(
                        (s for s in samples if s["goal_drift"] is not None),
                        key=lambda s: s["goal_drift"],
                    )[:5]
                    for s in ranked:
                        description = " ".join(str(s["description"] or "").split())
                        if len(description) > 58:
                            description = description[:55] + "..."
                        parent = ("n/a" if s["parent_drift"] is None
                                  else f"{s['parent_drift']:.3f}")
                        # Both numbers on one row on purpose: a low goal
                        # cosine next to a HIGH parent cosine is the
                        # gradual-drift signature (every hop looked fine),
                        # and is a different problem from a low pair.
                        mark = "  [GATED]" if s.get("gated") else ""
                        print(f"      goal={s['goal_drift']:.3f}  parent={parent}  "
                              f"{s['task_id']}  {description}{mark}")
                self._print_clause_reference_comparison(samples)

            print(chr(10) + "  FIGURE DIVERGENCE ACROSS ATTEMPTS (PATCH 16, measure-only)")
            print(f"    same task, consecutive attempts, figures that did "
                  f"not carry over : {verdicts.get('figure_divergence_detected', 0)}")
            print("      (both attempts must assert at least "
                  f"{FIGURE_DIVERGENCE_MIN} figures and share under "
                  f"{FIGURE_DIVERGENCE_MAX_OVERLAP:.0%} of them; a figure-free "
                  "attempt is vague, not contradictory, and is not compared)")

            self._print_fidelity_report()
            self._print_data_free_report()

            print(chr(10) + "  STRUCTURAL REJECTS (caught before the judge)")
            print(f"    decomposer REPORT, no completed subtask : "
                  f"{verdicts.get('decomposer_report_no_completed_child', 0)}")
            print(f"    REPORT was the prompt's worked example  : "
                  f"{verdicts.get('report_exemplar_echo_rejected', 0)}")
            print(f"    REPORT echoed the prompt header (PATCH 14) : "
                  f"{verdicts.get('report_prompt_header_echo_detected', 0)}")
            print(f"      cut from the REPORT, answer kept      : "
                  f"{verdicts.get('report_prompt_header_echo_cut', 0)}")
            print(f"      REPORT was header from char 0, judged : "
                  f"{verdicts.get('report_prompt_header_echo_whole', 0)}")
            print(f"    REPORT was the empty-generation placeholder : "
                  f"{verdicts.get('report_empty_generation_rejected', 0)}")
            print(f"    zero-requirement tasks given the goal referent : "
                  f"{verdicts.get('goal_referent_attached', 0)}")

            print("\n  RESPAWNS (top 10 by count)")
            respawns = getattr(self, "respawn_counts", {}) or {}
            if not respawns:
                print("    (no respawns this run)")
            else:
                for task_id, count in sorted(respawns.items(), key=lambda kv: -kv[1])[:10]:
                    task = self.task_graph.tasks.get(task_id)
                    status = task.status if task is not None else "?"
                    description = (task.description or "") if task is not None else "<unknown task>"
                    if len(description) > 60:
                        description = description[:57] + "..."
                    print(f"    {count:>3}x  status={status}  {task_id}  {description}")

            print(f"\n  TASK ENERGY (top 10 by energy; per-task ceiling = "
                  f"conversion carry-over + {self.TASK_CEILING_ATTEMPTS} x the "
                  f"task's own attempt cost, executor "
                  f"{self.task_energy_ceiling()}; OVER next to a reason = "
                  f"stopped as intended)")
            task_energy = dict(getattr(self.colony, "task_energy_spent", {}) or {})
            if not task_energy:
                print("    (no energy attributed to a task this run)")
            else:
                reasons = getattr(self, "abandon_reasons", {}) or {}
                # A REPORT/DIE is judged a tick after the cycle that produced
                # it, and that cycle is exempt from the per-cycle check -- so a
                # mid-run ledger can catch a task over its line with its
                # verdict still queued. That is the one-cycle window, not a
                # leak: it is stopped (or kept, if promoted) when routed.
                queued_verdicts = {
                    (e.payload or {}).get("task_id")
                    for e in self.messenger.pending()
                    if e.type in ("completion_request", "failure_request")
                }
                for task_id, spent in sorted(task_energy.items(), key=lambda kv: -kv[1])[:10]:
                    task = self.task_graph.tasks.get(task_id)
                    status = task.status if task is not None else "?"
                    agents = max(
                        1 + respawns.get(task_id, 0),
                        getattr(self.task_reservations.get(task_id), "attempts", 0),
                    )
                    # OVER is expected on a task the ceiling stopped: the
                    # check runs after a cycle's energy is debited, so a task
                    # always crosses the line before it can be caught -- by
                    # one cycle's spend now that the check is per-cycle,
                    # rather than by a whole agent's.
                    # OVER with nothing that stopped it is the real signature
                    # -- a task past its ceiling that is still being funded.
                    # A promoted REPORT that landed over the line is kept,
                    # not stopped -- labelled as such so it neither hides
                    # under a plain status=2 nor reads as a leak.
                    flag = ""
                    ceiling = self.task_energy_ceiling(task_id)
                    if spent >= ceiling:
                        if task_id in reasons:
                            flag = "  OVER"
                        elif task_id in self.completed_over_ceiling:
                            flag = "  OVER -- COMPLETED OVER CEILING"
                        elif task_id in queued_verdicts:
                            flag = "  OVER -- VERDICT PENDING"
                        else:
                            flag = "  OVER -- NOT STOPPED"
                    label = f"  [{reasons[task_id]}]" if task_id in reasons else ""
                    print(f"    {spent:>6}/{ceiling:<4} agents={agents}  status={status}  "
                          f"{task_id}{flag}{label}")

            # Which of the two ceiling checks actually stopped things. The
            # abandoned list labels both "energy ceiling", so without this
            # split there is no way to tell from a run whether the per-cycle
            # check is carrying the load, duplicating the respawn-time one,
            # or never firing at all -- the exact ambiguity that left the
            # cycle cap suspected of not being implemented.
            midagent = verdicts.get("energy_ceiling_midagent", 0)
            at_respawn = verdicts.get("energy_ceiling_at_respawn", 0)
            print(f"    stopped mid-agent (per cycle)  : {midagent}")
            print(f"    stopped at a respawn decision  : {at_respawn}")
            print(f"    tool rounds skipped (pre-check): {verdicts.get('tool_skipped_for_ceiling', 0)}")
            print(f"    tasks that went over it        : {verdicts.get('ceiling_overshoot', 0)}")

            # What admission turned away. All zero on a run whose budget
            # covered everything it planned.
            print(f"\n  ADMISSION (committed at end: {self.committed_energy():.0f} "
                  f"against a limit of {self.colony.starting_budget - self.ADMISSION_FLOOR}: "
                  f"budget {self.colony.starting_budget}, floor {self.ADMISSION_FLOOR})")
            for label, key in (("subtasks dropped from a batch", "admission_subtasks_dropped"),
                               ("SPAWN batches refused outright", "admission_spawn_refused"),
                               ("TASK TOO LARGE conversions refused", "admission_conversion_refused"),
                               ("respawns refused", "admission_respawn_refused"),
                               ("root refused at bootstrap", "admission_root_refused"),
                               ("SPAWN closed (no energy)", "spawn_closed_no_energy"),
                               ("SPAWN refused, no subtask completed",
                                "spawn_refused_no_completed_child"),
                               ("overflow dropped, parent retired", "overflow_dropped_parent_retired"),
                               ("decomposer respawn kept subtasks", "decomposer_respawn_inherited")):
                print(f"    {label:<35}: {verdicts.get(key, 0)}")

            # PATCH 44. Request parts the root's plan left out.
            parts = request_asks((self.spec or {}).get("raw_text") or "")
            print(f"\n  REQUEST PARTS (PATCH 44): {len(parts)} in the request")
            for part in parts:
                print(f"      - {part[:90]!r}")
            print(f"    root SPAWNs checked      : "
                  f"{verdicts.get('root_spawn_coverage_checked', 0)}")
            print(f"    parts added to the plan  : "
                  f"{verdicts.get('root_request_part_added', 0)}")
            print(f"    skipped, a paraphrase    : "
                  f"{verdicts.get('root_request_part_paraphrased', 0)}")
            print(f"    root re-plans refused (P76) : "
                  f"{verdicts.get('root_replan_refused', 0)}")

            # PATCH 42. Subtasks a decomposer re-planned beside finished ones.
            print("\n  SIBLING REDOS (PATCH 42)")
            print(f"    duplicates linked (text/cosine)  : "
                  f"{verdicts.get('spawn_dedup_completed', 0)} completed, "
                  f"{verdicts.get('spawn_dedup_live', 0)} live")
            print(f"    pasted a sibling's result, linked: "
                  f"{verdicts.get('spawn_dedup_pasted_result', 0)}")
            samples = sorted(getattr(self, "sibling_redo_samples", []), reverse=True)
            print(f"    spawned beside completed siblings: {len(samples)} "
                  f"(measure-only cosine to the closest one)")
            for cos, new_id, sib_id, desc in samples[:8]:
                print(f"      {cos:.3f}  {new_id} ~ {sib_id}  {desc!r}")

            latent_telemetry = self._build_latent_telemetry()
            if latent_telemetry["mode"] != "off":
                rate_str = (
                    f"{100.0 * latent_telemetry['tier3_accept_rate']:.1f}%"
                    if latent_telemetry["tier3_accept_rate"] is not None
                    else "n/a"
                )
                print(chr(10) + "  LATENT EXECUTION")
                print(f"    mode                      : {latent_telemetry['mode']}")
                print(f"    latent_steps_total        : {latent_telemetry['latent_steps_total']}")
                print(f"    text_think_tokens_total   : {latent_telemetry['text_think_tokens_total']}")
                print(f"    forward_passes_total      : {latent_telemetry['forward_passes_total']}")
                print(f"    kv_joins                  : {latent_telemetry['kv_joins']}")
                print(f"    kv_compressions           : {latent_telemetry['kv_compressions']}")
                print(f"    peak_kv_slots_gpu         : {latent_telemetry['peak_kv_slots_gpu']}")
                print(f"    peak_kv_slots_cpu         : {latent_telemetry['peak_kv_slots_cpu']}")
                print(f"    oom_fallbacks             : {latent_telemetry['oom_fallbacks']}")
                print(f"    tier3_accept_rate         : {rate_str}")

            live_count = getattr(self, "_live_agents_at_terminate", len(self.live_agents))
            print(f"\n  live_agents at terminate : {live_count}")
            print(f"  peak live_agents        : {getattr(self, 'peak_live_agents', 'n/a')}")
            print("=" * 62 + "\n")
        except Exception:
            print(f"Warning: failed printing energy report:\n{traceback.format_exc()}")

    def _final_answer_grounding(self) -> str:
        """What the final answer was allowed to draw on: the problem and
        every accepted subtask result. The root's own result and the final
        answer itself are left out, or the text under check would ground
        its own made-up figures."""
        parts = []
        if self.spec:
            parts += [str(self.spec.get("raw_text") or ""), str(self.spec.get("goal") or "")]
        for task_id, task in self.task_graph.tasks.items():
            # Accepted only: a rejected figure must not vouch for itself.
            if task_id != self.root_task_id and task.status == 2 and task.result is not None:
                parts.append(str(task.result))
        return "\n".join(parts)

    # trim_artifact_tail's reason -> the verdict counter it bumps.
    _ARTIFACT_VERDICTS = {
        "code fence": "final_answer_artifact_fence",
        "JSON tail": "final_answer_artifact_json",
        "separator run": "final_answer_artifact_separator",
    }

    def _guard_final_answer(self, best_result):
        """The last check between a collapsed decode and the user.

        Synthesizer.format_output cuts its own output, but it is not the
        only way a final answer leaves this class. A synthesizer that
        raised, a colony built without one, and the root-task fallback all
        return an agent's REPORT verbatim -- and a REPORT is deduped and
        trimmed to three sentences on its way through handle_completion and
        nothing more, so an "ACTION REQUESTED:" line or an echoed prompt
        exemplar inside one reaches the user untouched. That is the same
        failure the synthesizer guard was added for, through a door it does
        not cover.

        Placed on the one return instead of on those three assignments, so
        it is true of every exit including ones added later. Running it over
        an already-cut synthesis is a no-op by construction -- the cut is
        idempotent -- which is what makes covering the exit cheaper than
        covering each source.

        A non-string result (the success branch can return colony.results,
        a dict) has no tail to cut and is returned untouched.
        """
        if not isinstance(best_result, str) or not best_result.strip():
            return best_result

        # PATCH 24. Internal task IDs never reach the user, whichever exit
        # this answer took -- a root REPORT verbatim carries them as easily
        # as a synthesis does.
        best_result, removed_ids = strip_task_ids(best_result)
        if removed_ids:
            self.colony.record_verdict("final_answer_task_ids_stripped")

        # The same three cuts format_output makes, in the same order: a
        # block repeated back to back, degeneracy_cut, then the status-report
        # and closer/restating tails -- so a raw REPORT leaving by the
        # fallback exits no dirtier than a synthesis would have.
        kept, reason = cut_adjacent_repeat(best_result)
        reasons = [reason] if reason else []
        kept, reason = degeneracy_cut(kept, exemplars=PROMPT_EXEMPLARS)
        if reason:
            reasons.append(reason)
        if kept.strip():
            kept, tail_reasons = trim_degenerate_tails(kept, self._final_answer_grounding())
            reasons += tail_reasons
        # Scaffold artifacts: a code fence, a JSON object tail, a separator
        # run. None of the passes above keys on them -- run 3's answer ended
        # "--- --- --- ----", an unterminated ```json fence and a JSON copy
        # of its own first sentence, with every counter here at 0. Fences
        # and JSON stay when the user asked for software.
        if kept.strip():
            raw_text = (getattr(self, "spec", None) or {}).get("raw_text")
            kept, artifact_reasons = trim_artifact_tail(
                kept, allow_code=bool(raw_text) and asks_for_software(raw_text))
            for artifact in artifact_reasons:
                self.colony.record_verdict(
                    self._ARTIFACT_VERDICTS.get(artifact, f"final_answer_artifact_{artifact}"))
            reasons += artifact_reasons
        # The walk-back again, now that something was cut. It used to run
        # only on the raw decode, before any cut, and a cut can end the text
        # on an unfinished sentence: a line-boundary cut, a mid-line
        # scaffolding cut, or an artifact welded onto a sentence stump.
        if reasons and kept.strip():
            walked = drop_incomplete_tail(kept)
            if walked != kept:
                self.colony.record_verdict("final_answer_incomplete_tail_after_cut")
                reasons.append("an unfinished sentence the cut exposed")
                kept = walked
        if not reasons:
            return best_result

        self.colony.record_verdict("final_answer_cut")
        print(f"  [final-answer] cut at {', '.join(reasons)} "
              f"({len(best_result)} -> {len(kept)} chars) on the way out.")
        if kept.strip():
            return kept

        # Nothing before the collapse. Returned as an explicit failure
        # rather than as "" or as the degenerate text itself: a caller that
        # cannot tell a failed run from a real answer is the hole this
        # exists to close.
        self.colony.record_verdict("final_answer_empty_after_cut")
        print("  [final-answer] nothing survived the cut -- the run's last "
              "text was degenerate from its first sentence.")
        return Synthesizer.DEGENERATE_ANSWER_MESSAGE

    def _synthesis_problem_text(self):
        """PATCH 32 (cont.). What the synthesizer is told the PROBLEM is: the
        user's request (spec["raw_text"]), not the phaser's goal. Run 10's
        goal said "12 gardens" where the request said "12 plots", and the
        answer followed the goal. Used by BOTH synthesis paths (root
        completion and terminate()'s partial synthesis). raw_text may end
        in the phaser's "... [TRUNCATED]" suffix; it is passed as is. Falls
        back to the goal only when there is no raw_text, and counts that."""
        raw = (self.spec or {}).get("raw_text") or ""
        if raw:
            return raw
        if self.synthesizer is not None:
            self.synthesizer._record_trim("problem_fell_back_to_goal")
        return (self.spec or {}).get("goal", "") or ""

    def _print_final_answer_report(self):
        """What the guards did to the text the user actually reads, and to
        the child results that text is built from.

        Printed here and not in _print_energy_report because most of it
        happens after that runs: the partial-result synthesis and the exit
        guard both come later in terminate(), so the counters would read
        zero there no matter what happened.
        """
        verdicts = getattr(self.colony, "verdict_counts", {}) or {}

        # Read together: "at promotion" is the choke point doing its job.
        # Anything under injection is a result that reached storage without
        # going through promotion (a salvaged partial, or a new path). A
        # count there is worth tracking down.
        scrub_rows = (
            ("cut at promotion                  ", verdicts.get("result_scrubbed_at_promotion", 0)),
            ("  empty after the cut             ",
             verdicts.get("result_empty_after_scrub_at_promotion", 0)),
            ("cut at parent injection           ",
             verdicts.get("result_scrubbed_at_parent_injection", 0)),
            ("cut at dependency injection       ",
             verdicts.get("result_scrubbed_at_dependency_injection", 0)),
        )
        if any(count for _, count in scrub_rows):
            print("\n  CHILD RESULT SCRUBS (degeneracy reaching other agents)")
            for label, count in scrub_rows:
                print(f"    {label} : {count}")

        trims = dict(getattr(self.synthesizer, "trim_counts", {}) or {})
        rows = (
            ("synthesis cut at a degenerate tail", trims.get("cut", 0)),
            ("synthesis cut at a repeated block ", trims.get("repeat_cut", 0)),
            ("synthesis replaced by the root's answer (PATCH 78)", trims.get("root_answer_kept", 0)),
            ("synthesis cut at a status report  ", trims.get("status_tail", 0)),
            ("synthesis cut at a meta tail (P56)", trims.get("meta_tail", 0)),
            ("synthesis near-copies dropped (P60)", trims.get("near_dup", 0)),
            ("synthesis cut at self-praise (P61)", trims.get("self_praise", 0)),
            ("synthesis cut unanchored tail (P72)", trims.get("unanchored_tail", 0)),
            ("synthesis empty after its cut     ", trims.get("empty", 0)),
            ("synthesis shipped still degenerate", trims.get("shipped_degenerate", 0)),
            ("synthesis shipped made-up metrics ", trims.get("shipped_telemetry", 0)),
            ("synthesis stump walked back       ", trims.get("incomplete_tail_after_cut", 0)),
            ("not-completed sentence appended   ", trims.get("not_completed_appended", 0)),
            ("model's own not-completed list cut", trims.get("model_not_completed_cut", 0)),
            ("task IDs stripped from synthesis  ", trims.get("task_ids_stripped", 0)),
            ("synthesis roll-ups omitted (children present)", trims.get("rollups_omitted", 0)),
            ("synthesis problem fell back to goal         ",
             trims.get("problem_fell_back_to_goal", 0)),
            ("task IDs stripped on the way out  ", verdicts.get("final_answer_task_ids_stripped", 0)),
            ("returned answer cut on the way out", verdicts.get("final_answer_cut", 0)),
            ("returned answer empty after cut   ",
             verdicts.get("final_answer_empty_after_cut", 0)),
            ("  code fence cut                  ", verdicts.get("final_answer_artifact_fence", 0)),
            ("  JSON tail cut                   ", verdicts.get("final_answer_artifact_json", 0)),
            ("  separator run cut               ",
             verdicts.get("final_answer_artifact_separator", 0)),
            ("  stump walked back after a cut   ",
             verdicts.get("final_answer_incomplete_tail_after_cut", 0)),
            ("partial banner attached           ", verdicts.get("final_answer_partial_banner", 0)),
            ("  on a SUCCESS run                ", verdicts.get("partial_banner_on_success", 0)),
        )
        if not any(count for _, count in rows):
            return
        print("\n  FINAL ANSWER GUARDS (degeneracy reaching the user)")
        for label, count in rows:
            print(f"    {label.ljust(34)} : {count}")

    def terminate(self) -> Any:
        """
        1. Prints system resolution (Success or Energy Death).
        2. Captures system execution trace using a snapshot.
        3. Clears execution loop flags.
        4. Isolates and returns the highest quality result spec.
        """
        self.running = False
        self.run_trace = self.colony.get_snapshot()

        # Captured before the teardown below empties the dict -- the energy
        # report is printed after it and would otherwise always read 0.
        self._live_agents_at_terminate = len(self.live_agents)

        for live_agent in self.live_agents.values():
            self._record_agent_think_stats(live_agent)
            release_fn = getattr(live_agent, "_release_latent_mem", None)
            if callable(release_fn):
                release_fn()
            live_agent.KV_Cache = None
            live_agent.last_hidden_state = None
        self.live_agents.clear()
        if self.memory_pool is not None:
            self._final_pool_stats = self.memory_pool.stats()
            self.memory_pool.clear()

        if self.memory_store is not None:
            try:
                self.memory_store.save_ghosts()
            except Exception as e:
                print(f"Warning: failed to save ghost index on terminate: {e}")

        root_task = self.task_graph.tasks.get(self.root_task_id)
        is_successful = root_task is not None and root_task.status == 2

        if is_successful:
            print("System Status: TERMINATED [SUCCESS]")
            print("The root task successfully completed and synthesized.")
            unanswered = self._unanswered_abandoned()
            if unanswered:
                # Both at once: the root was accepted, and some of the work
                # under it was not done. Said here and in the answer itself.
                print(f"PARTIAL: {len(unanswered)} subtask(s) were "
                      f"abandoned -- the returned answer carries the "
                      f"[PARTIAL RESULT] banner.")
        elif self.hit_tick_ceiling:
            print("System Status: TERMINATED [TICK CEILING]")
            print(f"The colony ran {self.tick_count} ticks without converging and "
                  f"hit the {self.MAX_TICKS}-tick ceiling. Energy was NOT the "
                  f"binding constraint -- remaining budget: {self._check_energy()}.")
        elif self.root_task_id in self.abandoned_tasks:
            print("System Status: TERMINATED [ABANDONED]")
            root_reason = self.abandon_reasons.get(self.root_task_id, "attempt cap")
            if root_reason == "attempt cap":
                print(f"The root task exhausted its {self.MAX_TASK_ATTEMPTS} respawn "
                      f"attempts without an acceptable result. Synthesizing whatever "
                      f"subtasks did complete.")
            else:
                print(f"The root task was abandoned ({root_reason}) without an "
                      f"acceptable result. Synthesizing whatever subtasks did complete.")
        else:
            rem_energy = self._check_energy()
            print("System Status: TERMINATED [ENERGY DEATH]")
            print(f"The colony depleted its energy allocation. Remaining budget: {rem_energy}")

        if self.abandoned_tasks:
            print(f"\n  ABANDONED TASKS ({len(self.abandoned_tasks)}):")
            for abandoned_id in self._in_graph_order(self.abandoned_tasks):
                abandoned = self.task_graph.tasks.get(abandoned_id)
                description = abandoned.description if abandoned is not None else "<unknown>"
                label = self.abandon_reasons.get(abandoned_id, "attempt cap")
                print(f"    {abandoned_id}  [{label}]  {description[:60]}")

        if self.unstarted_tasks:
            print(f"\n  NOT STARTED ({len(self.unstarted_tasks)}) -- no energy left "
                  f"to spawn an agent:")
            for unstarted_id in self._in_graph_order(self.unstarted_tasks):
                unstarted = self.task_graph.tasks.get(unstarted_id)
                description = unstarted.description if unstarted is not None else "<unknown>"
                print(f"    {unstarted_id}  {description[:70]}")

        # Printed on BOTH exit paths on purpose: a successful run's ledger is
        # the baseline the failing runs get compared against.
        self._print_energy_report()
        if is_successful:
            outcome = "success"
        elif self.hit_tick_ceiling:
            outcome = "tick_ceiling"
        elif self.root_task_id in self.abandoned_tasks:
            outcome = "root_abandoned"
        else:
            outcome = "energy_death"
        self.run_trace["task_energy"] = self._task_energy_records()
        self._write_energy_trace(outcome)

        best_result = self.colony.results.get("final_spec")
        # The success path's final_spec is a synthesis unless the synthesizer
        # was missing or raised (handle_completion then stores the root's own
        # REPORT); the partial path below always is one.
        synthesized = is_successful and getattr(self, "_final_spec_synthesized", False)
        partial_synthesis = False

        if not best_result and not is_successful and self.synthesizer is not None:
            try:
                partial_results = self.synthesizer.collect_results(
                    self.colony, self.task_graph, root_task_id=self.root_task_id
                )
            except Exception:
                print(f"Warning: failed collecting partial results for synthesis:\n"
                      f"{traceback.format_exc()}")
                partial_results = []

            if partial_results:
                goal_text = self._synthesis_problem_text()
                try:
                    abandoned = set(self._unanswered_abandoned())
                    try:
                        not_completed = self.synthesizer.collect_not_completed(
                            self.task_graph, abandoned, partial_results,
                            root_task_id=self.root_task_id)
                    except TypeError:
                        not_completed = self.synthesizer.collect_not_completed(
                            self.task_graph, abandoned, partial_results)
                    best_result = self.synthesizer.format_output(
                        partial_results, goal_text, not_completed=not_completed)
                    synthesized = partial_synthesis = True
                except Exception as e:
                    print(f"Warning: failed synthesizing partial result: {e}")

        if not best_result and self.root_role == "executor":
            # G4: an executor root never accepted -- its last REPORT as written,
            # without the abandonment banner (a grader would read the banner's
            # attempt count as the answer). The summary's root_status says it
            # was not accepted.
            best_result = getattr(self, "last_partial_result", {}).get(self.root_task_id)

        if not best_result and root_task and not (
                self.root_role == "executor" and self.root_task_id in self.abandoned_tasks):
            best_result = getattr(root_task, 'result', None)

        if not best_result:
            if not is_successful:
                rem_energy = self._check_energy()
                if self.hit_tick_ceiling:
                    best_result = (
                        f"The colony reached the {self.MAX_TICKS}-tick ceiling with no "
                        f"completed subtask available to synthesize (remaining energy: "
                        f"{rem_energy}). Consider increasing MAX_TICKS or simplifying "
                        f"the prompt."
                    )
                else:
                    best_result = (
                        f"The colony was unable to produce any completed subtask "
                        f"before exhausting its energy budget (remaining: "
                        f"{rem_energy}). No partial result is available to "
                        f"synthesize. Consider increasing the energy budget or "
                        f"breaking the problem into a more explicit, narrower "
                        f"prompt."
                    )
            else:
                best_result = self.colony.results

        best_result = self._guard_final_answer(best_result)
        # After the guard, so its cuts never reach into the banner and an
        # answer cut to nothing is judged on the answer, not on the banner.
        # Any run with abandoned subtasks gets it, whatever its status: run 3
        # was SUCCESS with 8 abandoned, all three of the root's subtasks among
        # them, and its answer carried no sign of it.
        if partial_synthesis or self._unanswered_abandoned():
            best_result = self._with_partial_banner(best_result, is_successful, synthesized)
        self._print_final_answer_figures(best_result)
        self._print_final_answer_report()
        return best_result

    def _all_parts_answered(self):
        """PATCH 68/75/76. The request's parts when it has at least two and
        every one has a completed root child (including borrowed tasks), else []."""
        parts = request_asks((self.spec or {}).get("raw_text") or "")
        root_children = [
            t for t in self.task_graph.tasks.values()
            if t.parent_task_id == self.root_task_id
        ]
        borrowed = [
            self.task_graph.tasks[tid]
            for tid in self.borrowed_tasks.get(self.root_task_id, [])
            if tid in self.task_graph.tasks
        ]
        done = {
            self._request_part_for(t.description, t.description_embedding)
            for t in root_children + borrowed
            if t.status == 2
        }
        return parts if len(parts) >= 2 and set(parts) <= done else []

    def _same_report_verdict(self, task_id, report_key):
        """J-10. A REPORT already rejected for this task, handed in again word for
        word with the same code behind it: the same verdict, without a new
        critique. The thinking judge samples, so asking again is another draw.
        Asking twice before a NEW report is accepted was tried and taken out: on the
        GPU run of 27 December it lost 5 of 16 right answers and stopped 2 of 10 wrong."""
        before = self.rejected_reports.get(task_id, {}).get(report_key)
        if before is None:
            return None
        self.colony.record_verdict("tier3_same_report")
        print(f"  [same-report] {task_id}: this REPORT was already rejected for this task "
              f"-- same verdict, judge not asked (J-10).")
        return {"verdict": "execute", "tier": 3, "same_report": True, "critiques": [], **before}

    def _root_gate_verdict(self, task_id):
        """PATCH 68. The root's roll-up is accepted without the deep critique
        when every part of the request has an accepted root child: the final
        answer is synthesized from those children, not from the roll-up, so
        rejecting it can only burn energy and abandon the run. Run 23 had all
        four parts answered and still ended ABANDONED after four roll-up
        rejects. None when a part is unanswered (the roll-up is judged)."""
        if task_id != self.root_task_id:
            return None
        parts = self._all_parts_answered()
        if not parts:
            return None
        self.colony.record_verdict("root_gate_accepted")
        print(f"  [root-gate] {task_id}: all {len(parts)} request parts have an "
              f"accepted answer -- roll-up accepted without the deep critique (PATCH 68).")
        return {"verdict": "promote", "tier": 0,
                "reason": "every part of the request has an accepted answer (PATCH 68)"}

    # PATCH 69. An equation in the critique's own reasoning: "900 * 45 = 40,500".
    _ARITH_CLAIM_RE = re.compile(
        r"\(?\d[\d,]*(?:\.\d+)?(?:[ \t]*[x×*/+\-][ \t]*\(?\d[\d,]*(?:\.\d+)?\)?)+"
        r"[ \t]*=[ \t]*(?:\*{1,2})?(?:\$|₹|€|£|Rs\.?|INR|USD)?[ \t]*(\d[\d,]*(?:\.\d+)?)")

    # J-8. What may not touch an equation the pattern above found. It only knows
    # numbers and + - * /, so in "3000 * ln(500/200) = 2748.87" it sees
    # "(500/200) = 2748.87". Then the equation is not read at all.
    _MATH_WORD = (r"(?:\b(?:ln|log\d*|sqrt|exp|a?(?:sin|cos|tan)h?|times|cdot|plus|minus|x"
                  r"|(?:divided|multiplied)[ \t]+by)|%[ \t]*of)")
    _CUT_BEFORE_RE = re.compile(
        r"(?:[A-Za-z_\d.,)\]}^√]\(*|\d:"                   # f(3 + 4), 1.5e3 + 200, 2(3 + 4), 9:30 + 2
        r"|[*/+×÷·^√%][ \t]*\(*"                          # b * 3 + 4, 10% + 5 (not list ") ")
        r"|[\d)\]%][ \t]*[-−–—][ \t]*\(*|\b[A-Za-z][ \t]+[-−–—][ \t]*\(*|[-−]\(*"   # 10% - 3 + 4, v - 3 + 4, -3 + 4
        r"|" + _MATH_WORD + r"[ \t]*\(*)(?:(?:[$₹€£]|\b(?:Rs\.?|INR|USD))[ \t]*\(*)?\Z", re.IGNORECASE)   # 5 + Rs 3 + 4
    _LIST_MARK_RE = re.compile(
        r"(?:^|\n)[ \t]*(?:[-*+]|(?:\(?[A-Za-z0-9]{1,3}\)|\[[^\]]+\]))[ \t]+\Z"
        r"|(?:^|[\n \t(\[{\"':;,])(?:\*{1,2}|_{1,2})\Z")
    _CUT_AFTER_RE = re.compile(
        r"[\d.]*\d|:\d"
        r"|(?![ \t]+\*[A-Za-z][^*\n]*\*(?![A-Za-z\d]))[ \t]*[*×·][ \t]*[A-Za-z]"
        r"|[ \t]*(?:[x×*/÷·^+\-−]|\*\*)[ \t]*[(\d√]|[ \t]*[√π^]|e[+\-]?\d"
        r"|k\b|[ \t]*(?:bn|thousand|million|billion|lakhs?|crores?)\b", re.IGNORECASE)   # no "m": metres

    def _critique_disputes_arithmetic(self, reason, result):
        """PATCH 69. True when the critique's reason states its own
        equations and none of their results appears in the output: it
        rejected the output's numbers for different numbers of its own. Run
        23's critique wrote "900 * 45 = 40,500" (the train without its 5
        teachers) against a correct 45,000, twice, and the retries copied it.
        A reason restating the output's own figure is not a dispute."""
        claims = [c for _, c, _, _, _ in self._arith_claims(reason)]
        stated = set(figure_values(str(result)))
        return bool(claims) and not any(c in stated for c in claims)

    # PATCH 71. How much of the agent's last tool output the critique sees,
    # and how many request figure labels go into one critique prompt.
    TOOL_OUTPUT_CRITIQUE_CHARS = 200
    MAX_REQUEST_LABELS = 24
    _TOOL_ERROR_RE = re.compile(
        r"^ERROR\b|Traceback \(most recent call last\)|CRASH VERDICT|\b\w+(?:Error|Exception):")

    def _clean_summary_text(self, raw):
        if not raw:
            return None
        text = re.sub(r"^\[TOOL RESULT - [^\]]*\]:\s*", "", str(raw)).strip()
        if not text or self._TOOL_ERROR_RE.search(text):
            return None
        return text

    def _successful_tool_records(self, agent_node):
        """[(clean_output, args_dict)] for successful tool calls on `agent_node`.
        Uses `tool_history` when populated (so a trivial second call cannot
        hide an earlier calculation from the judge), falling back to
        `last_tool_result` / `last_tool_args` for stubs and single-slot mocks."""
        history = getattr(agent_node, "tool_history", None)
        if history:
            records = []
            for entry in history:
                if not entry.get("success", True):
                    continue
                out = self._clean_summary_text(entry.get("summary"))
                if out:
                    records.append((out, entry.get("args") or {}))
            if records:
                return records
            # History exists and every recorded call failed -- show nothing.
            return []
        out = self._clean_summary_text(getattr(agent_node, "last_tool_result", None))
        if not out:
            return []
        args = getattr(agent_node, "last_tool_args", None)
        return [(out, args if isinstance(args, dict) else {})]

    def _all_successful_tool_code(self, agent_node) -> str:
        scripts = []
        for _, args in self._successful_tool_records(agent_node):
            code = args.get("code_string") if isinstance(args, dict) else None
            if isinstance(code, str) and code.strip():
                scripts.append(code.strip())
        return "\n".join(scripts)

    def _clean_tool_output(self, agent_node):
        """Clean non-error printout(s) from the agent's successful tool call(s),
        not cut to the critique's char cap, or None when none succeeded."""
        records = self._successful_tool_records(agent_node)
        if not records:
            return None
        if len(records) == 1:
            return records[0][0]
        distinct = list(dict.fromkeys(out for out, _ in records))
        return distinct[0] if len(distinct) == 1 else " | ".join(distinct)

    _ENTITY_NON_GROUP_WORDS = frozenset({
        "rupee", "rupees", "rs", "inr", "dollar", "dollars", "usd", "eur", "euro", "euros",
        "gbp", "pound", "pounds", "yen", "cent", "cents",
        "budget", "cost", "costs", "fee", "fees", "price", "prices", "salary", "salaries",
        "wage", "wages", "rent", "fare", "fares", "fine", "fines", "tax", "taxes",
        "grant", "grants", "fund", "funds", "expense", "expenses", "spending",
        "income", "revenue", "profit", "total", "totals", "limit", "limits", "cap", "caps",
        "maximum", "minimum", "allowance", "percent", "percentage",
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "hour", "hours", "minute", "minutes", "second", "seconds", "night", "nights",
        "trip", "trips", "km", "kilometer", "kilometers", "kilometre", "kilometres",
        "mile", "miles", "meter", "meters", "metre", "metres",
        "kg", "kilogram", "kilograms", "gram", "grams", "liter", "liters", "litre", "litres",
        "ml", "lb", "lbs", "ton", "tons", "page", "pages", "word", "words",
        "option", "options", "phase", "phases", "tier", "tiers",
        "part", "parts", "section", "sections", "question", "questions",
        "item", "items",
    })
    _ENTITY_PERSON_WORDS = frozenset({
        "student", "students", "teacher", "teachers",
        "nurse", "nurses", "doctor", "doctors",
        "adult", "adults", "child", "children",
        "passenger", "passengers", "crew", "crews",
        "boy", "boys", "girl", "girls",
        "man", "men", "woman", "women",
        "player", "players", "coach", "coaches",
        "worker", "workers", "staff",
    })
    _PER_PERSON_RATE_RE = re.compile(
        r"\b(?:per\s+person|each\s+person|per\s+head)\b|/\s*person\b",
        re.IGNORECASE,
    )
    _TOTAL_OR_CALC_RE = re.compile(
        r"\b(?:total|totals|totaling|totalling|altogether|combined|overall)\b"
        r"|\bsum\s*\(|\d[\d,]*(?:\.\d+)?\s*[x×*+]\s*\d[\d,]*(?:\.\d+)?",
        re.IGNORECASE,
    )
    _GENERIC_SCOPE_RE = re.compile(
        r"\b(?:all|total|totals|person|people|transport|bus|buses|train|trains)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _noun_in_text(noun: str, text: str) -> bool:
        n = noun.lower()
        if re.search(rf"\b{re.escape(n)}\b", text):
            return True
        if n.endswith("ies") and len(n) > 4:
            return bool(re.search(rf"\b{re.escape(n[:-3] + 'y')}\b", text))
        if n.endswith("s") and len(n) > 3:
            if re.search(rf"\b{re.escape(n[:-1])}\b", text):
                return True
            if n.endswith(("ses", "xes", "zes", "ches", "shes")) and len(n) > 4:
                return bool(re.search(rf"\b{re.escape(n[:-2])}\b", text))
        return False

    @classmethod
    def _missing_request_entity_note(cls, result, task_spec, request_labels, tool_code="") -> str:
        """Pure-text check for omitted person groups under a per-person rate
        (e.g. '5 teachers' omitted when '45 students' is multiplied by a per-person rate)."""
        if not request_labels:
            return ""
        items = request_labels.values() if isinstance(request_labels, dict) else request_labels
        group_entries = []
        rate_entries = []
        for entry in items:
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                num_str = str(entry[0]).strip()
                label_str = str(entry[1]).strip()
            else:
                text_entry = str(entry or "").strip()
                m = re.match(r"^\s*(\d[\d,]*(?:\.\d+)?%?)\s*(.*)$", text_entry)
                if not m:
                    continue
                num_str, label_str = m.group(1), m.group(2).strip()
            if not num_str or num_str.endswith("%") or label_str.startswith("%"):
                continue
            try:
                num_val = float(num_str.replace(",", ""))
            except ValueError:
                continue
            low_label = label_str.lower()
            if re.search(r"\bper\b|/|\beach\s+person\b", low_label):
                rate_entries.append((num_val, label_str))
                continue
            if not label_str or num_val < 1 or not float(num_val).is_integer():
                continue
            words = re.findall(r"[a-z]+", low_label)
            if not words or any(w in cls._ENTITY_NON_GROUP_WORDS for w in words):
                continue
            if not any(w in cls._ENTITY_PERSON_WORDS for w in words):
                continue
            display = f"{num_str} {label_str}".strip()
            group_entries.append((num_str, num_val, label_str, display, words))

        if len(group_entries) < 2:
            return ""

        combined_text = f"{result or ''}\n{tool_code or ''}"
        combined_nums = set(figure_values(combined_text))
        matched_rates = [
            lbl for rval, lbl in rate_entries
            if rval in combined_nums and cls._PER_PERSON_RATE_RE.search(lbl)
        ]
        rate_match = cls._PER_PERSON_RATE_RE.search(combined_text)

        used = [g for g in group_entries if g[1] in combined_nums]
        missing = [g for g in group_entries if g[1] not in combined_nums]
        if not used or not missing:
            return ""

        if isinstance(task_spec, dict):
            task_text = str(task_spec.get("description", "") or "").lower()
            if "is_subtask" in task_spec:
                is_subtask = bool(task_spec["is_subtask"])
            elif "parent_task_id" in task_spec:
                is_subtask = bool(task_spec["parent_task_id"])
            else:
                is_subtask = bool(task_text)
        elif hasattr(task_spec, "description"):
            task_text = str(getattr(task_spec, "description", "") or "").lower()
            is_subtask = bool(getattr(task_spec, "parent_task_id", None))
        else:
            task_text = str(task_spec or "").lower()
            is_subtask = bool(task_text)

        req_rate_match = cls._PER_PERSON_RATE_RE.search(task_text)
        has_total_calc = bool(cls._TOTAL_OR_CALC_RE.search(combined_text))
        if not (matched_rates or rate_match or (req_rate_match and has_total_calc)):
            return ""

        for u in used:
            for m in missing:
                if u[1] == m[1]:
                    continue
                if (u[1] + m[1]) in combined_nums:
                    continue
                u_noun = re.escape(u[4][-1])
                m_noun = re.escape(m[4][-1])
                if re.search(
                    rf"\b{u_noun}\s+only\b|\bonly\s+(?:the\s+)?(?:\d+\s+)?{u_noun}\b"
                    rf"|\bexclud(?:e|ing)\s+(?:the\s+)?(?:\d+\s+)?{m_noun}\b",
                    task_text,
                ):
                    continue
                if (
                    is_subtask
                    and task_text
                    and not cls._noun_in_text(m[4][-1], task_text)
                    and cls._noun_in_text(u[4][-1], task_text)
                    and not cls._GENERIC_SCOPE_RE.search(task_text)
                ):
                    continue
                if matched_rates:
                    pm = re.search(r"\b(?:per|each)\s+([a-z]+)", matched_rates[0], re.IGNORECASE)
                    rate_desc = f"and per-{pm.group(1).lower()} rate" if pm else "and per-person rate"
                elif rate_match:
                    unit = re.sub(r"^(?:per|each|/)\s*", "", rate_match.group(0).strip(), flags=re.IGNORECASE).lower()
                    rate_desc = f"and per-{unit} rate"
                else:
                    unit = re.sub(r"^(?:per|each|/)\s*", "", req_rate_match.group(0).strip(), flags=re.IGNORECASE).lower()
                    rate_desc = f"and per-{unit} rate"
                return (
                    f"Operand completeness check: request specifies '{m[3]}' alongside "
                    f"'{u[3]}' ({rate_desc}); verify whether all groups/entities were "
                    "included in totals."
                )
        return ""

    TOOL_CODE_CRITIQUE_CHARS = 1500

    def _tool_code_for_critique(self, agent_node):
        """v2: the code behind the agent's successful printout(s), capped,
        or None (no printout, failed call(s), or not code)."""
        records = self._successful_tool_records(agent_node)
        if not records:
            return None
        code_records = []
        seen_code = set()
        for out, args in records:
            code = args.get("code_string") if isinstance(args, dict) else None
            if isinstance(code, str) and code.strip():
                c = code.strip()
                key = (out, c)
                if key not in seen_code:
                    seen_code.add(key)
                    code_records.append((out, c))
        if not code_records:
            return None
        if len(code_records) == 1:
            code = code_records[0][1]
        else:
            code = "\n\n".join(
                f"# Call {i} (printed: {out[:60]})\n{c}"
                for i, (out, c) in enumerate(code_records, 1)
            )
        cap = self.TOOL_CODE_CRITIQUE_CHARS
        return code if len(code) <= cap else code[:cap].rstrip() + "\n..."

    def _tool_output_for_critique(self, agent_node, result, agent_id, task_id):
        """PATCH 71. The agent's successful tool output(s) without "[TOOL RESULT -
        x]:" tags, capped, or None. Measure-only "[tool-mismatch]" print when
        the output states a figure over 10 and the REPORT states none of its figures
        (run 24's run_code printed "Train cost: 45000"; the REPORT said 40,500)."""
        records = self._successful_tool_records(agent_node)
        if not records:
            return None
        distinct = list(dict.fromkeys(out for out, _ in records))
        text = (distinct[0] if len(distinct) == 1
                else " | ".join(f"#{i}: {o}" for i, o in enumerate(distinct, 1)))
        printed = set(figure_values(text))
        if any(v > 10 for v in printed) and not printed & set(figure_values(str(result))):
            print(f"  [tool-mismatch] {agent_id}/{task_id}: the agent's last tool output "
                  f"states figures the REPORT does not (PATCH 71, measure-only).")
        cap = max(self.TOOL_OUTPUT_CRITIQUE_CHARS, 400) if len(distinct) > 1 else self.TOOL_OUTPUT_CRITIQUE_CHARS
        return text if len(text) <= cap else text[:cap].rstrip() + "..."

    @staticmethod
    def _eval_claim(lhs):
        """PATCH 71. The values `lhs` ("900 * 46", "45+5 x 900") can mean:
        normal precedence and, without brackets, plain left to right. Only
        + - * / and unary minus on numbers; empty when anything else
        ("9**9**9") or nothing readable. Division by zero drops a value."""
        import ast
        import operator
        ops = {ast.Add: operator.add, ast.Sub: operator.sub,
               ast.Mult: operator.mul, ast.Div: operator.truediv}
        expr = lhs.replace(",", "").replace("×", "*").replace("x", "*").replace("X", "*").strip()
        while expr.count("(") > expr.count(")") and expr.startswith("("):
            expr = expr[1:].strip()
        while expr.count(")") > expr.count("(") and expr.endswith(")"):
            expr = expr[:-1].strip()
        if expr.count("(") != expr.count(")"):
            return []

        def ev(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -ev(node.operand)
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                return ops[type(node.op)](ev(node.left), ev(node.right))
            raise ValueError("not plain arithmetic")

        try:
            tree = ast.parse(expr, mode="eval").body
        except (SyntaxError, ValueError):
            return []
        out = []
        try:
            out.append(ev(tree))
        except ZeroDivisionError:
            pass
        except (ValueError, TypeError, RecursionError):
            return []
        tokens = re.findall(r"\d+(?:\.\d+)?|[*/+\-]", expr)
        if "(" not in expr and len(tokens) % 2 == 1 and all(
                (t[0].isdigit()) == (i % 2 == 0) for i, t in enumerate(tokens)):
            try:
                acc = float(tokens[0])
                for op, num in zip(tokens[1::2], tokens[2::2]):
                    acc = {"*": operator.mul, "/": operator.truediv,
                           "+": operator.add, "-": operator.sub}[op](acc, float(num))
                out.append(acc)
            except ZeroDivisionError:
                pass
        return out

    # PATCH 71. Operands a critique may use without the request stating
    # them: percent, months, hours, minutes, days.
    _COMMON_CONSTANTS = frozenset({100.0, 12.0, 24.0, 60.0, 365.0})

    class _Written(float):
        """A result as the text wrote it: "46.70" has two places."""
        places = 0

    _MUL_100_RE = re.compile(r"(?:[x×*]\s*100(?:\.0+)?\b|\b100(?:\.0+)?\s*[x×*])", re.IGNORECASE)
    _DIV_FROM_100_RE = re.compile(r"\b100(?:\.0+)?\s*/")

    @classmethod
    def _percent_values(cls, lhs, values, operands, percent):
        """What a result written with % may be: "5,000 / 45,000 = 11%" scales
        by 100, while "... x 100 = 11%" already multiplied by 100 and is not
        scaled again. "100 / 4 = 25%" splits 100% into 4 parts."""
        if not percent:
            return values
        if cls._MUL_100_RE.search(lhs):
            return list(values)
        if "/" in lhs:
            scaled = [v * 100 for v in values]
            if cls._DIV_FROM_100_RE.search(lhs):
                return scaled + [v for v in values if abs(v) >= 1.0]
            return scaled
        if operands and all(abs(op) <= 1.0 for op in operands):
            return [v * 100 for v in values]
        if 1.0 in operands and any(0 < abs(v) < 1.0 for v in values):
            return [v * 100 for v in values] + list(values)
        return list(values)

    @classmethod
    def _claim_right(cls, claim):
        """J-9. The computed value the stated result equals at the decimals it
        is written with, else None. Never by more than 0.5% (5% for a
        percentage, "22 / 180 = 12%"): "1760 / 600 = 3" is a decision to round
        up, not something code can call right."""
        lhs, claimed, operands, values, percent = claim
        for v in cls._percent_values(lhs, values, operands, percent):
            slack = min(0.5 * 10.0 ** -claimed.places, (0.05 if percent else 0.005) * abs(v))
            if abs(claimed - v) <= slack + 1e-12 + 1e-9 * abs(v):
                return v
        return None

    @classmethod
    def _claim_false(cls, claim):
        """J-9. The nearest computed value when the stated result is none of
        them, else None. Rounding is not a mistake: to the decimals written, a
        cut-off tail, within 0.5%, or up or down to a whole number ("3 vans")."""
        lhs, claimed, operands, values, percent = claim
        cand = cls._percent_values(lhs, values, operands, percent)
        if not cand:
            return None
        for v in cand:
            diff = abs(claimed - v)
            whole = claimed.places == 0 and not float(v).is_integer() and diff < 1
            trunc = (claimed.places > 0 and claimed * v >= 0 and abs(claimed) <= abs(v)
                     and diff < 10.0 ** -claimed.places - 1e-12)
            if whole or trunc or diff <= max(0.5 * 10.0 ** -claimed.places, 0.005 * abs(v)) + 1e-12:
                return None
        return min(cand, key=lambda v: abs(v - claimed))

    @staticmethod
    def _show_value(value):
        from text_utils import _format_figure
        return _format_figure(float(f"{value:.6g}") if abs(value) < 1e6 else round(value, 2))

    def _false_equation_note(self, result):
        """J-9. A code note for the first equation of the REPORT that is false,
        else "". Seen in saved runs: "100 + 200 + 300 + 400 + 500 = 1,000" and
        "40 / 10 / 10,000 = 0.004", and nothing told the judge."""
        for claim in self._arith_claims(result):
            true = self._claim_false(claim)
            if true is None:
                continue
            lhs, claimed, _, _, percent = claim
            unit = "%" if percent else ""
            ratio = max(claimed, true) / min(claimed, true) if claimed > 0 and true > 0 else 0
            scale = any(abs(ratio / k - 1) < 0.005 for k in (10, 100, 1e3, 1e4, 1e5, 1e6, 1e9, 24, 60, 3600))
            return (f"the OUTPUT writes {lhs} = {self._show_value(claimed)}{unit}, but {lhs} = "
                    f"{self._show_value(true)}{unit}"
                    + (" (it is right only if the OUTPUT changes the unit there)" if scale else ""))
        return ""

    def _arith_claims(self, text, unread=None, chain_operands=None):
        """PATCH 71. (lhs, stated result, operands, computed values,
        percent) for each equation `text` writes. An unspaced hyphen ("10-15",
        "Day 1-2") is a range, not a subtraction: skipped.
        J-8. Only an equation read whole counts: one that continues to the
        left ("ln(500/200) = ...") or right ("= 2/8") says something else than
        the piece the pattern saw. Its stated result goes to `unread`; operands
        carried into the next step of a chain ("= 1500 + 600 = 2100") go to
        `chain_operands` (not `unread`) so chained corrections are not dropped
        from ghost lessons."""
        text = str(text or "")
        out = []
        pos, chain_at = 0, -1
        while (m := self._ARITH_CLAIM_RE.search(text, pos)) is not None:
            pos = m.end()
            before = text[:m.start()]
            list_ok = bool(self._LIST_MARK_RE.search(before))
            if not list_ok and m.group(0)[0] == "(" and ")" in m.group(0):   # not "1600 (420 + 380 = 800)"
                before = re.sub(r"([\d)\]])[ \t]+$", r"\1", before)   # "2 (3 + 4)" is "2(3 + 4)"
            after_pos = m.end()
            line_up_to_eq = text[text.rfind("\n", 0, m.start()) + 1:m.end()]
            if text.startswith("**", after_pos) and line_up_to_eq.count("**") % 2 == 1:
                after_pos += 2
            elif (text.startswith("*", after_pos) and not text.startswith("**", after_pos)
                  and re.search(r"(?:^|[\s(\[{\"':;,])\*(?=[^\s*])", line_up_to_eq)
                  and not re.match(r"\*[A-Za-z\d]", text[after_pos:])):
                after_pos += 1
            # A comma ends the equation: "= 1600, +10% buffer".
            more_right = not m.group(1).endswith(",") and self._CUT_AFTER_RE.match(text, after_pos)
            if more_right or (self._CUT_BEFORE_RE.search(before) and not list_ok):
                if more_right:   # "3 x 4 = 5 + 7 = 12": the second equation is whole
                    pos = chain_at = m.start(1)
                if unread is not None:
                    unread.append(float(m.group(1).replace(",", "")))
                continue
            lhs = m.group(0)[:m.group(0).rfind("=")].strip()
            if re.search(r"\d-\d", lhs):
                continue
            percent = re.match(r"[ \t]?%", text[after_pos:]) is not None
            claimed = self._Written(m.group(1).replace(",", ""))
            claimed.places = len(m.group(1).partition(".")[2])
            operands = [float(t.replace(",", "")) for t in re.findall(r"\d[\d,]*(?:\.\d+)?", lhs)]
            if chain_operands is not None and m.start() == chain_at:
                chain_operands.extend(operands)
            values = self._eval_claim(lhs)
            out.append((lhs, claimed, operands, values, percent))
        return out

    def _critique_unfounded(self, reason, result, task_id: Optional[str] = None, tool_output: Optional[str] = None):
        """PATCH 71. A short note when a reject's stated ground is checkably
        false, else None: a wrong equation, or an operand over 10 not grounded
        nor one step from two grounded figures ("900*46" on 45 + 5). Two
        grounded, right equations (900 x 50 vs 900 x 45) are None: code
        cannot say which is meant."""
        from text_utils import _format_figure, _one_op_match
        unread, chain_operands = [], []
        claims = self._arith_claims(reason, unread, chain_operands)
        if not claims:
            return None
        for claim in claims:
            nearest = self._claim_false(claim)
            if nearest is not None:
                lhs, claimed, unit = claim[0], claim[1], "%" if claim[4] else ""
                return (f"an earlier review wrote {lhs} = {self._show_value(claimed)}{unit}, "
                        f"but {lhs} = {self._show_value(nearest)}{unit}")
        grounded = (set(figure_values(str(result)))
                    | set(figure_values((self.spec or {}).get("raw_text") or "")))
        if task_id:
            grounded |= set(figure_values(self._grounding_for(task_id)))
        if tool_output:
            grounded |= set(figure_values(str(tool_output)))
        own = {c for _, c, _, _, _ in claims} | set(unread) | set(chain_operands)  # "45 + 5 = 50" then "900 * 50"
        # Steps only between grounded figures: with its own results in, 46 is
        # 41400 / 900. 0 and 1 make every neighbour one step away (45 + 1).
        pairs = [(a, b) for a in grounded for b in grounded if a != b and a > 1 and b > 1]
        for _, _, operands, _, _ in claims:
            for v in operands:
                if (v > 10 and v not in grounded | own | self._COMMON_CONSTANTS
                        and _one_op_match(v, pairs) is None):
                    return (f"an earlier review used {_format_figure(v)}, which is in "
                            f"neither the request nor the REPORT")
        return None

    def _unanswered_abandoned(self):
        """PATCH 65. The abandoned tasks whose request part no completed task
        answered. Run 22 abandoned its first meal task, completed the same
        part on a re-plan, and still shipped the [PARTIAL RESULT] banner. A
        task matched to no single part counts as unanswered -- unless every
        part has a completed root child (PATCH 75): an abandoned extra then
        leaves no part unanswered. Run 25 shipped the banner over 4/4."""
        if self.abandoned_tasks and self._all_parts_answered():
            if not getattr(self, "_p75_printed", False):
                self._p75_printed = True
                print(f"[partial-banner] every request part has an accepted answer -- "
                      f"{len(self.abandoned_tasks)} abandoned task(s) not "
                      f"reported as missing (PATCH 75).")
            return []
        # Root children only: a completed leaf ("plan day 1 meals") is a
        # piece of a part, not an answer to it.
        root_completed = [
            t for t in self.task_graph.tasks.values()
            if t.status == 2 and t.parent_task_id == self.root_task_id
        ]
        root_completed.extend(
            self.task_graph.tasks[tid]
            for tid in self.borrowed_tasks.get(self.root_task_id, [])
            if tid in self.task_graph.tasks and self.task_graph.tasks[tid].status == 2
        )
        done = {self._request_part_for(t.description, t.description_embedding)
                for t in root_completed}
        done.discard(None)
        out = []
        for tid in self._in_graph_order(self.abandoned_tasks):
            t = self.task_graph.tasks.get(tid)
            part = (self._request_part_for(t.description, t.description_embedding)
                    if t is not None and tid != self.root_task_id else None)
            if part is None or part not in done:
                out.append(tid)
        return out

    def _with_partial_banner(self, answer, is_successful: bool, synthesized: bool):
        """`answer` under the [PARTIAL RESULT] banner. Left alone when it is
        not a string, or when no subtask completed -- the answer is then
        already an explicit no-result message, and a banner promising
        completed subtasks below it would be false."""
        if not isinstance(answer, str) or not answer.strip():
            return answer
        completed = sum(
            1 for task_id, task in self.task_graph.tasks.items()
            if task_id != self.root_task_id and task.status == 2 and task.result is not None
        )
        if not completed:
            return answer
        unanswered = self._unanswered_abandoned()
        if unanswered:
            reasons = sorted({
                self.abandon_reasons.get(tid, "attempt cap")
                for tid in unanswered
            })
            cause = "one or more subtasks were abandoned (" + ", ".join(reasons) + ")"
        elif self.hit_tick_ceiling:
            cause = f"the colony hit its {self.MAX_TICKS}-tick ceiling"
        else:
            cause = "the colony ran out of its energy budget"
        below = ("are synthesized below" if synthesized
                 else "the answer below is the colony's own final report")
        self.colony.record_verdict("final_answer_partial_banner")
        if is_successful:
            self.colony.record_verdict("partial_banner_on_success")
        return (
            f"[PARTIAL RESULT -- {cause} before every subtask finished. "
            f"{completed} subtask(s) completed and {below}; anything not "
            f"mentioned was not reached.]\n\n{answer}"
        )

    def _think_first(self, problem_spec: str) -> Optional[str]:
        """THINK_FIRST.md P2. The agreed ANSWER line when the thinker's runs
        agree (the colony is then never built), else None: the colony runs,
        with the thinker's plan as shared background. A thinker that raises
        (an OOM, say) falls through to the colony with no plan -- an item
        recorded as an error would be skipped for good on resume."""
        self.resolved_by = "colony"
        self.shared_plan = None
        try:
            with usage.call("thinker"):
                result = self.thinker.solve(problem_spec)
        except Exception as e:
            print(f"[think-first] thinker failed ({type(e).__name__}: {e}); "
                  f"the colony runs without a plan.")
            self.thinker_result = {"error": f"{type(e).__name__}: {e}"}
            return None
        self.thinker_result = result
        runs = result.get("runs") or []
        print(f"[think-first] {len(runs)} run(s) in {result.get('seconds')} s, answers "
              f"{[r.get('answer') for r in runs]}, capped {[r.get('capped') for r in runs]}; "
              f"agreed: {result.get('answer_line')!r}; plan from: {result.get('plan_source')}")
        if result.get("answer_line"):
            self.resolved_by = "thinker"
            return result["answer_line"]
        if self.think_plan:
            self.shared_plan = result.get("plan")
        return None

    def _thinker_answer(self) -> Optional[str]:
        """The thinker's own answer when it is the one to ship, else None."""
        result = self.thinker_result or {}
        if (not thinker_mod.ship_fallback() or not result.get("fallback_scorable")
                or getattr(self.thinker, "settle", True) is False):
            return None
        return result.get("fallback_line") or None

    def _ship(self, colony_answer: Any) -> Any:
        """The run's answer. When the thinker has a number or option letter of
        its own, that ships and the colony's answer is kept in colony_answer
        for scoring: nothing the colony returns is verified, and on the 11 g6
        items that reached it the colony got 2 right against the thinker's 5
        (THINK_FIRST.md's reading rule, fixed before that run).
        HIVE_THINK_FALLBACK=0 ships the colony's answer."""
        fallback = self._thinker_answer()
        if fallback is None:
            return colony_answer
        self.colony_answer = None if colony_answer is None else str(colony_answer)
        self.resolved_by = "thinker_fallback"
        self.colony.record_verdict("thinker_fallback_shipped")
        print(f"[think-first] shipping the thinker's own answer {fallback!r}; the "
              f"colony's (not shipped): {self.colony_answer!r:.300}")
        return fallback

    def run(self, problem_spec: str) -> Any:
        """
        1. Bootstraps the root node space with initial specifications.
        2. Loops ticking cycles until a stop signal or death triggers.
        3. Terminates the cycle and retrieves results.
        """
        self.usage = usage.start_run()
        try:
            return self._run(problem_spec)
        finally:
            if self.usage.kinds:
                print(self.usage.table())

    def _run(self, problem_spec: str) -> Any:
        self.running = True
        self.resolved_by = "colony"
        if self.thinker is not None:
            answer = self._think_first(problem_spec)
            if answer is not None:
                # No colony was built: nothing to terminate().
                self.running = False
                return answer
        try:
            colony_answer = self._run_colony(problem_spec)
        except Exception as e:
            if self._thinker_answer() is None:
                raise
            # The answer already exists: a colony crash must not lose it.
            traceback.print_exc(file=sys.stdout)
            self.colony_error = f"{type(e).__name__}: {e}"
            colony_answer = None
        return self._ship(colony_answer)

    def _run_colony(self, problem_spec: str) -> Any:
        """Builds the colony and ticks it until it stops; its answer."""
        self.initialize_colony(problem_spec)

        while self.running:
            tick_success = self.tick()
            if not tick_success:
                break
            if self.tick_count >= self.MAX_TICKS:
                self.hit_tick_ceiling = True
                print(f"TERMINATED [TICK CEILING] -- {self.tick_count} ticks elapsed "
                      f"(MAX_TICKS={self.MAX_TICKS}) with the root task still "
                      f"unresolved. Stopping.")
                break

        return self.terminate()