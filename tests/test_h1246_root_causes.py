"""H-1, H-2, H-4 and H-6: the root causes, not only the lines that showed them.

H-1  a task may only be closed by its own accepted answer.
H-2  a rejected value reaches no other task's prompt, and vouches for nothing.
H-4  nothing the colony does can lose the thinker's answer.
H-6  a retry never changes which question a task asks.

The colony tests run the real orchestrator, prompts, judge parser and memory
store with a scripted model; only the model and faiss are stand-ins."""
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.environ.get("HIVE_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(ROOT))

import bench_runner  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402

EXACT = "USE THESE EXACT VALUES"


class _Index:
    """faiss.IndexIDMap(IndexFlatIP): exact inner-product search."""
    def __init__(self, inner=None):
        self.vecs, self.ids = [], []

    ntotal = property(lambda self: len(self.ids))

    def add_with_ids(self, x, ids):
        self.vecs += list(np.array(x))
        self.ids += [int(i) for i in ids]

    def search(self, q, k):
        scores = np.array([v @ q[0] for v in self.vecs])
        order = np.argsort(-scores, kind="stable")[:k]
        return scores[order][None], np.array([self.ids[i] for i in order])[None]


@pytest.fixture
def memory_state(monkeypatch):
    def normalize(a):
        a /= np.linalg.norm(a, axis=1, keepdims=True)
    monkeypatch.setitem(sys.modules, "faiss", types.SimpleNamespace(
        IndexFlatIP=lambda d: None, IndexIDMap=_Index, normalize_L2=normalize))
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=None))
    monkeypatch.delitem(sys.modules, "memory_state", raising=False)
    yield importlib.import_module("memory_state")
    sys.modules.pop("memory_state", None)


class _Words:
    """Bag of words, blind to single letters and numbers as MiniLM nearly is:
    "record X" and "record Y" embed the same."""
    def encode(self, texts, **k):
        def one(t):
            v = np.full(64, 1e-3, "f4")
            for w in re.findall(r"[a-z]{2,}", str(t).lower()):
                v[sum(ord(c) * (i + 7) for i, c in enumerate(w)) % 64] += 1
            return v / np.linalg.norm(v)
        return one(texts) if isinstance(texts, str) else np.stack([one(t) for t in texts])


class _World:
    """A colony whose root splits the request into `plan`; each child REPORTs
    its scripted value (a list: one value per REPORT); the judge refuses any value in `refused` (or what
    `refused(prompt)` says). `replans` are the batches the root asks for each
    time its children are back. Every prompt is kept with its task."""

    def __init__(self, monkeypatch, request, plan, refused, memory=None, budget=3000, replans=()):
        self.prompts, self.judged, self.plan = [], [], plan
        batches = [plan, *replans]
        everything = [entry for batch in batches for entry in batch]

        def think(agent, roles=None, tools=None, requirements=None):
            self.prompts.append((agent.task_id, agent.task, agent._build_thinking_seed(requirements or [], [])))
            agent.thought_process += "Work it out. "
            return "FORCE_DECIDE"

        def decide(agent, roles=None, tools=None, requirements=None):
            self.prompts.append((agent.task_id, agent.task,
                                 agent._build_prompt(roles or ["executor"], [], requirements or [])))
            if agent.role == "decomposer":
                if batches and (replans or not agent.node.has_spawned) and not agent.spawn_closed:
                    return "SPAWN", {"subtasks": [
                        {"label": k, "task": t, "role": "executor", "dependencies": d}
                        for k, t, d, _ in batches.pop(0)]}
                return "REPORT", "The finished parts are combined here. The answer is 12."
            value = next((v for _, t, _, v in everything if agent.task.startswith(t[:40])), "nothing")
            if isinstance(value, list):
                value = value.pop(0)
            return "REPORT", f"The value asked for is {value}. The answer is {value}."

        def judge(prompt):
            self.judged.append(prompt)
            bad = refused(prompt) if callable(refused) else any(f"answer is {v}" in prompt for v in refused)
            return ("VERDICT: REJECT\nREASONING: That value is wrong." if bad
                    else "VERDICT: ACCEPT\nREASONING: The value follows.")

        monkeypatch.setattr(Agent, "think", think)
        monkeypatch.setattr(Agent, "decide", decide)
        self.orch = Orchestrator(ColonyState(initial_budget=budget, goal_embedding=None), TaskGraph(), Messenger(),
                                 judge=Judge(llm_call_fn=judge), model=object(), tokeniser=object(),
                                 embed_model=_Words(), memory_store=memory, root_role="decomposer")
        self.answer = self.orch.run(request)

    def task(self, start):
        return next(t for t in self.orch.task_graph.tasks.values()
                    if t.description.startswith(start) and t.task_id != self.orch.root_task_id)


# ------------------------------------------------------------------ H-1

RECORDS = "Say which of the two stored records can be deleted under the retention policy."


def test_a_refused_task_is_not_closed_with_its_siblings_answer(monkeypatch, memory_state):
    store = memory_state.MemoryStore(embed_model=_Words(), embedding_dim=64)
    w = _World(monkeypatch, RECORDS, [
        ("y", "Decide whether record Y can be deleted under the policy", [], "4711"),
        ("x", "Decide whether record X can be deleted under the policy", [], "8822")], refused=["8822"], memory=store)
    x, y = w.task("Decide whether record X"), w.task("Decide whether record Y")
    assert y.status == 2 and "4711" in y.result
    # The store did see the twin, and at the highest score there is.
    seen = store.query(x.description, "success", top_k=None)
    assert any(h["metadata"]["task_id"] == y.task_id and h["score"] > 0.99 for h in seen)
    assert x.status == 3
    assert "4711" not in str(x.result)
    assert w.orch.colony.verdict_counts.get("cache_hit_served", 0) == 0


def test_only_a_tasks_own_accepted_entry_is_served(memory_state):
    store = memory_state.MemoryStore(embed_model=_Words(), embedding_dim=64)
    store.write("success", "Same words", {"task_id": "other", "outcome": "accepted", "result": "theirs"})
    assert store.get_success_cache("Same words", task_id="mine").hit is None
    assert store.get_success_cache("Same words").hit is None
    store.write("success", "Same words", {"task_id": "mine", "outcome": "accepted", "result": "ours"})
    assert store.get_success_cache("Same words", task_id="mine").hit["result"] == "ours"


# ------------------------------------------------------------------ H-2

PLANT = "Size the pump line and give the pipe wall that goes with it."


def test_a_rejected_value_reaches_no_other_prompt(monkeypatch):
    w = _World(monkeypatch, PLANT, [
        ("a", "Work out the pump flow for the main line", [], "4711"),
        ("b", "Choose the pipe wall that suits this flow", ["a"], "35"),
        ("c", "Count the valves along the main line", [], "17")], refused=["4711"])
    a, b, c = w.task("Work out the pump"), w.task("Choose the pipe"), w.task("Count the valves")
    assert (a.status, b.status, c.status) == (3, 2, 2)
    others = [(tid, p) for tid, _, p in w.prompts if tid != a.task_id]
    assert {b.task_id, w.orch.root_task_id} <= {tid for tid, _ in others}   # both kinds of reader ran
    assert [tid for tid, p in others if "4711" in p] == []
    b_prompts = [p for tid, p in others if tid == b.task_id]
    assert all(EXACT not in p and "FAILED and have no accepted result" in p for p in b_prompts)
    assert any("ABANDONED" in p for tid, p in others if tid == w.orch.root_task_id)
    # ... and it is not evidence for the final answer either.
    assert "4711" not in w.orch._final_answer_grounding()
    assert "17" in w.orch._final_answer_grounding()
    assert "4711" not in str(w.answer)
    assert "4711" in w.orch.last_partial_result[a.task_id]                  # still kept for the logs


def test_an_accepted_value_is_still_handed_on(monkeypatch):
    w = _World(monkeypatch, PLANT, [
        ("a", "Work out the pump flow for the main line", [], "4711"),
        ("b", "Choose the pipe wall that suits this flow", ["a"], "35")], refused=[])
    b = w.task("Choose the pipe")
    assert all(EXACT in p and "4711" in p for tid, _, p in w.prompts if tid == b.task_id)
    assert any("4711" in p for tid, _, p in w.prompts if tid == w.orch.root_task_id)


@pytest.mark.parametrize("reader", ["parent", "borrower"])
def test_the_hand_off_withholds_a_rejected_value_from_every_reader(reader):
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger())
    orch.root_task_id = "root"
    for tid, parent in (("root", None), ("p", "root"), ("q", "root"), ("t", "p")):
        orch.task_graph.add_task(TaskNode(task_id=tid, description=f"job {tid}", parent_task_id=parent, status=1))
    owner = {"parent": "p", "borrower": "q"}[reader]
    orch.colony.register_agent(AgentNode(agent_id="reader", role="decomposer", status="running",
                                         parent_id=None, task="job", task_id=owner))
    orch.task_graph.tasks[owner].agent_id = "reader"
    live = types.SimpleNamespace(thought_process="", awaiting="t", agent_id="reader", task_id=owner)
    orch.live_agents["reader"] = live
    if reader == "borrower":
        orch.borrowed_tasks["q"] = ["t"]
    orch.last_partial_result["t"] = "The flow is 4711."
    orch._abandon_task("t", "reader" if reader == "parent" else None, None, 3)
    for event in orch.messenger.drain():
        if event.type == "parent_notification":
            orch.handle_parent_notification(event)
    assert "ABANDONED" in live.thought_process and "rejected" in live.thought_process
    assert "4711" not in live.thought_process


# ------------------------------------------------------------------ H-4

class _Thinker:
    settle = True

    def __init__(self, line="Final answer: 42", scorable=True, settle=True):
        self.line, self.scorable, self.settle = line, scorable, settle


def _thought(monkeypatch, thinker, fail_at=None):
    """A colony that runs after an unsettled thinker and breaks at `fail_at`."""
    orch = Orchestrator(ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger())
    orch.thinker = thinker

    def think_first(spec):
        orch.thinker_result = {"fallback_line": thinker.line, "fallback_scorable": thinker.scorable}
    monkeypatch.setattr(orch, "_think_first", think_first)
    steps = {"initialize_colony": None, "tick": False, "terminate": "Final answer: 7"}
    for name, value in steps.items():
        def step(*a, _name=name, _value=value, **k):
            if _name == fail_at:
                raise RuntimeError(f"CUDA out of memory in {_name}")
            return _value
        monkeypatch.setattr(orch, name, step)
    return orch


@pytest.mark.parametrize("fail_at", [None, "initialize_colony", "tick", "terminate"])
def test_the_thinkers_answer_survives_whatever_the_colony_does(monkeypatch, tmp_path, fail_at):
    orch = _thought(monkeypatch, _Thinker(), fail_at)
    rows = bench_runner.run_bench(lambda: orch, [{"id": "T3-01", "tier": 3, "text": "q"}], tmp_path)
    saved = json.loads((tmp_path / "answers.jsonl").read_text(encoding="utf-8"))
    assert saved["answer"] == "Final answer: 42"
    assert rows[0]["status"] == "ok" and rows[0]["resolved_by"] == "thinker_fallback"
    # The colony's own outcome is kept beside it, a crash included.
    assert rows[0]["colony_answer"] == (None if fail_at else "Final answer: 7")
    assert (rows[0]["colony_error"] or "").startswith("RuntimeError" if fail_at else "")


@pytest.mark.parametrize("thinker", [_Thinker(line=None), _Thinker(scorable=False), _Thinker(settle=False)])
def test_with_no_answer_to_fall_back_on_the_colony_speaks_for_itself(monkeypatch, thinker):
    assert _thought(monkeypatch, thinker).run("q") == "Final answer: 7"
    with pytest.raises(RuntimeError):                 # and its crash is not hidden
        _thought(monkeypatch, thinker, "tick").run("q")


# ------------------------------------------------------------------ H-6

REACTOR = ("Find the purge split that gives the best steady profit per minute, and list the "
           "safety checks for opening the reactor.")
FLOW = "Work out the product flow behind the steady profit per minute"
COST = "Work out the circulation cost behind the steady profit per minute"


def test_two_siblings_from_one_part_stay_two_questions(monkeypatch):
    w = _World(monkeypatch, REACTOR, [("f", FLOW, [], "4711"), ("c", COST, [], "8822")], refused=["4711", "8822"])
    flow, cost = w.task(FLOW), w.task(COST)
    part = w.orch._request_part_for(FLOW)
    assert part and part == w.orch._request_part_for(COST)                   # the case that collapsed them
    assert (flow.description, cost.description) == (FLOW, COST)
    for t, text in ((flow, FLOW), (cost, COST)):
        mine = [(task, p) for tid, task, p in w.prompts if tid == t.task_id]
        assert {task for task, _ in mine} == {text}                          # every attempt, one question
        shown = [f'this part of the request: "{w.orch._anchored_description(part)}"' in p for _, p in mine]
        assert not shown[0] and shown[-1]                                    # added on the retry, as context
        # each had its own attempts: neither inherited the other's
        assert w.orch.respawn_counts[t.task_id] == w.orch.MAX_TASK_ATTEMPTS
    assert w.orch.colony.verdict_counts.get("attempts_inherited_by_text", 0) == 0


def test_a_replan_after_a_failure_keeps_the_new_split(monkeypatch):
    orch = Orchestrator(ColonyState(initial_budget=1000, goal_embedding=None), TaskGraph(), Messenger(),
                        embed_model=_Words())
    orch.spec, orch.root_task_id = {"raw_text": REACTOR, "goal": REACTOR}, "root"
    orch.task_graph.add_task(TaskNode(task_id="root", description=REACTOR, status=1))
    orch.task_graph.add_task(TaskNode(task_id="old", description=FLOW, parent_task_id="root", status=1))
    orch.task_graph.tasks["old"].status = 3
    orch.colony.register_agent(AgentNode(agent_id="d", role="decomposer", status="running", parent_id=None,
                                         task=REACTOR, task_id="root"))
    batch = [({"task": FLOW + " again"}, FLOW + " again", "n1"), ({"task": COST}, COST, "n2")]
    assert orch._anchor_replanned_parts("d", batch) == batch
    assert set(orch.request_part_notes) == {"n1", "n2"}
