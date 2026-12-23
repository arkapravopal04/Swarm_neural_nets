"""Run by test_h3_replay.py in a fresh process: a few bench items through the
real orchestrator, agent prompts, judge and code sandbox, with a stub model
whose every reply is drawn from `random` AND the exact prompt text, so one
changed character anywhere sends the rest of the run elsewhere.

argv: out folder, comma-separated item ids, clock ("real" | "jumpy")."""
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.environ.get("HIVE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_dir, ids, clock = sys.argv[1], sys.argv[2].split(","), sys.argv[3]

import numpy as np  # noqa: E402

import bench_runner  # noqa: E402
from agent_node import Agent  # noqa: E402
from colony_state import ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from judge import Judge  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph  # noqa: E402

if clock == "jumpy":
    # A slow, busy machine: some clock reads land minutes after the last one.
    import time
    skew, jump = [5e6], random.Random(99)
    real = time.time

    def slow():
        skew[0] += jump.choice([0, 0, 0, 200])
        return real() + skew[0]
    time.time = slow

SEEN = []          # every prompt and every tool result, in order


def pick(prompt, options):
    """A choice that depends on the seed's stream and on the whole prompt."""
    h = hashlib.sha256((prompt + repr(random.random())).encode("utf-8", "replace")).digest()
    return options[h[0] % len(options)]


class Embedder:
    def encode(self, texts, **k):
        def one(t):
            v = np.zeros(64, "f4")
            for w in str(t).lower().split():
                v[int(hashlib.sha256(w.encode()).hexdigest()[:4], 16) % 64] += 1
            return v / max(np.linalg.norm(v), 1e-6)
        return one(texts) if isinstance(texts, str) else np.stack([one(t) for t in texts])


SCRIPTS = [
    "import random\nprint(random.random())",
    "import numpy as np\nprint(np.random.rand(), np.random.default_rng().integers(10**6))",
    "print({'ash', 'birch', 'cedar', 'date', 'elm'})",
    "def f():\n    pass\nprint(f, __file__)",
    "raise ValueError('no solution')",
]
WORDS = ["pump", "valve", "motor", "gauge", "filter", "boiler", "sensor", "relay"]


def think(self, roles=None, tools=None, requirements=None):
    seed = self._build_thinking_seed(requirements or [], tools or [])
    SEEN.append(("think", seed))
    self.thought_process += pick(seed, ["Work it out. ", "Check the units first. " * 9, "Hmm. "])
    return "FORCE_DECIDE"


def decide(self, roles=None, tools=None, requirements=None):
    prompt = self._build_prompt(roles or ["executor"], tools or [], requirements or [])
    SEEN.append(("decide", prompt))
    a, b, c = (pick(prompt + k, WORDS) for k in "abc")
    n = pick(prompt, range(3, 90))
    if self.role == "decomposer" and not self.node.has_spawned:
        return "SPAWN", {"subtasks": [
            {"label": "a", "task": f"Find the {a} pressure at {n} bar for the line", "role": "executor", "dependencies": []},
            {"label": "b", "task": f"Find the {b} flow when the {c} holds {n + 1} litres", "role": "executor", "dependencies": ["a"]},
            {"label": "c", "task": f"List the {c} parts that cost over {n + 2} euros", "role": "executor", "dependencies": []}]}
    kinds = ["REPORT", "REPORT", "DIE"] + (["TOOL"] * 3 if tools and self.role == "executor" else [])
    kind = pick(prompt, kinds)
    if kind == "TOOL":
        return "TOOL", {"tool_name": "run_code", "args": {"code_string": pick(prompt, SCRIPTS) + f"\n# {n}"}}
    if kind == "DIE":
        return "DIE", f"The {a} reading is missing."
    return "REPORT", f"The {a} runs at {n} bar because the {b} feeds the {c}. The answer is {n}."


Agent.think, Agent.decide = think, decide


def judge_call(prompt):
    SEEN.append(("judge", prompt))
    return pick(prompt, ["VERDICT: ACCEPT\nREASONING: The value follows.",
                         "VERDICT: REJECT\nREASONING: The value is not supported."])


def make():
    orch = Orchestrator(ColonyState(initial_budget=400, goal_embedding=None), TaskGraph(), Messenger(),
                        judge=Judge(llm_call_fn=judge_call), model=object(), tokeniser=object(),
                        embed_model=Embedder(), root_role="decomposer")
    summarise = orch._summarize_tool_result

    def spy(result):
        SEEN.append(("tool", json.dumps(result, default=str)))
        return summarise(result)
    orch._summarize_tool_result = spy
    return orch


trace = {}
items = [{"id": i, "tier": 3, "text": f"Plan the {i} plant: find pressure, flow and parts over 40 euros."} for i in ids]
marks = []
make_marked = lambda: (marks.append(len(SEEN)), make())[1]  # noqa: E731
rows = bench_runner.run_bench(make_marked, items, out_dir, seed=24)
marks.append(len(SEEN))
answers = {json.loads(l)["id"]: json.loads(l)["answer"]
           for l in open(os.path.join(out_dir, "answers.jsonl"), encoding="utf-8")}
for k, r in enumerate(rows):
    trace[r["id"]] = {"events": SEEN[marks[k]:marks[k + 1]], "answer": answers.get(r["id"]),
                      "status": r["status"], "error": r["error"], "respawns": r["respawns"],
                      "tools": r["tool_calls"]}
with open(os.path.join(out_dir, "trace.json"), "w", encoding="utf-8") as f:
    json.dump(trace, f)
