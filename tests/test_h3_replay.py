"""H-3: the same seed gives the same colony run. replay_driver.py runs real
bench items in a fresh process with a stub model whose replies depend on every
character it is shown, so any leak of a clock, process id, hash order, list
position or leftover file changes the whole run after it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench_runner  # noqa: E402
from colony_state import AgentNode, ColonyState  # noqa: E402
from event_queue import Messenger  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from task_graph import TaskGraph, TaskNode  # noqa: E402
from tools import ToolRegistry  # noqa: E402

ITEMS = "T3-01,T3-02,T3-04"


def _start(out, items, clock, hash_seed):
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONIOENCODING": "utf-8"}
    env.pop("HIVE_ROOT", None)
    return subprocess.Popen([sys.executable, str(ROOT / "tests" / "replay_driver.py"), str(out), items, clock],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def test_one_seed_one_run_across_processes(tmp_path):
    runs = {"plain": (ITEMS, "real", 1), "hostile": (ITEMS, "jumpy", 77), "subset": ("T3-04,T3-02", "real", 5)}
    procs = {k: _start(tmp_path / k, *v) for k, v in runs.items()}
    for k, p in procs.items():
        err = p.communicate(timeout=300)[1]
        assert p.returncode == 0, f"{k}: {err[-2000:]}"
    traces = {k: json.loads((tmp_path / k / "trace.json").read_text(encoding="utf-8")) for k in runs}
    plain = traces["plain"]
    kinds = {kind for t in plain.values() for kind, _ in t["events"]}
    assert kinds == {"think", "decide", "judge", "tool"}            # the run really covers all four
    assert sum(t["respawns"] for t in plain.values()) > 0
    assert any("prerequisite steps" in p or "earlier steps FAILED" in p
               for t in plain.values() for kind, p in t["events"] if kind == "decide")   # hand-offs too
    assert all(t["status"] == "ok" for t in plain.values())
    for other in ("hostile", "subset"):
        for item, trace in traces[other].items():
            for i, (a, b) in enumerate(zip(plain[item]["events"], trace["events"])):
                assert a == b, f"{other} {item}: first difference at event {i}"
            assert trace == plain[item]


def test_an_items_seed_comes_from_its_id():
    assert bench_runner.item_seed(24, "T3-01") == bench_runner.item_seed(24, "T3-01")
    seeds = {bench_runner.item_seed(s, f"T{t}-{i:02d}") for s in (24, 25) for t in range(5) for i in range(40)}
    assert len(seeds) == 400 and all(0 <= s < 2 ** 31 for s in seeds)


@pytest.mark.parametrize("code", [
    "import random\nprint(random.random())",
    "import numpy as np\nprint(np.random.rand(3), np.random.default_rng().random())",
    "from sympy.core.random import random\nprint(random())",
    "print({'ash', 'birch', 'cedar', 'date', 'elm', 'fir'})",
    "def f():\n    pass\nprint(f, __file__)",
    "import os\nprint(os.getcwd())",
])
def test_the_same_script_prints_the_same_thing(code):
    a, b = (ToolRegistry.run_code(code) for _ in range(2))
    assert a["status"] == "success" and a == b


def test_the_biomedical_seed_is_fixed_and_a_scripts_own_seed_still_wins():
    code = "import numpy as np\nprint(np.random.rand())"
    runs = [ToolRegistry.run_code(code, domain="Biomedical & Life Sciences") for _ in range(2)]
    assert runs[0] == runs[1] and "rng_seed" in runs[0]
    import numpy as np
    np.random.seed(5)
    own = ToolRegistry.run_code("import numpy as np\nnp.random.seed(5)\nprint(np.random.rand())")
    assert float(own["data"]) == pytest.approx(np.random.rand())


def test_an_overflow_message_does_not_carry_a_byte_count():
    msgs = {ToolRegistry.run_code("while True:\n    print('x' * 100000)")["message"] for _ in range(2)}
    assert len(msgs) == 1


def _watched(ticks, last_active):
    orch = Orchestrator(ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger())
    orch.root_task_id = "r"
    orch.task_graph.add_task(TaskNode(task_id="r", description="d", agent_id="a", status=1))
    orch.colony.register_agent(AgentNode(agent_id="a", role="executor", status="running", parent_id=None,
                                         task="d", task_id="r"))
    orch.tick_count, orch.colony.get_agent("a").last_active = ticks, last_active
    orch.handle_deadlock()
    return orch.colony.get_agent("a").fail_reason


def test_the_watchdog_counts_heartbeats_not_seconds(monkeypatch):
    import time
    monkeypatch.setattr(time, "time", lambda: 9e9)       # any amount of wall time
    assert _watched(10, 9) is None
    assert _watched(10, 7) is None
    assert _watched(11, 7) == "Deadlock watchdog: agent non-responsive for 4 heartbeats"


def test_a_resumed_item_does_not_see_its_interrupted_attempt(tmp_path):
    left = tmp_path / "work" / "T3-01"
    left.mkdir(parents=True)
    (left / "notes.txt").write_text("old", encoding="utf-8")
    seen = []

    class Colony:
        def run(self, text):
            import tools
            seen.append(sorted(os.listdir(tools.SAFE_READ_ROOT)))
            return "1"
    bench_runner.run_bench(Colony, [{"id": "T3-01", "tier": 3, "text": "q"}], tmp_path)
    assert seen == [["artifacts"]]
    assert (tmp_path / "work" / "T3-01.attempt1" / "notes.txt").read_text(encoding="utf-8") == "old"


def test_no_uuid_or_clock_is_left_in_what_drives_a_run():
    """The files that build prompts or steer the colony. `time` stays only
    where it is recorded, never read back (thinker seconds, trace stamps)."""
    for name in ("orchestrator.py", "agent_node.py", "judge.py", "synthesizer.py", "problem_phaser.py",
                 "task_graph.py", "event_queue.py", "colony_state.py", "text_utils.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        for banned in ("import uuid", "time.time()", "time.monotonic", "perf_counter", "datetime.now"):
            assert banned not in src, f"{name}: {banned}"
