"""
gate_worker.py -- one colony-gates worker on one GPU.

colony_gates_kaggle.ipynb starts one per T4 (fine_tune_v2/parallel.py pins each
with CUDA_VISIBLE_DEVICES). Before this, device_map="auto" spread one model
over both cards, whose layers run in turn, so the second card added no speed.

Reads run_config.json and items.json from --out, answers every --of-th item
from the --shard-th into <out>/shard<k>, and resumes a half-done folder.
bench_runner.merge_shards joins the shards. The HIVE_* settings come from the
notebook's environment.
"""
import argparse
import json
import os
import sys
import uuid


def colony_factory(cfg, out, model, tokeniser, embedder, judge_fn, synth_fn, thinker=None):
    """The notebook's new_colony(): fresh memory per item, so no item reuses
    another's answers and results do not depend on item order. `thinker`: one
    to use instead of building it from cfg."""
    from colony_state import ColonyState
    from event_queue import Messenger
    from judge import Judge
    from memory_state import MemoryStore
    from orchestrator import Orchestrator
    from problem_phaser import Problem_Phaser
    from synthesizer import Synthesizer
    from task_graph import TaskGraph
    from thinker import Thinker

    def new_colony():
        store = MemoryStore(ghost_persist_path=os.path.join(out, "ghosts", uuid.uuid4().hex[:8]),
                            embed_model=embedder)
        return Orchestrator(
            ColonyState(initial_budget=100, goal_embedding=None), TaskGraph(), Messenger(),
            phaser=Problem_Phaser(model, tokeniser, embed_model=embedder),
            judge=Judge(llm_call_fn=judge_fn), memory_store=store,
            synthesizer=Synthesizer(llm_call_fn=synth_fn),
            model=model, tokeniser=tokeniser, embed_model=embedder,
            energy_trace_path=os.path.join(out, "energy_trace.jsonl"), root_role=cfg["root_role"],
            thinker=(thinker if thinker is not None else
                     (Thinker(model, tokeniser, n=cfg["think_n"], settle=cfg["run"] != "g5")
                      if cfg["think_first"] else None)),
            think_plan=cfg["think_plan"])
    return new_colony


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--of", type=int, required=True)
    a = ap.parse_args(argv)
    with open(os.path.join(a.out, "run_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(a.out, "items.json"), encoding="utf-8") as f:
        items = json.load(f)

    os.environ["HIVE_ONE_GPU"] = "1"
    import bench_runner
    import main as hive_main
    from sentence_transformers import SentenceTransformer

    model, tokeniser = hive_main.load_model(cfg["adapter_path"])
    embedder = SentenceTransformer(hive_main.EMBED_MODEL_NAME, device="cpu")
    judge_fn, synth_fn = hive_main.build_call_fns(model, tokeniser)
    out = os.path.join(a.out, f"shard{a.shard}")
    os.makedirs(out, exist_ok=True)
    make = colony_factory(cfg, out, model, tokeniser, embedder, judge_fn, synth_fn)
    make()   # a colony that cannot be built fails here, not item by item
    print("[gate_worker] ready", flush=True)
    rows = bench_runner.run_bench(make, items, out, seed=24 + cfg["seed"], shard=(a.shard, a.of))
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
