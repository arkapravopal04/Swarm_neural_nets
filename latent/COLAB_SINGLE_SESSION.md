# Project Hive — Single-Session Colab Runbook

Run the entire latent verification + Condition 1 A/B benchmark in **one Colab GPU session (within a single day)** with a single model load, fail-closed gates, and Google Drive checkpointing.

---

## What `--run single_session` executes

In one Python process (loading the base model + LoRA adapter + embedder **once**):

| Stage | What it checks | Colony runs | Est. Time (A100 40GB)* | Est. Time (L4 24GB)* |
|---|---|---|---|---|
| **G1** | `latent/checks.py` (adapter OFF) + 2 canaries (`full` + `v2`) + `SCHOOL_CHECKS`. Fails if the adapter is merged. | 2 | ~3 min | ~5 min |
| **G5** | `watch_tower_gate.py`: Stage A (adapter OFF/ON/OFF toggle, finite logits, W_a) + Stage B (structural checks) + Stage C (2 canaries, seed S), then canaries on seeds S+1..S+3 | 2 + 6 = 8 | ~10 min | ~18 min |
| **G2** | *Advisory* early signal: `off` vs `kv` vs `full` | 3 arms x (12 dev items + 2 canaries) = 42 | ~35-50 min | ~70-90 min |
| **G6** | Locked validation A/B (`off` vs `full`), the Condition 1 verdict. Validation split only (Tier 0 is never pooled in; hive_grader keeps the splits separate). | 2 arms x (25 + 2 canaries) = 54 | ~1-2 hr | ~2-3.5 hr |

\* Time estimates are rough guesses, not measurements.

- **Fail-fast by default**: if `G1`, `G5` or `G6` fails, the runner stops (override with `--continue-on-fail`). **G2 is advisory**: 12 items on one seed (one item = 8.3pp against a 2pp gate) is too noisy to stop a session, so its result is recorded in the summary (`"advisory": true`) but never stops the run or decides the verdict. An exception inside any stage is recorded as that stage's failure and `single_session_summary.json` is still written.
- **A/B gate fails closed at run level**: both arms must cover the same items, every planned item must be scored, every seed folder must hold the same items, every row must have run in the stated latent mode (base `off`, arm as labelled; `HIVE_LATENT_EXECUTOR_MODE` is ignored for A/B arms), no item may have raised, telemetry must be present on both sides, and the canaries must run cleanly in each arm.
- **Default precision is `fp16`** (`HIVE_DTYPE` unset) so Colab A100/L4 results are directly comparable with Adapter v2.1's `fp16` baseline and Kaggle T4 runs. The resolved dtype (not the env string) is recorded.
- **Hot GPU KV pool** auto-scales by VRAM (`0` below 22 GB, e.g. T4; `2048` on 24 GB L4; `4096` on >=36 GB A100).
- **Crash-resumable on Drive**: each stage writes `run_meta.json` (adapter path **and a sha256 of its files**, resolved dtype, serving mode, seed, items) and each bench folder a `bench_stamp.json`. Re-running the **exact same command** resumes from the last completed item. Changing the adapter (even retrained in place), seed, dtype or serving on an existing folder is blocked unless `--fresh` is passed. `--fresh` removes every output of the stage (answers, logs, ghosts, energy trace, old summaries, the Watch Tower verdict). **To resume after a disconnect, re-run the command without `--fresh`**: with it, every finished stage is wiped and redone. A folder started with an older version of this runner lacks the newer `run_meta.json` keys and is refused; start it again with `--fresh` or a new `--out-dir`.


---

## Step 1: Colab Notebook Setup (Cell 1)

```python
from google.colab import drive
drive.mount("/content/drive")

# Clone or pull your repo
!git clone <YOUR_REPO_URL> /content/Swarm_neural_nets
%cd /content/Swarm_neural_nets

# Install dependencies (quiet)
!pip install -q transformers peft accelerate sentence-transformers pytest
```

> **Fresh clone note**: `reasoning_benchmark/` is gitignored, so a fresh clone has **no prompts or fixtures**. Copy **only the prompts and the main fixtures**, never the whole folder: it also holds the answer keys and the sealed hold-out, and model-written code runs on this machine. The runner refuses to start on Colab if it finds them.
> ```python
> SRC, DST = '/content/drive/MyDrive/hive_private/reasoning_benchmark', '/content/Swarm_neural_nets/reasoning_benchmark'
> !mkdir -p {DST}/candidate_only {DST}/fixtures
> !cp {SRC}/candidate_only/main_prompts.jsonl {SRC}/candidate_only/tier0_prompts.jsonl {SRC}/candidate_only/asset_manifest.json {DST}/candidate_only/
> !cp -r {SRC}/fixtures/main {DST}/fixtures/
> ```

## Step 2: Dry-Run Pre-Flight Check (Cell 2 — takes ~10 seconds, no GPU load)

Verifies `bench_splits.json`, `main_prompts.jsonl`, every planned fixture, the adapter folder, the grading keys, and that each stage folder can be resumed (no config mismatch) before loading the model. It exits **1** if anything is wrong, and the real run refuses to start for the same problems:

```bash
!python latent/colab_runner.py --grade-locally \
  --run single_session \
  --adapter /content/drive/MyDrive/hive_adapters/v2.1-lora-full-lr0.0002-s0/best \
  --out-dir /content/drive/MyDrive/hive_out/single_session_v2_1 \
  --seed 24 \
  --dry-run
```

> **Grading is local.** The answer keys stay on your laptop, so pass `--grade-locally` to every command here. `G1`/`G5` still fail fast. `G2` and `G6` finish inference on Colab (their in-session verdict fails closed, because nothing can grade them there), and you grade on your laptop:
> ```bash
> python colony_gates.py latent_ab --arm <drive>/g6/full --base <drive>/g6/off
> ```

## Step 3: Launch the Single-Session Run (Cell 3)

```bash
!python latent/colab_runner.py --grade-locally \
  --run single_session \
  --adapter /content/drive/MyDrive/hive_adapters/v2.1-lora-full-lr0.0002-s0/best \
  --out-dir /content/drive/MyDrive/hive_out/single_session_v2_1 \
  --seed 24
```

Optional flags:
- `--fresh`: wipe previous outputs in `--out-dir` before starting a brand-new run.
- `--stages g1,g2,g6`: skip the Watch Tower gate (G5) when you are serving an adapter that already passed it and only want the latent result.
- `--stages g1,g5,g6`: skip the advisory `g2`.
- `--continue-on-fail`: run all stages even if an earlier stage fails.
- `--grade-locally`: grading keys are not on Colab; run the A/B inference anyway and grade on your machine (keeps fail-fast on G1/G5).
- `HIVE_DTYPE=bf16`: opt in to `bf16` explicitly if desired (default is `fp16` for cross-GPU comparability).

## Step 4: Inspect the Final Verdict

At the end of the session, check:
- `<out_dir>/single_session_summary.json` — master GO / NO-GO verdict and per-stage timings
- `<out_dir>/g5/watch_tower_gate.json` — Stage A / B / C Watch Tower Gate verdict (`promotable` is true only if all three stages passed; `--skip-canary` is never promotable). Stage C's logs are kept in `<out_dir>/g5/watch_tower_stage_c/`.
- `<out_dir>/g2/g2_summary.json` — 12-item `off` vs `kv` vs `full` A/B table
- `<out_dir>/g6/g6_summary.json` — locked validation `off` vs `full` Condition 1 verdict
