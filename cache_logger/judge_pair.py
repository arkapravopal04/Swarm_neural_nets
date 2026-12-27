"""J-5. The g6 questions twice, on one commit: the judge's thinking off, then on.

Nothing else may differ, so for each question
  - both arms run back to back in one process, and a stopped run still leaves whole pairs;
  - the thinker runs once and both arms get the same result (SharedThinker);
  - the judge draws its random numbers from its own seed (OwnDice), so a judge that samples
    does not change what the agents draw. The arms part only where the judge says something else;
  - the thinker hands over its plan and never settles the question. In a normal run its own
    answer ships whenever it has one (20 of 20 in the saved runs), and the score could
    not show the judge at all. What a normal run would ship is worked out in `score`.

Energy is not charged for the judge's thinking. One thinking critique would cost about 50
units (1,225 tokens, the median of GPU run 7) where a task is stopped at about 108, so the thinking arm would lose its second tries
and the pair would measure the budget. The real tokens and seconds are in every row (`usage`).

    python cache_logger/judge_pair.py make         # drill/judge_pair_kaggle.ipynb (questions: keep private)
    python cache_logger/judge_pair.py score DIR    # DIR holds off/ and on/ (grades with the local keys)
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import bench_runner  # noqa: E402
import fire_drill  # noqa: E402

ARMS = {"off": False, "on": True}
SEED = 24                       # g6 seed 0, as in every saved g6 run
JUDGE_THINK_TOKENS = 1536
JUDGE_THINK_FILL = 384
TOKENS_PER_ENERGY = 25          # one unit is 100 characters
NOTEBOOK = HERE / "drill" / "judge_pair_kaggle.ipynb"
_COMPARE_RUN_KEYS = ("commit", "changed_files", "dtype", "quantized", "model",
                     "model_revision", "adapter_loaded", "torch", "transformers")


def _seed_of(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


class SharedThinker:
    """One thinker result per question, for both arms, and the same dice after it."""
    settle = False              # Orchestrator._thinker_answer: hand over the plan, never the answer

    def __init__(self, thinker, folder, seed=SEED):
        self.thinker, self.folder, self.seed = thinker, Path(folder), seed

    def solve(self, request):
        key = hashlib.sha256(request.encode("utf-8")).hexdigest()[:16]
        path = self.folder / f"{key}.json"
        try:
            if path.exists():
                return dict(json.loads(path.read_text(encoding="utf-8")), shared=True)
            result = self.thinker.solve(request)
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
            return copy.deepcopy(result)
        finally:
            seed_all(_seed_of(self.seed, "after the thinker", key))


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class OwnDice:
    """The judge's call fn with random numbers of its own; the colony's are left as they were.
    Retries of the identical prompt (e.g. Judge.deep_critique empty-output retry) draw fresh seeds."""

    def __init__(self, fn, seed=SEED):
        self._fn, self._seed = fn, seed
        self._seen = {}

    def _call(self, fn, *args):
        import numpy as np
        import torch
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            key = _seed_of(self._seed, "judge", *args)
            n = self._seen.get(key, 0)
            self._seen[key] = n + 1
            with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
                torch.manual_seed(_seed_of(self._seed, "judge", n, *args))
                return fn(*args)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def __call__(self, prompt):
        return self._call(self._fn, prompt)

    def __getattr__(self, name):      # .last, .greedy, .go_on
        value = getattr(self._fn, name)
        return (lambda *args: self._call(value, *args)) if name == "go_on" else value


def config(adapter_path, arm):
    """run_config.json. The two arms differ in one key: judge_think."""
    return {"run": "g6", "seed": SEED - 24, "adapter_path": adapter_path, "root_role": "decomposer", "think_first": True,
            "think_n": 1, "think_plan": True, "thinker_settles": False,
            "judge_think_tokens": JUDGE_THINK_TOKENS, "judge_think_fill": JUDGE_THINK_FILL, "judge_think": ARMS[arm]}


# ---------------- on the GPU ----------------

def set_arm(arm):
    os.environ.pop("HIVE_BUDGET_OVERRIDE", None)
    os.environ.update(
        HIVE_SERVING="v2",
        HIVE_LATENT="off",
        HIVE_JUDGE_THINK="1" if ARMS[arm] else "0",
        HIVE_JUDGE_THINK_TOKENS=str(JUDGE_THINK_TOKENS),
        HIVE_JUDGE_THINK_FILL=str(JUDGE_THINK_FILL),
    )


def _clear_claims(out):
    for old in (Path(out) / "claims").glob("*"):
        old.unlink()


def _has_answers(out, arm):
    arm_dir = Path(out) / arm
    ans = arm_dir / "answers.jsonl"
    if ans.exists() and ans.read_text(encoding="utf-8").strip():
        return True
    return any(p.read_text(encoding="utf-8").strip() for p in (arm_dir / "items").glob("*/answers.jsonl"))


def _run_fingerprint(info):
    return {k: info.get(k) for k in _COMPARE_RUN_KEYS}


def claim(out, item_id):
    """True for the one worker that gets this question."""
    folder = Path(out) / "claims"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(folder / item_id, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def run_pairs(items, out, make_colony, stop_at=None):
    """Every question nobody has taken, off then on. make_colony(arm, folder) -> a colony factory.
    No new question is started after stop_at."""
    out = Path(out)
    for item in items:
        if stop_at and time.time() > stop_at:
            print("[pair] time is up: no new question is started", flush=True)
            break
        if not claim(out, item["id"]):
            continue
        for arm in ARMS:
            set_arm(arm)
            folder = out / arm / "items" / item["id"]
            t = time.time()
            rows = bench_runner.run_bench(make_colony(arm, folder), [item], folder, seed=SEED)
            state = rows[0]["status"] if rows else "already done"
            print(f"[pair] {item['id']} {arm}: {state}, {(time.time() - t) / 60:.0f} min", flush=True)


def leave():
    """Kaggle drops all output of a session it stops at 12 h: give up the question in hand instead."""
    os.write(1, b"[pair] hard stop: the question in hand is not finished\n")
    os._exit(3)


def worker(args):
    out = Path(args.out)
    if args.leave_at:
        timer = threading.Timer(max(0, args.leave_at - time.time()), leave)
        timer.daemon = True
        timer.start()
    items = json.loads((out / "items.json").read_text(encoding="utf-8"))
    os.environ["HIVE_ONE_GPU"] = "1"
    set_arm("off")
    import gate_worker
    import main as hive_main
    from sentence_transformers import SentenceTransformer
    from thinker import Thinker
    cfg = {arm: json.loads((out / arm / "run_config.json").read_text(encoding="utf-8")) for arm in ARMS}
    model, tokeniser = hive_main.load_model(cfg["off"]["adapter_path"])
    embedder = SentenceTransformer(hive_main.EMBED_MODEL_NAME, device="cpu")
    raw_calls = {}
    for arm in ARMS:
        set_arm(arm)
        raw_calls[arm] = hive_main.build_call_fns(model, tokeniser)
    thinker = SharedThinker(Thinker(model, tokeniser, n=cfg["off"]["think_n"], settle=False), out / "thinker")

    def make_colony(arm, folder):
        judge_fn, synth_fn = raw_calls[arm]
        return gate_worker.colony_factory(cfg[arm], str(folder), model, tokeniser, embedder,
                                          OwnDice(judge_fn), synth_fn, thinker=thinker)
    make_colony("off", out / "check")()      # a colony that cannot be built fails here, not question by question
    run_info = fire_drill.describe_run(model)
    fp = _run_fingerprint(run_info)
    has_done = any(_has_answers(out, arm) for arm in ARMS)
    for existing in sorted(out.glob("run_w*.json")):
        if not has_done and existing.name == f"run_{args.name}.json":
            continue
        old_fp = _run_fingerprint(json.loads(existing.read_text(encoding="utf-8")))
        if old_fp != fp:
            raise RuntimeError(f"{out} holds results from another run ({existing.name}: {old_fp} != {fp}); "
                               "use a fresh folder instead of resuming")
    (out / f"run_{args.name}.json").write_text(json.dumps(run_info), encoding="utf-8")
    print("[pair] ready", flush=True)
    run_pairs(items, out, make_colony, args.stop_at)


def start(items, adapter_path, out):
    """The files both workers read. Claims of a stopped run are dropped: answered questions are skipped anyway."""
    out = Path(out)
    has_done = any(_has_answers(out, arm) for arm in ARMS)
    for arm in ARMS:
        (out / arm).mkdir(parents=True, exist_ok=True)
        cfg_path = out / arm / "run_config.json"
        new_cfg = config(adapter_path, arm)
        if cfg_path.exists() and _has_answers(out, arm):
            old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if old_cfg != new_cfg:
                raise RuntimeError(f"{out / arm} already has answers under different settings "
                                   f"({old_cfg} != {new_cfg}); use a fresh folder")
        cfg_path.write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    if not has_done:
        for old in out.glob("run_w*.json"):
            old.unlink()
    _clear_claims(out)


def launch(out, gpus, hours, leave_after):
    """One worker per GPU: no new question after `hours`, everything stopped after `leave_after`.
    All output goes to worker.log, the short lines here. Returns the exit codes."""
    ft = str(HERE.parent / "fine_tune_v2")
    if ft not in sys.path:
        sys.path.insert(0, ft)
    from parallel import run_jobs
    out, now = Path(out), time.time()
    _clear_claims(out)
    lock = threading.Lock()
    with open(out / "worker.log", "a", encoding="utf-8", errors="replace") as log:
        def sink(text):
            with lock:
                log.write(text)
                log.flush()
                if re.match(r"\[w\d+\] (?:\[pair\]|starting|exited|not ready\b|\w*Error\b|torch\.\S*Error|\w*Exception\b)", text):
                    print(text, end="", flush=True)
        return run_jobs([{"name": f"w{g}", "gpu": g, "cmd": [sys.executable, str(HERE / "judge_pair.py"), "worker", "--out", str(out),
                                                             "--name", f"w{g}", "--stop-at", str(now + hours * 3600),
                                                             "--leave-at", str(now + leave_after * 3600)]} for g in range(gpus)],
                        sink=sink, ready_marker="[pair] ready")


def _thinker_seconds(row):
    return float(((row.get("usage") or {}).get("thinker") or {}).get("seconds") or 0.0)


def _colony_seconds(row):
    return max(0.0, float(row.get("seconds") or 0.0) - _thinker_seconds(row))


def collect(out, items):
    """Join the question folders of each arm. Returns {arm: ids with no answer}."""
    missing = {}
    for arm in ARMS:
        folders = [d for d in sorted((Path(out) / arm / "items").glob("*")) if d.is_dir()]
        missing[arm] = bench_runner.merge_shards(items, Path(out) / arm, folders)
    return missing


def progress(out, items):
    missing = collect(out, items)
    both = [i["id"] for i in items if i["id"] not in missing["off"] + missing["on"]]
    lines = [f"{len(both)} of {len(items)} questions done in both arms"]
    lines += [f"  {arm}: no answer yet for {', '.join(ids)}" for arm, ids in missing.items() if ids]
    arm_rows = {arm: fire_drill.read_jsonl(Path(out) / arm / "summary.jsonl") for arm in ARMS}
    think_s = sum(_thinker_seconds(r) for rows in arm_rows.values() for r in rows)
    if think_s > 0:
        lines.append(f"  shared thinker: {think_s / 3600:.1f} h")
    for arm in ARMS:
        rows = arm_rows[arm]
        judge = [(r.get("usage") or {}).get("judge", {}) for r in rows]
        lines.append(f"  {arm}: {sum(_colony_seconds(r) for r in rows) / 3600:.1f} h of colony work, "
                     f"{sum(j.get('calls', 0) for j in judge)} judge calls, {sum(j.get('tokens_out', 0) for j in judge)} judge tokens")
        lines += [f"  {arm} ERROR {r['id']}: {str(r['error'])[:150]}" for r in rows if r.get("error")]
        lines += [f"  {arm} THINKER ERROR {r['id']}: {str(r['thinker_error'])[:150]}" for r in rows if r.get("thinker_error")]
    return "\n".join(lines)


# ---------------- reading it, with the local keys ----------------

FIXES = {
    "H-3/J-6 full critique kept": re.compile(r"\[judge-full\]"),
    "J-4 rests on an earlier result": re.compile(r"\[earlier-figures\]"),
    "J-8 correction passed on": re.compile(r"^\s*\[retry-note\][^\n]*Checked by code:", re.M),
    "J-9 false equation told": re.compile(r"\[false-equation\]"),
    "J-10 repeated report": re.compile(r"\[same-report\]"),
    "J-15 reason in the retry note": re.compile(r"^\s*\[retry-note\][^\n]*REJECTED BY REVIEW -- ", re.M),
}


def before_first_critique(log):
    """What the agents did until the judge first spoke."""
    done = []
    for line in log.splitlines():
        if "[judge-full]" in line:
            break
        if "action=" in line:
            done.append(line.strip())
    return done


def sign_test(gained, lost):
    """How often a fair coin gives a split at least this uneven."""
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n) if n else 1.0


def score(folder, out_root=None):
    import read_logs
    folder = Path(folder)
    cfg = {arm: json.loads((folder / arm / "run_config.json").read_text(encoding="utf-8")) for arm in ARMS}
    differ = [k for k in {*cfg["off"], *cfg["on"]} if cfg["off"].get(k) != cfg["on"].get(k)]
    run_infos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("run_w*.json"))]
    marks, rows, logs, asked, stamps = {}, {}, {}, {}, {}
    for arm in ARMS:
        d = folder / arm
        marks[arm], problems = read_logs.grade_run(d)
        rows[arm] = {r["id"]: r for r in fire_drill.read_jsonl(d / "summary.jsonl")}
        logs[arm] = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in (d / "logs").glob("*.log")}
        stamp_path = d / bench_runner.RUN_STAMP_FILE
        if stamp_path.exists():
            stamps[arm] = json.loads(stamp_path.read_text(encoding="utf-8"))
        out = Path(out_root or HERE / "out") / "judge_pair"
        summary = read_logs.read_run(d, "text", out)
        asked[arm] = summary, fire_drill.read_jsonl(out / read_logs.run_name(d) / "questions.jsonl")
    both_answered = sorted(set(marks["off"]) & set(marks["on"]))
    thinker_errored = [i for i in both_answered if any(rows[a].get(i, {}).get("thinker_error") for a in ARMS)]
    ids = [i for i in both_answered if i not in thinker_errored]
    right = {a: {i for i in ids if (marks[a][i] or 0) >= 1.0} for a in ARMS}
    gained, lost = sorted(right["on"] - right["off"]), sorted(right["off"] - right["on"])
    same_start = [i for i in ids
                  if (s_off := before_first_critique(logs["off"].get(i, "")))
                  and s_off == before_first_critique(logs["on"].get(i, ""))]
    thinker_path = folder / "off" / "thinker.jsonl"
    thinker_meta = {r["id"]: r for r in fire_drill.read_jsonl(thinker_path)} if thinker_path.exists() else {}
    thinker = {i: rows["off"][i].get("fallback_answer") for i in ids}
    alone = {i for i in ids
             if thinker_meta.get(i, {}).get("fallback_scorable", True)
             and read_logs.grade_text(problems[i], thinker[i] or "") == "right"}

    why = []
    if differ != ["judge_think"]:
        why.append(f"the settings differ in {sorted(differ)}, not only in judge_think")
    if len({json.dumps(_run_fingerprint(r), sort_keys=True) for r in run_infos}) != 1:
        why.append("the workers ran different code or precision (or run_w*.json is missing)")
    else:
        if any(not r.get("commit") or (r.get("changed_files") or 0) != 0 for r in run_infos):
            why.append("workers ran with uncommitted changes or unknown git commit")
        if any(r.get("quantized") or r.get("adapter_loaded") is False for r in run_infos):
            why.append("workers ran quantized or without the LoRA adapter")
    if set(stamps) == set(ARMS):
        non_jt = {k for k in {*stamps["off"], *stamps["on"]} if not k.startswith("HIVE_JUDGE_THINK")
                  and stamps["off"].get(k) != stamps["on"].get(k)}
        if non_jt:
            why.append(f"bench_stamp.json differs outside judge thinking: {sorted(non_jt)}")
        if stamps["off"].get("HIVE_JUDGE_THINK") == "1" or stamps["on"].get("HIVE_JUDGE_THINK") != "1":
            why.append("bench_stamp.json does not confirm off=0 and on=1 for HIVE_JUDGE_THINK")
    if len(ids) < 18:
        why.append(f"only {len(ids)} whole pairs (needs 18)")
    if len(same_start) < 0.9 * len(ids):
        why.append(f"only {len(same_start)} of {len(ids)} pairs were the same up to the first critique (needs 9 in 10)")
    lines = [f"J-5 {'FAIL' if why else 'PASS'}   {len(ids)} whole pairs, {len(same_start)} the same up to the first critique"]
    if thinker_errored:
        lines.append(f"  dropped for thinker_error: {thinker_errored}")
    lines += [f"  {w}" for w in why]
    lines += ["", "question   judge off   judge on   critiques off/on   thinker alone"]
    for i in ids:
        n = [rows[a][i].get("tier3_accept", 0) + rows[a][i].get("tier3_reject", 0) + rows[a][i].get("tier3_no_verdict", 0)
             for a in ARMS]
        lines.append(f"  {i:9s} {'right' if i in right['off'] else '-':11s} {'right' if i in right['on'] else '-':10s} "
                     f"{n[0]:>4d}/{n[1]:<12d} {'right' if i in alone else '-'}")
    think_total = sum(_thinker_seconds(rows[a][i]) for a in ARMS for i in ids)
    lines += ["", f"hive's own answer right: judge off {len(right['off'])}, judge on {len(right['on'])} of {len(ids)}",
              f"  gained by thinking {gained or 'none'}, lost {lost or 'none'}; a fair coin splits this unevenly "
              f"{sign_test(len(gained), len(lost)):.0%} of the time",
              f"  the thinker alone: {len(alone)}. That answer ships in a normal run, whatever the judge says",
              f"  shared thinker: {think_total / 60:.0f} min across {len(ids)} pairs (excluded from colony time below)"]
    for arm in ARMS:
        _, questions = asked[arm]
        paired_q = [q for q in questions if q["item"] in ids]
        wrong_q = [q for q in paired_q if q["wrong_seen"]]
        right_q = [q for q in paired_q if q["right_seen"]]
        caught = sum(1 for q in wrong_q if q["caught"])
        alarms = sum(1 for q in right_q if q["false_alarm"])
        late = [q["item"] for q in paired_q if q["last"] == "accept" and q["truths"][-1] == "wrong"
                and "reject" in q["verdicts"][:-1]]
        use = [(rows[arm][i].get("usage") or {}).get("judge", {}) for i in ids]
        tokens, seconds = sum(u.get("tokens_out", 0) for u in use), sum(u.get("seconds", 0) for u in use)
        colony_s = sum(_colony_seconds(rows[arm][i]) for i in ids)
        no_verdict = sum(rows[arm][i].get("tier3_no_verdict", 0) for i in ids)
        asked_again = sum(rows[arm][i].get("tier3_asked_again", 0) for i in ids)
        same_rep = sum(rows[arm][i].get("tier3_same_report", 0) for i in ids)
        text = "\n".join(logs[arm].get(i, "") for i in ids)
        lines += ["", f"===== judge thinking {arm} =====",
                  f"  final checks: caught {caught}/{len(wrong_q)} questions with a wrong answer, "
                  f"rejected a right one on {alarms}/{len(right_q)}",
                  f"  wrong final answers accepted on a retry after a reject (J-10): {late or 'none'}",
                  f"  judge: {sum(u.get('calls', 0) for u in use)} calls, {tokens} tokens, {seconds / 60:.0f} min "
                  f"of {colony_s / 60:.0f} colony min; it would be {tokens // TOKENS_PER_ENERGY} energy, not charged",
                  f"  no verdict {no_verdict}, asked again {asked_again} (J-6); repeated reports skipped {same_rep} (J-10)",
                  f"  tasks given up on {sum(rows[arm][i]['abandoned'] for i in ids)}, crashes in the logs {text.count('Traceback (most recent call last)')}",
                  "  seen in the logs: " + ", ".join(f"{k} {len(pat.findall(text))}" for k, pat in FIXES.items())]
    return "\n".join(lines)


# ---------------- the notebook ----------------

def _setup():
    import retry_check
    return retry_check._SETUP.replace("cache_logger/retry_check.py", "cache_logger/judge_pair.py") + "\n\n" + fire_drill.CELLS[2][1]


CELLS = [
    """# 1 of 4. J-5: the 20 g6 questions twice on one commit, the judge's thinking off and on.
# Before: push the repo, GPU T4 x2, Internet ON, attach the adapter-v2 dataset, keep this notebook PRIVATE.
# Then: Save Version -> Save & Run All (it runs without the browser). About 6 to 9 hours.
__SETUP__""",
    """# 2 of 4. The questions and the settings
import glob, json, shutil
ITEMS = json.loads(r'''__ITEMS__''')
OUT = '/kaggle/working/judge_pair'
ADAPTER = 'v2.1-lora-full-lr0.0002-s0/best'
hits = sorted(h for h in glob.glob(f'/kaggle/input/**/{ADAPTER}/adapter_model.safetensors', recursive=True)
              if '/adapters_pack/' not in h)
assert hits, f'attach the adapter-v2 dataset (needs {ADAPTER})'
sys.path.insert(0, os.path.join(os.getcwd(), 'cache_logger'))
import judge_pair, torch
GPUS = torch.cuda.device_count()
assert GPUS == 2, f'choose GPU T4 x2 (found {GPUS})'
judge_pair.start(ITEMS, os.path.dirname(hits[0]), OUT)
print(len(ITEMS), 'questions,', GPUS, 'workers')""",
    """# 3 of 4. The run, one worker per GPU. If it stops, run this cell and cell 4 again: finished questions are kept.
codes = judge_pair.launch(OUT, GPUS, hours=9, leave_after=11)      # Kaggle stops a session at 12 h and drops its output
print('exit codes', codes)""",
    """# 4 of 4. What there is, and the zip (the grading is done at home)
print(judge_pair.progress(OUT, ITEMS))
shutil.make_archive('/kaggle/working/judge_pair', 'zip', OUT)
print('\\ndownload /kaggle/working/judge_pair.zip')""",
]


def write_notebook(items):
    payload = json.dumps(items, ensure_ascii=True, indent=1).replace("'''", r"\u0027\u0027\u0027")
    cells = [{"id": f"cell-{k}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": src.replace("__SETUP__", _setup()).replace("__ITEMS__", payload).splitlines(keepends=True)}
             for k, src in enumerate(CELLS)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def g6_items():
    prompts = bench_runner.load_prompts(fire_drill.PROMPTS)
    dev = json.loads((HERE.parent / "bench_splits.json").read_text(encoding="utf-8"))["dev"]
    ids = sorted((i for i in dev if i in prompts and i[:2] in ("T3", "T4")), key=lambda i: i[:2], reverse=True)
    return [prompts[i] for i in ids]      # tier 4 first: the long ones must not start late


def make(args):
    items = g6_items()
    write_notebook(items)
    print(f"{len(items)} questions -> {NOTEBOOK}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sub.add_parser("score").add_argument("dir")
    w = sub.add_parser("worker")
    w.add_argument("--out", required=True)
    w.add_argument("--name", required=True)
    w.add_argument("--stop-at", type=float)
    w.add_argument("--leave-at", type=float)
    a = ap.parse_args()
    if a.cmd == "score":
        sys.stdout.reconfigure(errors="replace")
        print(score(a.dir))
    else:
        {"make": make, "worker": worker}[a.cmd](a)
