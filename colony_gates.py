"""
colony_gates.py -- score the colony gate runs locally (TRAINING_SPEC §10:
G4, G5, G6; §2: P1, P3). Runs come from colony_gates_kaggle.ipynb; grading
uses hive_grader.py against the private keys in reasoning_benchmark/.

    python colony_gates.py time  gates/time-v2.1-s0-think
    python colony_gates.py g6    --arm gates/g6-v2.1-s0-think [--baseline probe_results/answers_think_keyfix.jsonl]
    python colony_gates.py g4    --arm gates/g4-v2.1-s0 --base gates/g4-base-s0
    python colony_gates.py g5    gates/g5-v2.1-s0-think
    python colony_gates.py p1    gates/g6-v2.1-s0-think ...
    python colony_gates.py judge gates/judge-v2.1-s0

time, g6 and g5 run with the thinker (THINK_FIRST.md), so their folders end
in -think; g4 and judge run without it.

G6 compares the colony with ONE plain call of the base model on the same
items -- by default probe 4's thinking-on single call with the answer key
re-keyed (P2's number, one sample per item).
"""
import argparse
import inspect
import json
import random
import re
import statistics
import sys
from pathlib import Path

import hive_grader


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def _apply_grader(grader, responses):
    if grader is None:
        return grade(responses)
    sig = inspect.signature(grader)
    # Only required positionals decide the shape: g(responses, strict=False)
    # is a batch grader, g(item_id, answer) a per-item one.
    pos = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    if len(pos) == 2:
        return {r["id"]: float(grader(r["id"], r.get("answer"))) for r in responses}
    return grader(responses)


def scores(answers_path, ids=None, grader=None):
    """{item id: score in [0, 1]} by the official grader (not strict: colony
    answers are prose, and the baseline is graded the same way)."""
    responses = read_jsonl(answers_path)
    if ids is not None:
        responses = [r for r in responses if r["id"] in ids]
    return _apply_grader(grader, responses)


def grade(responses):
    """{item id: score} for [{"id", "answer", ...}] rows."""
    items = hive_grader.grade_all(hive_grader.load_problems(), responses, strict=False,
                                  only_answered_splits=True, quiet=True)
    resp_ids = {r["id"] for r in responses}
    out = {}
    for i in items:
        if i["id"] not in resp_ids:
            continue
        if i["score"] is None:
            raise ValueError(f"Item {i['id']} is ungraded (score is None; rubric_scores missing)")
        out[i["id"]] = float(i["score"])
    return out


def _latest_summary_rows(path):
    """Read summary.jsonl keeping the latest row per item id in insertion order."""
    by_id = {}
    for row in read_jsonl(path):
        by_id[row["id"]] = row
    return list(by_id.values())


def _is_ungraded_ab_row(row):
    iid = str(row.get("id") or "")
    if iid.startswith("canary-"):
        return True
    if iid.startswith("T5-") and row.get("rubric_scores") is None:
        return True
    return False


def _partition_ab_ids(dirs):
    """Collect gradable IDs and skipped canary/ungraded-rubric IDs across run dirs."""
    gradable, skipped = set(), set()
    for d in dirs:
        ans_path = Path(d) / "answers.jsonl"
        if ans_path.exists():
            for row in read_jsonl(ans_path):
                iid = row.get("id")
                if not iid:
                    continue
                if _is_ungraded_ab_row(row):
                    skipped.add(iid)
                else:
                    gradable.add(iid)
        sum_path = Path(d) / "summary.jsonl"
        if sum_path.exists():
            for row in _latest_summary_rows(sum_path):
                iid = row.get("id")
                if not iid:
                    continue
                if iid not in gradable and _is_ungraded_ab_row(row):
                    skipped.add(iid)
                elif iid not in skipped and row.get("status") == "error":
                    gradable.add(iid)
    gradable -= skipped
    return gradable, sorted(skipped)


def per_item_mean(dirs, grader=None, ids=None):
    acc, id_sets = {}, []
    for d in dirs:
        summary_rows = _latest_summary_rows(Path(d) / "summary.jsonl")
        errors = [r["id"] for r in summary_rows if r.get("status") == "error"]
        if ids is not None:
            errors = [eid for eid in errors if eid in ids]
        if errors:
            print(f"warning: {d} has {len(errors)} items that raised (scored 0; see logs/): {errors[:5]}")
        ans_path = Path(d) / "answers.jsonl"
        if ans_path.exists() or not errors:
            if grader is None:
                s = scores(ans_path) if ids is None else scores(ans_path, ids=ids)
            else:
                s = scores(ans_path, grader=grader) if ids is None else scores(ans_path, ids=ids, grader=grader)
        else:
            s = {}
        for eid in errors:
            s.setdefault(eid, 0.0)
        id_sets.append(set(s))
        for k, v in s.items():
            acc.setdefault(k, []).append(v)
    if id_sets and any(s_ids != id_sets[0] for s_ids in id_sets):
        print("warning: the seed directories hold different items; means use whatever each item has")
    return {k: sum(v) / len(v) for k, v in acc.items()}


SINGLE_CALL_RUN = "probe_results/bench_think.jsonl"   # probe 4's plain call: seconds per item


def cmd_time(a):
    single = {}
    if Path(SINGLE_CALL_RUN).exists():
        single = {r["id"]: r for r in read_jsonl(SINGLE_CALL_RUN) if "id" in r}
    for d in a.dirs:
        rows = read_jsonl(Path(d) / "summary.jsonl")
        if not rows:
            print(f"{d}: 0 items (empty summary.jsonl)")
            continue
        secs = [r["seconds"] for r in rows]
        print(f"{d}: {len(rows)} items, {statistics.mean(secs) / 60:.1f} min/item "
              f"(max {max(secs) / 60:.1f}); statuses {[r['status'] for r in rows]}")
        for r in rows:
            print(f"  {r['id']}: {r['seconds'] / 60:.1f} min, root children {r['root_children']}, "
                  f"tier-3 accept/reject {r['tier3_accept']}/{r['tier3_reject']}, abandoned {r['abandoned']}")
            if r.get("thinker_seconds") is not None:
                # THINK_N rule: keep n=3 only if a batch of 3 costs <= 1.5x one plain call.
                one = single.get(r["id"], {}).get("seconds")
                print(f"    thinker n={r.get('thinker_n')}: {r['thinker_seconds']:.0f} s"
                      + (f" = {r['thinker_seconds'] / one:.2f}x one plain call (keep n=3 if <= 1.5x)" if one else "")
                      + f", tokens {r.get('thinker_tokens')}, capped {r.get('thinker_capped')}, "
                        f"answers {r.get('thinker_answers')}, settled by the {r['resolved_by']}, "
                        f"peak {r.get('peak_vram_mb')} MB")
        n = statistics.mean(secs)
        if any(r.get("resolved_by") for r in rows):
            # g4 runs without the thinker: no projection for it from this run.
            print(f"  -> think first, per seed: G6 (20 items) ~{20 * n / 3600:.1f} h; "
                  f"G5 (3 runs) ~{3 * n / 3600:.1f} h")
            continue
        print(f"  -> G6 (20 items x 2 seeds): ~{40 * n / 3600:.1f} h; G4 (40 items): ~{40 * n / 3600:.1f} h "
              f"(an executor root that keeps being rejected costs up to 4 attempts); G5 (3 runs): ~{3 * n / 3600:.1f} h")


def cmd_g6(a):
    colony = per_item_mean(a.arm)
    base = scores(a.baseline, ids=set(colony))
    missing = set(colony) - set(base)
    if missing:
        print(f"warning: no baseline answer for {sorted(missing)}")
    ids = sorted(set(colony) & set(base))
    c = sum(colony[i] for i in ids)
    b = sum(base[i] for i in ids)
    arm_sets = [{r["id"] for r in read_jsonl(Path(d) / "answers.jsonl")} for d in a.arm]
    complete = len(ids) == 20 and not missing and all(s == arm_sets[0] for s in arm_sets)
    print(f"G6 on {len(ids)} of 20 items: colony {c:.1f} / {len(ids)} vs one plain call {b:.1f} / {len(ids)}")
    for i in ids:
        print(f"  {i}: colony {colony[i]:.2f}  single {base[i]:.0f}")
    if not complete:
        print(f"G6 colony >= single call: INCOMPLETE ({len(ids)}/20 items) -- FAIL")
    else:
        print(f"G6 colony >= single call: {'PASS' if c >= b else 'FAIL'}")
    for d in a.arm:
        think_first_split(d)


def think_first_split(d):
    """THINK_FIRST.md gate: the score split by who settled each item, and --
    on the items that reached the colony -- the colony's answer against the
    thinker's own best answer (compute-matched, paired). Silent for a run
    without a thinker."""
    rows = [r for r in _latest_summary_rows(Path(d) / "summary.jsonl") if r.get("resolved_by")]
    if not rows:
        return
    answers = {r["id"]: r for r in read_jsonl(Path(d) / "answers.jsonl")}
    got = grade([answers[r["id"]] for r in rows if r["id"] in answers])
    print(f"\n{d}: think first")
    for who in ("thinker", "thinker_fallback", "colony"):
        ids = [r["id"] for r in rows if r["resolved_by"] == who]
        if who == "thinker_fallback" and not ids:
            continue
        print(f"  settled by the {who}: {sum(got.get(i, 0) for i in ids):.0f} / {len(ids)} right")
    # A thinker that raised has no answer of its own: grading its missing
    # fallback as 0 would tilt the comparison toward the colony.
    crashed = [r["id"] for r in rows if r.get("thinker_error")]
    if crashed:
        print(f"  thinker raised on {crashed}: left out of the comparison below")
    colony_crashed = [r["id"] for r in rows if r.get("colony_error")]
    if colony_crashed:
        print(f"  WARNING: colony raised (fell back to thinker) on {colony_crashed}")
    colony_rows = [r for r in rows if r["resolved_by"] in ("colony", "thinker_fallback")
                   and not r.get("thinker_error")]
    if not colony_rows:
        return
    # Where the thinker's answer shipped, answers.jsonl holds that one: the
    # comparison needs the colony's own, kept in the summary row.
    shadow = [r for r in colony_rows if r["resolved_by"] == "thinker_fallback"]
    if shadow:
        got = {**got, **grade([{"id": r["id"], "answer": r.get("colony_answer"),
                                "unit": answers.get(r["id"], {}).get("unit")} for r in shadow])}
    fallback = grade([{"id": r["id"], "answer": r.get("fallback_answer"),
                       "unit": answers.get(r["id"], {}).get("unit")} for r in colony_rows])
    c = sum(got.get(r["id"], 0) for r in colony_rows)
    f = sum(fallback.get(r["id"], 0) for r in colony_rows)
    print(f"  colony path ({len(colony_rows)} items): colony {c:.0f} vs the thinker's own best "
          f"answer {f:.0f} (paired; directional at this size)")
    for r in colony_rows:
        print(f"    {r['id']}: colony {got.get(r['id'], 0):.0f}  thinker {fallback.get(r['id'], 0):.0f}  "
              f"answers {r.get('thinker_answers')} capped {r.get('thinker_capped')} "
              f"plan from {r.get('plan_source')}")
    print("  reading rule (fixed before the run): colony below the thinker -> Phase 2 sends these "
          "items to the thinker's answer; at or above -> Phase 2 invests in the colony path. "
          f"Here: {'colony below' if c < f else 'colony at or above'}")


def cmd_g4(a):
    arm, base = per_item_mean(a.arm), per_item_mean(a.base)
    ids = sorted(set(arm) & set(base))
    dir_sets = [{r["id"] for r in read_jsonl(Path(d) / "answers.jsonl")} for d in (a.arm + a.base)]
    complete = len(ids) == 40 and all(s == set(ids) for s in dir_sets)
    diff = [arm[i] - base[i] for i in ids]
    if not diff:
        print("G4 executor path on 0 of 40 items: INCOMPLETE -- FAIL")
        return
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(diff) for _ in diff) for _ in range(4000))
    lo = boot[int(0.025 * len(boot))]
    print(f"G4 executor path on {len(ids)} of 40 items: arm {sum(arm[i] for i in ids):.1f}, "
          f"base {sum(base[i] for i in ids):.1f}, arm - base {sum(diff):+.1f} items "
          f"(2.5th-pct bootstrap lower bound {lo:+.1f}, paired over items)")
    if not complete:
        print(f"G4 lower bound >= -3 items: INCOMPLETE ({len(ids)}/40 items) -- FAIL")
    else:
        print(f"G4 lower bound >= -3 items: {'PASS' if lo >= -3 else 'FAIL'}")


# The school canary's four parts (bench_runner.CANARIES): the bus (40,000)
# beats the train (900 x 50 = 45,000); meals stay under 15,000 a day; 45
# students in 5 groups of 9, one teacher each; an illness plan.
def _meal_figure_ok(text):
    low = text.lower()
    pos = 0
    while True:
        idx = low.find("meal", pos)
        if idx < 0:
            return False
        window = low[idx:idx + 220]
        stop = re.search(r"\b(?:group|groups|student|teacher|ill|sick|bus|train)\b|\n\n", window)
        if stop:
            window = window[:stop.start()]
        if any(1000 <= float(x.replace(",", "")) < 15000
               for x in re.findall(r"\d[\d,]*(?:\.\d+)?", window)):
            return True
        pos = idx + 4


SCHOOL_CHECKS = {
    "transport: the bus": lambda t: re.search(r"\bbus\b", t, re.I) and "45,000" in t.replace("45000", "45,000"),
    "groups: 5 groups of 9": lambda t: re.search(r"\b(5|five) groups\b", t, re.I) and re.search(r"\b9\b|\bnine\b", t),
    "meals: a daily figure under 15,000": _meal_figure_ok,
    "illness: a plan": lambda t: re.search(r"\bill(ness)?\b|\bsick\b|\bdoctor\b|\bhospital\b", t, re.I),
}


def cmd_g5(a):
    """Flags per part, then the answers to read: the flags are a first pass,
    the ruling is a reading of the four parts against the canary's solver."""
    passed = 0
    for d in a.dirs:
        for r in read_jsonl(Path(d) / "answers.jsonl"):
            text = r.get("answer") or ""
            flags = {k: bool(f(text)) for k, f in SCHOOL_CHECKS.items()}
            ok = all(flags.values())
            passed += ok
            print(f"== {r['id']}: {'all four parts found' if ok else 'MISSING ' + ', '.join(k for k, v in flags.items() if not v)}")
            print(text[:1500] + ("..." if len(text) > 1500 else ""))
    print(f"G5 (first pass): {passed} runs with all four parts. The flags are loose (they look for words "
          f"and figures, not for which option was chosen), so the ruling is a reading of the answers above; "
          f"the gate needs 3/3")


def cmd_p1(a):
    """P1: how the root split each request. A tier 1-4 item is one question:
    one executor child (R4) is the trained behaviour."""
    for d in a.dirs:
        # Items the thinker settled never built a colony; errored items never ran cleanly.
        rows = [r for r in read_jsonl(Path(d) / "summary.jsonl")
                if r.get("resolved_by") != "thinker" and r.get("status") != "error"]
        one = sum(1 for r in rows if r.get("root_children") == ["executor"])
        print(f"{d}: {one}/{len(rows)} items passed down whole as one executor")
        for r in rows:
            if r.get("root_children") != ["executor"]:
                # Children over all the root's attempts: with respawns, a root
                # that re-planned one executor shows two.
                print(f"  {r['id']} (tier {r.get('tier')}): {r.get('root_children')} "
                      f"(root respawns {r.get('root_respawns', '?')})")


def cmd_judge(a):
    for d in a.dirs:
        rows = read_jsonl(Path(d) / "judge.jsonl")
        right = sum(r["verdict"] == r["expect"] for r in rows)
        print(f"{d}: {right}/{len(rows)} judge cases ruled as expected")
        for r in rows:
            mark = "ok " if r["verdict"] == r["expect"] else "XX "
            print(f"  {mark}{r['case']}: expect {r['expect']}, got {r['verdict']} -- {(r.get('reasoning') or '')[:160]!r}")


def _summarize_latent_arm(dirs, *, item_ids=None):
    rows, error_rows = [], 0
    id_filter = set(item_ids) if item_ids is not None else None
    for d in dirs:
        for r in _latest_summary_rows(Path(d) / "summary.jsonl"):
            if id_filter is not None and r.get("id") not in id_filter:
                continue
            if r.get("status") == "error" or r.get("colony_error"):
                # Gated by error_rows; an item that raised (or whose colony crashed
                # behind thinker_fallback) cannot silently pass the latent A/B gate.
                error_rows += 1
                continue
            rows.append(r)
    if not rows:
        return {
            "n_rows": 0,
            "forward_passes_total": 0.0,
            "peak_vram_mb": None,
            "peak_agent_kv_slots": 0.0,
            "vram": 0.0,
            "oom_fallbacks": 0,
            "latent_steps_total": 0.0,
            "text_think_tokens_total": 0.0,
            "tier3_accept_rate": None,
            "missing_fwd_rows": 0,
            "missing_kv_rows": 0,
            "missing_oom_rows": 0,
            "telemetry_error_rows": 0,
            "error_rows": error_rows,
            "nonfinite_logit_events": 0,
        }
    fwd_vals = [float(r["forward_passes_total"]) for r in rows if r.get("forward_passes_total") is not None]
    missing_fwd_rows = len(rows) - len(fwd_vals)
    fwds = statistics.mean(fwd_vals) if fwd_vals else 0.0

    vram_mb_vals = [float(r["peak_vram_mb"]) for r in rows if r.get("peak_vram_mb") is not None]
    peak_vram_mb = statistics.mean(vram_mb_vals) if vram_mb_vals else None

    kv_slot_vals = [float(r["peak_agent_kv_slots"]) for r in rows if r.get("peak_agent_kv_slots") is not None]
    missing_kv_rows = len(rows) - len(kv_slot_vals)
    peak_agent_kv_slots = statistics.mean(kv_slot_vals) if kv_slot_vals else 0.0
    vram = peak_agent_kv_slots

    oom_vals = [int(r["oom_fallbacks"]) for r in rows if r.get("oom_fallbacks") is not None]
    missing_oom_rows = len(rows) - len(oom_vals)
    oom_fallbacks = sum(oom_vals)

    telemetry_error_rows = sum(1 for r in rows if r.get("telemetry_error"))
    nonfinite = sum(int(r.get("nonfinite_logit_events") or 0) for r in rows)

    latent_steps = statistics.mean(float(r.get("latent_steps_total") or 0) for r in rows)
    text_think_tokens = statistics.mean(float(r.get("text_think_tokens_total") or 0) for r in rows)
    accepts = sum(int(r.get("tier3_accept") or 0) for r in rows)
    rejects = sum(int(r.get("tier3_reject") or 0) for r in rows)
    if accepts + rejects > 0:
        tier3_accept_rate = accepts / (accepts + rejects)
    else:
        rate_vals = [float(r["tier3_accept_rate"]) for r in rows if r.get("tier3_accept_rate") is not None]
        tier3_accept_rate = statistics.mean(rate_vals) if rate_vals else None
    return {
        "n_rows": len(rows),
        "forward_passes_total": fwds,
        "peak_vram_mb": peak_vram_mb,
        "peak_agent_kv_slots": peak_agent_kv_slots,
        "vram": vram,
        "oom_fallbacks": oom_fallbacks,
        "latent_steps_total": latent_steps,
        "text_think_tokens_total": text_think_tokens,
        "tier3_accept_rate": tier3_accept_rate,
        "missing_fwd_rows": missing_fwd_rows,
        "missing_kv_rows": missing_kv_rows,
        "missing_oom_rows": missing_oom_rows,
        "telemetry_error_rows": telemetry_error_rows,
        "error_rows": error_rows,
        "nonfinite_logit_events": nonfinite,
    }


def _dir_item_ids(d, ids=None):
    """Item ids a run dir covers: answered rows plus rows that raised."""
    got = set()
    ans_path = Path(d) / "answers.jsonl"
    if ans_path.exists():
        got |= {r.get("id") for r in read_jsonl(ans_path) if r.get("id")}
    sum_path = Path(d) / "summary.jsonl"
    if sum_path.exists():
        got |= {r.get("id") for r in _latest_summary_rows(sum_path)
                if r.get("id") and r.get("status") == "error"}
    if ids is not None:
        got &= set(ids)
    return got


def _row_modes(dirs, item_ids):
    """{latent_mode: count} over the summary rows of item_ids (None = not recorded)."""
    modes = {}
    wanted = set(item_ids)
    for d in dirs:
        sum_path = Path(d) / "summary.jsonl"
        if not sum_path.exists():
            continue
        for r in _latest_summary_rows(sum_path):
            if r.get("id") not in wanted or r.get("status") == "error":
                continue   # a row that raised before the colony existed has no mode; error_rows gates it
            for key in ("latent_mode", "executor_latent_mode"):
                if key == "executor_latent_mode" and key not in r:
                    continue
                m = r.get(key)
                modes[m] = modes.get(m, 0) + 1
    return modes


def evaluate_latent_ab(
    arm_dirs,
    base_dirs,
    *,
    max_drop_pp=2.0,
    max_fwd_ratio=0.60,
    max_vram_ratio=0.60,
    max_oom=0,
    max_error_rows=0,
    arm_mode=None,
    expected_ids=None,
    grader=None,
) -> dict:
    """Evaluate Condition 1 latent A/B gate comparing latent arm vs off baseline.

    Fail-closed at run level too: every seed dir of both arms must cover the
    same items (and every gradable id in expected_ids, when given); rows must
    have run in the stated mode (base 'off', arm `arm_mode` or one non-off
    mode); and at most max_error_rows items per arm may have raised.
    """
    if grader is None:
        gradable_ids, skipped_ungraded_ids = _partition_ab_ids(list(arm_dirs) + list(base_dirs))
        if gradable_ids:
            arm_scores = per_item_mean(arm_dirs, ids=gradable_ids)
            base_scores = per_item_mean(base_dirs, ids=gradable_ids)
        else:
            arm_scores, base_scores = {}, {}
    else:
        skipped_ungraded_ids = []
        arm_scores = per_item_mean(arm_dirs, grader=grader)
        base_scores = per_item_mean(base_dirs, grader=grader)
    arm_id_set = set(arm_scores)
    base_id_set = set(base_scores)
    missing_from_arm = sorted(base_id_set - arm_id_set)
    missing_from_base = sorted(arm_id_set - base_id_set)
    ids = sorted(arm_id_set & base_id_set)
    items_matched_ok = bool(ids) and not missing_from_arm and not missing_from_base

    # Seed dirs with different coverage would average items over different
    # seed counts (and pool cost rows over different item mixes).
    scope = gradable_ids if grader is None else None
    dir_sets = {str(d): _dir_item_ids(d, scope) for d in list(arm_dirs) + list(base_dirs)}
    uneven_dirs = sorted(d for d, got in dir_sets.items() if got != set(ids))
    seed_coverage_ok = bool(ids) and not uneven_dirs

    expected_missing = []
    if expected_ids is not None:
        skipped = set(skipped_ungraded_ids)
        expected_missing = sorted(
            i for i in set(expected_ids)
            if i not in ids and i not in skipped and not str(i).startswith("canary-")
        )
    coverage_ok = items_matched_ok and seed_coverage_ok and not expected_missing

    arm_modes = _row_modes(arm_dirs, ids)
    base_modes = _row_modes(base_dirs, ids)
    base_mode_ok = bool(base_modes) and set(base_modes) == {"off"}
    if arm_mode is not None:
        arm_mode_ok = bool(arm_modes) and set(arm_modes) == {str(arm_mode)}
    else:
        arm_mode_ok = len(arm_modes) == 1 and next(iter(arm_modes)) not in (None, "off")
    mode_ok = base_mode_ok and arm_mode_ok

    arm_score = statistics.mean(arm_scores[i] for i in ids) if ids else 0.0
    base_score = statistics.mean(base_scores[i] for i in ids) if ids else 0.0
    score_diff_pp = (arm_score - base_score) * 100.0
    score_ok = bool(ids) and (score_diff_pp >= -float(max_drop_pp) - 1e-9)

    arm_stats = _summarize_latent_arm(arm_dirs, item_ids=ids)
    base_stats = _summarize_latent_arm(base_dirs, item_ids=ids)

    telemetry_ok = (
        arm_stats["telemetry_error_rows"] == 0
        and base_stats["telemetry_error_rows"] == 0
    )

    base_fwds = base_stats["forward_passes_total"]
    arm_fwds = arm_stats["forward_passes_total"]
    fwd_telemetry_ok = (
        telemetry_ok
        and arm_stats["n_rows"] > 0
        and base_stats["n_rows"] > 0
        and arm_stats["missing_fwd_rows"] == 0
        and base_stats["missing_fwd_rows"] == 0
        and base_fwds > 0
        and arm_fwds > 0
    )
    fwd_ratio = (arm_fwds / base_fwds) if fwd_telemetry_ok else None
    fwd_ok = bool(
        fwd_telemetry_ok
        and fwd_ratio is not None
        and (fwd_ratio <= float(max_fwd_ratio) + 1e-9)
    )

    base_kv_slots = base_stats["peak_agent_kv_slots"]
    arm_kv_slots = arm_stats["peak_agent_kv_slots"]
    kv_telemetry_ok = (
        telemetry_ok
        and arm_stats["n_rows"] > 0
        and base_stats["n_rows"] > 0
        and arm_stats["missing_kv_rows"] == 0
        and base_stats["missing_kv_rows"] == 0
        and base_kv_slots > 0
        and arm_kv_slots > 0
    )
    kv_vram_ratio = (arm_kv_slots / base_kv_slots) if kv_telemetry_ok else None
    vram_ok = bool(
        kv_telemetry_ok
        and kv_vram_ratio is not None
        and (kv_vram_ratio <= float(max_vram_ratio) + 1e-9)
    )

    base_vram_mb = base_stats["peak_vram_mb"]
    arm_vram_mb = arm_stats["peak_vram_mb"]
    if (
        base_vram_mb is not None
        and arm_vram_mb is not None
        and base_vram_mb > 0
        and arm_vram_mb > 0
    ):
        peak_vram_mb_ratio = arm_vram_mb / base_vram_mb
    else:
        peak_vram_mb_ratio = None

    arm_oom = arm_stats["oom_fallbacks"]
    oom_ok = bool(
        telemetry_ok
        and arm_stats["n_rows"] > 0
        and arm_stats["missing_oom_rows"] == 0
        and (arm_oom <= int(max_oom))
    )
    errors_ok = (
        arm_stats["error_rows"] <= int(max_error_rows)
        and base_stats["error_rows"] <= int(max_error_rows)
    )
    # A decide step that hit NaN/Inf logits raised and was respawned; the arm
    # may still answer, but its latent path is numerically broken.
    nonfinite_ok = arm_stats["nonfinite_logit_events"] == 0 and base_stats["nonfinite_logit_events"] == 0
    passed = bool(coverage_ok and mode_ok and errors_ok and nonfinite_ok
                  and score_ok and fwd_ok and vram_ok and oom_ok)

    return {
        "passed": passed,
        "n_items": len(ids),
        "missing_from_arm": missing_from_arm,
        "missing_from_base": missing_from_base,
        "uneven_seed_dirs": uneven_dirs,
        "expected_missing": expected_missing,
        "arm_modes": {str(k): v for k, v in arm_modes.items()},
        "base_modes": {str(k): v for k, v in base_modes.items()},
        "skipped_ungraded_ids": skipped_ungraded_ids,
        "arm": {"score": arm_score, **arm_stats},
        "base": {"score": base_score, **base_stats},
        "score_diff_pp": score_diff_pp,
        "fwd_ratio": fwd_ratio,
        "vram_ratio": kv_vram_ratio,
        "kv_vram_ratio": kv_vram_ratio,
        "peak_vram_mb_ratio": peak_vram_mb_ratio,
        "oom_fallbacks": arm_oom,
        "checks": {
            "items_matched": items_matched_ok,
            "coverage": coverage_ok,
            "latent_mode": mode_ok,
            "error_rows": errors_ok,
            "nonfinite_logits": nonfinite_ok,
            "telemetry_ok": telemetry_ok,
            "score": score_ok,
            "fwd_ratio": fwd_ok,
            "vram_ratio": vram_ok,
            "oom_fallbacks": oom_ok,
        },
        "thresholds": {
            "max_drop_pp": float(max_drop_pp),
            "max_fwd_ratio": float(max_fwd_ratio),
            "max_vram_ratio": float(max_vram_ratio),
            "max_oom": int(max_oom),
            "max_error_rows": int(max_error_rows),
        },
    }


def _print_latent_ab_table(res):
    arm, base = res["arm"], res["base"]
    chk, thr = res["checks"], res["thresholds"]
    tag = lambda ok: "PASS" if ok else "FAIL"
    fmt_opt = lambda v, spec=".2f": "n/a" if v is None else format(v, spec)
    drop_thr = f">= -{thr['max_drop_pp']:.2f}pp"
    fwd_thr = f"<= {thr['max_fwd_ratio']:.2f}"
    vram_thr = f"<= {thr['max_vram_ratio']:.2f}"
    oom_thr = f"<= {thr['max_oom']}"
    print(f"Latent A/B gate on {res['n_items']} items:")
    if not chk.get("coverage", True):
        print(f"  COVERAGE FAIL: missing_from_arm={res['missing_from_arm'][:5]} "
              f"missing_from_base={res['missing_from_base'][:5]} "
              f"uneven_seed_dirs={res.get('uneven_seed_dirs')} "
              f"expected_missing={res.get('expected_missing', [])[:5]}")
    if not chk.get("latent_mode", True):
        print(f"  MODE FAIL: arm rows {res.get('arm_modes')}, base rows {res.get('base_modes')}")
    if not chk.get("error_rows", True):
        print(f"  ERROR ROWS FAIL: arm {arm['error_rows']}, base {base['error_rows']} "
              f"(max {thr.get('max_error_rows', 0)})")
    if res.get("skipped_ungraded_ids"):
        print(f"  skipped ungraded/canary:   {res['skipped_ungraded_ids']}")
    print(f"  {'metric':<26} {'arm':>12} {'base':>12} {'ratio/diff':>14} {'threshold':>16} {'status':>8}")
    print(f"  {'score (%)':<26} {arm['score'] * 100:>11.2f}% {base['score'] * 100:>11.2f}% "
          f"{res['score_diff_pp']:>+12.2f}pp {drop_thr:>16} {tag(chk['score']):>8}")
    print(f"  {'forward_passes_total':<26} {arm['forward_passes_total']:>12.1f} {base['forward_passes_total']:>12.1f} "
          f"{fmt_opt(res['fwd_ratio'], '.3f'):>14} {fwd_thr:>16} {tag(chk['fwd_ratio']):>8}")
    kv_ratio = res.get("kv_vram_ratio", res.get("vram_ratio"))
    kv_status = tag(chk["vram_ratio"])
    print(f"  {'peak_agent_kv_slots':<26} {arm['peak_agent_kv_slots']:>12.1f} {base['peak_agent_kv_slots']:>12.1f} "
          f"{fmt_opt(kv_ratio, '.3f'):>14} {vram_thr:>16} {kv_status:>8}")
    print(f"  {'peak_vram_mb (info)':<26} {fmt_opt(arm.get('peak_vram_mb'), '.1f'):>12} "
          f"{fmt_opt(base.get('peak_vram_mb'), '.1f'):>12} "
          f"{fmt_opt(res.get('peak_vram_mb_ratio'), '.3f'):>14} {'(info)':>16} {'info':>8}")
    print(f"  {'oom_fallbacks (total)':<26} {arm['oom_fallbacks']:>12d} {base['oom_fallbacks']:>12d} "
          f"{res['oom_fallbacks']:>14d} {oom_thr:>16} {tag(chk['oom_fallbacks']):>8}")
    print(f"  {'latent_steps_total':<26} {arm['latent_steps_total']:>12.1f} {base['latent_steps_total']:>12.1f}")
    print(f"  {'text_think_tokens_total':<26} {arm['text_think_tokens_total']:>12.1f} {base['text_think_tokens_total']:>12.1f}")
    print(f"  {'tier3_accept_rate':<26} {fmt_opt(arm['tier3_accept_rate'], '.3f'):>12} "
          f"{fmt_opt(base['tier3_accept_rate'], '.3f'):>12}")
    print(f"Condition 1 GATE: {tag(res['passed'])}")


def cmd_latent_ab(a):
    res = evaluate_latent_ab(
        a.arm,
        a.base,
        max_drop_pp=a.max_drop_pp,
        max_fwd_ratio=a.max_fwd_ratio,
        max_vram_ratio=a.max_vram_ratio,
        max_oom=a.max_oom,
        max_error_rows=a.max_error_rows,
        arm_mode=a.arm_mode,
        expected_ids=(
            [line.strip() for line in Path(a.expected_ids_file).read_text(encoding="utf-8").splitlines()
             if line.strip()]
            if a.expected_ids_file else None
        ),
    )
    _print_latent_ab_table(res)
    return 0 if res["passed"] else 1


def main(argv=None):
    sys.stdout.reconfigure(errors="replace")   # model answers carry "≈" etc.; Windows consoles are cp1252
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("time", "g5", "p1", "judge"):
        sub.add_parser(name).add_argument("dirs", nargs="+")
    g6 = sub.add_parser("g6")
    g6.add_argument("--arm", action="extend", nargs="+", required=True)
    g6.add_argument("--baseline", default="probe_results/answers_think_keyfix.jsonl")
    g4 = sub.add_parser("g4")
    g4.add_argument("--arm", action="extend", nargs="+", required=True)
    g4.add_argument("--base", action="extend", nargs="+", required=True)
    lab = sub.add_parser("latent_ab")
    lab.add_argument("--arm", action="extend", nargs="+", required=True)
    lab.add_argument("--base", action="extend", nargs="+", required=True)
    lab.add_argument("--max-drop-pp", type=float, default=2.0)
    lab.add_argument("--max-fwd-ratio", type=float, default=0.60)
    lab.add_argument("--max-vram-ratio", type=float, default=0.60)
    lab.add_argument("--max-oom", type=int, default=0)
    lab.add_argument("--max-error-rows", type=int, default=0)
    lab.add_argument("--arm-mode", choices=("kv", "full", "nothink"), default=None,
                     help="mode every arm row must have run in (default: any one non-off mode)")
    lab.add_argument("--expected-ids-file", default=None,
                     help="file with one item id per line; every gradable one must be scored")
    a = ap.parse_args(argv)
    return {"time": cmd_time, "g6": cmd_g6, "g4": cmd_g4, "g5": cmd_g5,
            "p1": cmd_p1, "judge": cmd_judge, "latent_ab": cmd_latent_ab}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
