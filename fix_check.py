"""
fix_check.py -- did the H-1 to H-13 fixes land in a real run?

fix_check_kaggle.ipynb gives one prompt to three colonies:
    normal     the prompt as it is
    repeat     the same prompt and seed: must be the same run (H-3)
    refuse     every report of one subtask is refused on purpose, because a
               healthy run never reaches the retry and give-up code
and prints one line per fix (PARTS: every part of the request is handed out, in
full; RESULTS: what a planner combines is not cut; REPEATS: finished work is not redone; GAPS:
the final writer is not asked for unfinished parts): PASS (it came up and held), FAIL, or NOT SEEN
(it never came up; only the CPU tests cover it). It only watches: the one thing
it changes is the judge's verdict on that one subtask.
"""
import json
import re
from contextlib import contextmanager
from pathlib import Path

import bench_runner
import judge_desk
from text_utils import ask_coverage, asked_text, content_stems, figure_values, redo_key, request_ask_groups, request_asks, same_question

RUNS = ("normal", "repeat", "refuse")
ITEM_ID = "prompt"            # one id, so every run gets the same seed (bench_runner.item_seed)
REFUSAL = "This answer was checked against the request and it is wrong. Work it out again."


class _Kept:
    """The judge's call fn, with every prompt it is given kept."""

    def __init__(self, fn, prompts):
        self._fn, self._prompts = fn, prompts

    def __call__(self, prompt):
        self._prompts.append(str(prompt))
        return self._fn(prompt)

    def __getattr__(self, name):      # .last, .go_on, .greedy
        return getattr(self._fn, name)


class Watch:
    """What one run did, collected while it runs."""

    def __init__(self):
        self.orch, self.prompts, self.texts = None, [], {}
        self.left_running, self.stopped_with_open_work = [], 0
        self.wrong_labels, self.number_labels = [], 0
        self.refused_task, self.refusals = None, 0
        self.links, self.lost_in_link = 0, []
        self.final_prompts = []
        self.rulings, self.judge_prompts = [], []

    def attach(self, orch, refuse=False):
        self.orch = orch
        abandon, resolve = orch._abandon_task, orch._resolve_batch_dependencies
        duplicate = orch._find_duplicate_task

        def watched_duplicate(description, *a, **k):
            found = duplicate(description, *a, **k)
            if found is not None:
                self.links += 1
                done = orch.task_graph.tasks[found[0]].description
                if set(figure_values(description)) - set(figure_values(done)):
                    self.lost_in_link.append(description)
            return found

        def watched_abandon(task_id, *a, **k):
            had_open = self._open_below(task_id)
            out = abandon(task_id, *a, **k)
            self.stopped_with_open_work += bool(had_open)
            self.left_running += [(task_id, t) for t in self._open_below(task_id)]
            return out

        def watched_resolve(prepared, label_to_id, *a, **k):
            labels = [str(sub.get("label") or "").strip() for sub, _, _ in prepared]
            for label, (_, _, task_id) in zip(labels, prepared):
                if label and labels.count(label) == 1:
                    self.number_labels += label.isdigit()
                    if label_to_id.get(label) != task_id:
                        self.wrong_labels.append(label)
            return resolve(prepared, label_to_id, *a, **k)
        orch._abandon_task, orch._resolve_batch_dependencies = watched_abandon, watched_resolve
        orch._find_duplicate_task = watched_duplicate
        synth = getattr(orch, "synthesizer", None)
        if getattr(synth, "llm_call_fn", None) is not None:
            write = synth.llm_call_fn

            def watched_write(prompt, *a, **k):
                self.final_prompts.append(str(prompt))
                return write(prompt, *a, **k)
            synth.llm_call_fn = watched_write
        judge = orch.judge
        if getattr(judge, "llm_call_fn", None) is not None:
            judge.llm_call_fn = _Kept(judge.llm_call_fn, self.judge_prompts)
            rule = judge.decide

            def kept_decide(*a, **k):
                at = len(self.judge_prompts)
                verdict = rule(*a, **k)
                self.rulings.append({"critiques": verdict.get("critiques") or [], "prompts": self.judge_prompts[at:],
                                     "recheck_note": (verdict.get("arith_recheck") or {}).get("note")})
                return verdict
            judge.decide = kept_decide
        if refuse:
            decide = orch.judge.decide

            def watched_decide(*a, **k):
                agent = k["agent"] if "agent" in k else a[0]
                task_id = getattr(agent, "task_id", None)
                if (self.refused_task is None and task_id not in (None, orch.root_task_id)
                        and agent.role != "decomposer"):
                    self.refused_task = task_id
                    print(f"  [fix-check] every report of {task_id} is refused on purpose from here on.")
                if task_id is not None and task_id == self.refused_task:
                    self.refusals += 1
                    return {"verdict": "execute", "reason": REFUSAL, "tier": 3}
                return decide(*a, **k)
            orch.judge.decide = watched_decide
        return orch

    def _open_below(self, task_id):
        tasks, inside, found = self.orch.task_graph.tasks, {task_id}, []
        for node in tasks.values():          # parents are added before children
            if node.parent_task_id in inside and node.task_id != task_id:
                inside.add(node.task_id)
                if node.status in (0, 1):
                    found.append(node.task_id)
        return found

    @contextmanager
    def record_prompts(self):
        """Keep every prompt the agents are given, in order."""
        from agent_node import Agent
        saved = {name: getattr(Agent, name) for name in ("_build_prompt", "_build_thinking_seed")}

        def recorder(build):
            def recorded(agent, *a, **k):
                text = build(agent, *a, **k)
                self.prompts.append(str(text))
                self.texts.setdefault(agent.task_id, set()).add(agent.task)
                return text
            return recorded
        for name, build in saved.items():
            setattr(Agent, name, recorder(build))
        try:
            yield
        finally:
            for name, build in saved.items():
                setattr(Agent, name, build)


def run_one(name, prompt, make_colony, out, seed=24):
    """Run `prompt` once. Returns {name, row, answer, watch}."""
    folder = Path(out) / name
    if (folder / "answers.jsonl").exists():
        raise RuntimeError(f"{folder} already has an answer: use a new folder")
    watch = Watch()
    with watch.record_prompts():
        row = bench_runner.run_bench(lambda: watch.attach(make_colony(), refuse=name == "refuse"),
                                     [{"id": ITEM_ID, "text": prompt}], folder, seed=seed)[0]
    answers = folder / "answers.jsonl"
    answer = json.loads(answers.read_text(encoding="utf-8").splitlines()[0])["answer"] if answers.exists() else None
    (folder / "prompts.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in watch.prompts), encoding="utf-8")
    return {"name": name, "row": row, "answer": answer, "watch": watch}


def _reasked(orch):
    """Questions started again after they were tried and given up on."""
    tasks, plan, found = orch.task_graph.tasks, getattr(orch, "spawn_plan_of", {}), []
    order = {tid: i for i, tid in enumerate(tasks)}
    skip = getattr(orch, "_NOT_TRIED_REASONS", ())
    for old in orch.abandoned_tasks:
        if old not in tasks or orch.abandon_reasons.get(old) in skip:
            continue
        for new in tasks.values():
            if (new.parent_task_id == tasks[old].parent_task_id and order[new.task_id] > order[old]
                    and plan.get(new.task_id, order[new.task_id]) != plan.get(old, order[old])
                    and redo_key(new.description) == redo_key(tasks[old].description)):
                found.append(new.description[:60])
    return found


def _judge_one(run):
    """{fix: (status, what was seen)} for one run."""
    orch, watch, row = run["watch"].orch, run["watch"], run["row"]
    tasks, counts = orch.task_graph.tasks, orch.colony.verdict_counts
    given_up = {tasks[t].description for t in orch.abandoned_tasks if t in tasks}
    finished = {t.description for t in tasks.values() if t.status == 2}
    respawns = {t: n for t, n in orch.respawn_counts.items() if n}
    out = {}

    def put(fix, bad, seen, text):
        out[fix] = ("FAIL" if bad else "PASS" if seen else "NOT SEEN", text)

    crossed = counts.get("cache_hit_served_cross_task", 0)
    put("H-1", crossed, respawns, f"{crossed} answers taken from another task")
    shown = [d for d in given_up - finished for p in watch.prompts if f'- From completed step "{d}"' in p]
    withheld = counts.get("dependency_failed_withheld", 0)
    put("H-2", shown, withheld, f"{len(shown)} given-up results shown as fact, {withheld} withheld")
    most = max(respawns.values(), default=0) + 1
    put("H-5", most > 2, respawns, f"at most {most} agents on one task")
    reworded = [t for t, texts in watch.texts.items() if len(texts) > 1]
    put("H-6", reworded, respawns, f"{len(reworded)} tasks reworded on retry")
    again, refused = _reasked(orch), counts.get("spawn_refused_given_up", 0)
    put("H-7", again, refused, f"{len(again)} given-up questions started again, {refused} refused")
    put("H-8", watch.left_running, watch.stopped_with_open_work,
        f"{len(watch.left_running)} subtasks left running under a stopped task")
    put("H-9", watch.wrong_labels, watch.number_labels,
        f"{len(watch.wrong_labels)} wrong labels, {watch.number_labels} numeric labels")
    n = counts.get("spawn_dedup_different_question", 0)
    lost = watch.lost_in_link
    put("H-10", lost, n or watch.links, f"{watch.links} repeats linked, {len(lost)} of them asked for more "
                                        f"than the finished one; {n} close pairs kept apart")
    batches = {}
    for t in tasks.values():
        batches.setdefault((t.parent_task_id, getattr(orch, "spawn_plan_of", {}).get(t.task_id)), []).append(
            redo_key(t.description))
    twice = sum(len(b) - len(set(b)) for (_, plan), b in batches.items() if plan is not None)
    n = counts.get("spawn_dedup_same_batch", 0)
    put("H-11", twice, n, f"{twice} subtasks run twice in a batch, {n} repeats dropped")
    circular = 0
    for t in tasks.values():
        above, seen = t.parent_task_id, set()
        while above in tasks and above not in seen:
            circular += above in t.dependencies
            seen.add(above)
            above = tasks[above].parent_task_id
    n = counts.get("dependency_on_waiting_task_dropped", 0)
    put("H-12", circular, n, f"{circular} subtasks waiting for their own parent, {n} dropped")
    request = (orch.spec or {}).get("raw_text") or ""
    given = [t.description for t in tasks.values() if t.task_id != orch.root_task_id]
    def plain(text):
        return " ".join(text.lower().split()).rstrip(" .?!")

    def lost(rest):
        """Whether what follows the comma was handed to nobody at all."""
        words = " ".join(given)
        stems = content_stems(rest)
        return bool(set(figure_values(rest)) - set(figure_values(words))
                    or (stems and len(stems & content_stems(words)) * 2 < len(stems)))

    # Cut short = a part of the request that stops where the user wrote a comma.
    wholes = [plain(full) for g in request_ask_groups(request) for _, full in g]
    cut = [d for d in given
           if any(plain(d) + "," in w and lost(w.split(plain(d) + ",", 1)[1]) for w in wholes)]
    asks = request_asks(request)
    everything = " ".join(asked_text(d) for d in given)
    skipped = [a for a, _, ok in ask_coverage(asks, everything, distinctive=True) if not ok]
    put("PARTS", cut or skipped, len(asks) > 1,
        f"{len(asks)} parts, {len(skipped)} given to nobody, {len(cut)} handed out cut short")
    shown = [m for p in watch.prompts for m in re.findall(r'": completed -- (.*)', p)]
    clipped = [m for m in shown if m.endswith("...")]
    stumps = counts.get("report_cut_mid_sentence", 0)
    put("RESULTS", clipped or stumps, shown,
        f"{len(shown)} results shown to a planner, {len(clipped)} cut short; {stumps} reports cut off mid-sentence")
    children = [t for t in tasks.values() if t.task_id != orch.root_task_id]
    redone = [b for i, b in enumerate(children) for a in children[:i]
              if a.status == 2 and a.parent_task_id == b.parent_task_id
              and same_question(b.description, a.description)]
    put("REPEATS", redone, watch.links, f"{len(redone)} finished questions worked on again, {watch.links} repeats linked")
    unanswered = given_up - finished - {orch.task_graph.tasks[orch.root_task_id].description
                                        if orch.root_task_id in tasks else ""}
    told = [d for d in unanswered for p in watch.final_prompts if redo_key(asked_text(d)) in redo_key(p)]
    put("GAPS", told, unanswered and watch.final_prompts,
        f"{len(unanswered)} unfinished parts, {len(told)} still put to the final writer")
    j = judge_desk.check(watch.rulings)
    unruled = counts.get("tier3_no_verdict", 0)
    asked_critiques = sum(bool(c.get("asked_again")) for r in watch.rulings for c in r["critiques"])
    put("J-6", j["slipped"] or asked_critiques != counts.get("tier3_asked_again", 0), asked_critiques,
        f"{asked_critiques} critiques ended without a verdict and were asked again, {unruled} stayed unknown, "
        f"{len(j['slipped'])} slipped through")
    put("J-8", j["misread"], j["hard"], f"{j['hard']} texts with ln, roots, powers or fractions, "
                                        f"{len(j['misread'])} misread as false")
    put("J-9", j["vouched"], j["told"] or any("These steps are right" in p for p in watch.judge_prompts),
        f"{len(j['vouched'])} wrong sums vouched for, {len(j['told'])} false sums reported to the judge"
        + (f": {j['vouched'][:3]}" if j["vouched"] else ""))
    cost = row.get("usage") or {}
    silent = [k for k, v in cost.items() if k != "tool" and v["calls"] and not v["tokens_out"]]
    share = 100 * sum(v["seconds"] for v in cost.values()) / max(row["seconds"], 0.1)
    put("H-13", not cost or silent, cost,
        f"{share:.0f}% of the run's time accounted for" + (f"; no tokens for {', '.join(silent)}" if silent else ""))
    return out


def leftovers(before=()):
    """What is still running or still on the GPUs: (lines, process ids).
    `before`: the process ids seen when the model had just loaded."""
    import gc
    gc.collect()
    now, lines = {}, []
    try:
        import psutil
        now = {p.pid: p for p in psutil.Process().children(recursive=True)}
        for pid, p in now.items():
            if pid in before:
                continue
            try:
                cmd = " ".join(p.cmdline())
                if "multiprocessing.resource_tracker" in cmd:
                    continue
                lines.append(f"LEFT RUNNING: {pid} {cmd[:120]}")
            except psutil.Error:      # ended while we looked
                pass
    except ImportError:
        pass
    try:
        import torch
        for gpu in range(torch.cuda.device_count()):
            with torch.cuda.device(gpu):
                torch.cuda.empty_cache()
            total = torch.cuda.get_device_properties(gpu).total_memory / 2 ** 20
            lines.append(f"GPU {gpu}: {torch.cuda.memory_allocated(gpu) / 2 ** 20:.0f} MB in use, "
                         f"peak {torch.cuda.max_memory_reserved(gpu) / 2 ** 20:.0f} of {total:.0f} MB")
    except ImportError:
        pass
    return lines, set(now)


def compare(first, second):
    """H-3: the two runs were given the same prompts and gave the same answer."""
    a, b = first["watch"].prompts, second["watch"].prompts
    if a == b and first["answer"] == second["answer"]:
        return "PASS", f"same answer and the same {len(a)} prompts"
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    late = sum(r["row"].get("tool_timeouts") or 0 for r in (first, second))
    return "FAIL", (f"runs part at prompt {at + 1} of {len(a)}/{len(b)}"
                    + (f"; {late} tool timeouts, which a seed does not fix" if late else ""))


def report(runs, expected=()):
    """The table, as text. `expected`: figures a right answer contains."""
    runs = {r["name"]: r for r in runs}
    lines, table = [], {}
    for name, run in runs.items():
        row, text = run["row"], str(run["answer"]).replace(",", "")
        got = [e for e in expected if str(e).replace(",", "") in text]
        lines.append(f"{name:<8} {row['status']:<6} {row['seconds'] / 60:5.1f} min | given up {row['abandoned']} | "
                     f"respawns {row['respawns']} | judge yes/no {row['tier3_accept']}/{row['tier3_reject']} | "
                     f"agents left {row['live_agents_at_end']}"
                     + (f" | {len(got)}/{len(expected)} expected figures" if expected else "")
                     + (f" | {row['error']}" if row["error"] else ""))
        if run["watch"].orch is None or run["watch"].orch.root_task_id is None:
            continue
        for fix, (status, seen) in _judge_one(run).items():
            table.setdefault(fix, []).append((status, name, seen))
    if "refuse" in runs and not runs["refuse"]["watch"].refusals:
        lines.append("refuse:  no subtask was ever judged, so nothing was refused: the retry fixes were not tested")
    if "normal" in runs and "repeat" in runs:
        status, seen = compare(runs["normal"], runs["repeat"])
        if "error" in (runs["normal"]["row"]["status"], runs["repeat"]["row"]["status"]):
            status, seen = "FAIL", "a run ended in an error"
        table["H-3"] = [(status, "repeat", seen)]
    table["H-4"] = [("NOT SEEN", "-", "the thinker is off here; CPU tests only")]
    lines.append("")
    rank = ("FAIL", "PASS", "NOT SEEN")
    def _fix_key(f):
        parts = f.split("-", 1)
        if len(parts) == 2 and parts[0] in ("H", "J") and parts[1].isdigit():
            return (0 if parts[0] == "H" else 1, int(parts[1]), f)
        return (9, 0, f)
    for fix in sorted(table, key=_fix_key):
        status, name, seen = min(table[fix], key=lambda r: rank.index(r[0]))
        lines.append(f"{fix:<8}{status:<9} {name:<7} {seen}")
    lines += ["", "PASS: came up and held. NOT SEEN: never came up in these runs (CPU tests cover it)."]
    return "\n".join(lines)
