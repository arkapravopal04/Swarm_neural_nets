"""
main.py — entry point for Project Hive, Phase 1.

Owns the one-time construction of every shared, expensive object (model,
tokeniser, embedder, LoRA adapter) and injects them into the rest of the
system so nobody downstream loads their own duplicate copy. Then takes one
user prompt and drives one colony run through Orchestrator.run().

FIX (this version): build_llm_call_fn's generate() call had no min_new_tokens
floor and no repetition_penalty. Confirmed via smoke test that pad_token_id
== eos_token_id with no floor lets greedy decoding emit EOS as the very
first token on some prompt shapes -- zero new tokens, empty string,
downstream REPORT-with-nothing. min_new_tokens=10 closes that. Separately,
once a degenerate/empty upstream result reaches the synthesizer, pure greedy
decoding (do_sample=False, no repetition_penalty) was observed looping the
same sentence ad nauseam ("The blade is then subjected to a high-temperature
wind tunnel test..." x14) instead of terminating cleanly -- repetition_penalty
=1.3 is cheap insurance against that even after the empty-generation root
cause is fixed elsewhere.

FIX (sampling pass): that greedy decoding is now sampled outright
(do_sample=True, temperature=0.7, top_p=0.9), matching agent_node's think()
and decide(). This closure is the shared path for BOTH Judge.deep_critique
and Synthesizer.format_output, so note that the judge's tier-3 verdict is no
longer deterministic for a given output -- the same REPORT can draw accept on
one run and reject on another. repetition_penalty stays at 1.15 for the
reason described above: deep_critique structurally needs to repeat the words
"accept"/"reject", and a stronger penalty fragments them past judge.py's
verdict regex.
"""
import gc
import os
import random

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from peft import PeftModel

import latent_bridge
import serving
import usage

from colony_state import ColonyState
from task_graph import TaskGraph
from event_queue import Messenger
from problem_phaser import Problem_Phaser
from judge import Judge
from memory_state import MemoryStore
from synthesizer import Synthesizer
from orchestrator import Orchestrator

MODEL_NAME = "Qwen/Qwen3-4B"


def _base_revision_from_env():
    raw = os.environ.get("HIVE_BASE_REVISION", "")
    cleaned = raw.strip()
    return cleaned or None


def _adapter_path_from_env():
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter")
    raw = os.environ.get("HIVE_ADAPTER_PATH")
    if raw is None:
        return default_path
    cleaned = raw.strip()
    return cleaned or default_path


BASE_REVISION = _base_revision_from_env()


def _load_serving_profile(adapter_path):
    path = os.path.join(adapter_path, "serving.json")
    if not os.path.exists(path):
        return None
    import json
    try:
        with open(path, encoding="utf-8") as f:
            prof = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[SERVING] WARNING: failed to read {path}: {exc}")
        return None
    if not isinstance(prof, dict):
        print(f"[SERVING] WARNING: ignoring non-object serving profile at {path}")
        return None
    return prof


def _check_serving_profile(adapter_path, tokeniser, base_revision=None, prof=None):
    """S7: an adapter trained for v2 ships serving.json. Say so plainly when
    this run serves it differently from how it was trained."""
    if prof is None:
        prof = _load_serving_profile(adapter_path)
    if not prof:
        return
    rev = _base_revision_from_env() if base_revision is None else base_revision
    if (prof.get("HIVE_SERVING") == "v2") != serving.is_v2():
        print(f"[SERVING] WARNING: adapter was trained for HIVE_SERVING={prof.get('HIVE_SERVING')}, "
              f"this run serves {'v2' if serving.is_v2() else 'legacy'}.")
    if prof.get("base_revision") != rev:
        print(f"[SERVING] WARNING: adapter base revision {prof.get('base_revision')} != {rev}.")
    if prof.get("chat_template_sha256") not in (None, serving.chat_template_sha256(tokeniser)):
        print("[SERVING] WARNING: chat template differs from the one the adapter was trained with.")
    here = serving.prompt_builder_hash()
    if prof.get("prompt_builder_hash") not in (None, here):
        # Coarse: a whole-file hash, so any edit to these files changes it,
        # not only an edit to a prompt string.
        print(f"[SERVING] NOTE: prompt-builder files hash {here}, the adapter's data was built at "
              f"{prof.get('prompt_builder_hash')}. If a prompt string changed since, re-render and retrain.")

# The LoRA adapter ships in the repo under adapter/. HIVE_ADAPTER_PATH
# overrides it, e.g. to point at a Kaggle dataset input instead.
ADAPTER_PATH = _adapter_path_from_env()

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GHOST_PERSIST_PATH = "./hive_memory/ghosts"

# Orchestrator has accepted a budget_override since it was written, but
# nothing ever passed one -- build_orchestrator() constructed the
# Orchestrator without the argument, so the override branch in
# initialize_colony() was unreachable and every run silently used the
# phaser's proposed budget. Wired to an env var so a run can be adjusted
# without editing source: HIVE_BUDGET_OVERRIDE=500 python main.py
BUDGET_OVERRIDE_ENV = "HIVE_BUDGET_OVERRIDE"

# Every generation path in the system samples now (agent_node.think/decide,
# the phaser's goal call, and the shared judge/synthesizer closure), so no
# two runs of the same prompt take the same trajectory any more. That is the
# point of the change, but it also means a run's inputs alone no longer
# reproduce it -- and an interesting failure is worth being able to replay.
# One seed is drawn per run and PRINTED; setting HIVE_SEED to a printed
# value replays that run's draws:
#     HIVE_SEED=123456 python main.py
#
# Caveat worth knowing before trusting a replay: this makes the SAMPLING
# deterministic, not the whole run. CUDA kernel nondeterminism and any
# ordering that depends on wall-clock timing are not covered, so a replay
# reproduces the same draws from the same state, not necessarily an
# identical transcript end to end.
SEED_ENV = "HIVE_SEED"

# Every real run appends its per-task energy records here (one JSON line per
# run); sims/reservation_formula/refit_from_runs.py re-fits the orchestrator's
# RESERVE_* figures from them. Set HIVE_ENERGY_TRACE= (empty) to turn it off.
ENERGY_TRACE_ENV = "HIVE_ENERGY_TRACE"
DEFAULT_ENERGY_TRACE = "hive_energy_trace.jsonl"


def _seed_everything():
    """Draws (or reads) this run's seed, seeds torch, and returns it for the
    header line. Python's own `random` is seeded too -- it is what picks the
    seed itself when none is supplied, and other modules may use it."""
    raw = os.environ.get(SEED_ENV)
    seed = None
    if raw is not None and raw.strip():
        try:
            seed = int(raw.strip())
        except ValueError:
            print(f"[seed] {SEED_ENV}={raw!r} is not an integer -- "
                  f"ignoring it and drawing a fresh seed.")
    if seed is None:
        seed = random.randrange(2 ** 31 - 1)
        source = "fresh"
    else:
        source = f"from {SEED_ENV}"

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed, source


def _budget_override_from_env():
    raw = os.environ.get(BUDGET_OVERRIDE_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        print(f"[budget] {BUDGET_OVERRIDE_ENV}={raw!r} is not an integer -- "
              f"ignoring it and using the phaser's proposed budget.")
        return None
    if value <= 0:
        print(f"[budget] {BUDGET_OVERRIDE_ENV}={value} is not positive -- "
              f"ignoring it (a 0-budget colony dies on tick 1).")
        return None
    return value


def _report_vram(label: str):
    """Cheap diagnostic so VRAM behavior is visible during a Kaggle run,
    instead of only being noticed via an OOM crash after the fact."""
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    print(f"[VRAM:{label}] allocated={allocated:.1f}MB reserved={reserved:.1f}MB")


def build_llm_call_fn(model, tokeniser, max_new_tokens: int = 300):
    def llm_call_fn(prompt: str) -> str:
        inputs = tokeniser(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=10,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                pad_token_id=tokeniser.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        usage.tokens(input_len, len(out[0]) - input_len)
        return tokeniser.decode(out[0][input_len:], skip_special_tokens=True).strip()
    return llm_call_fn


ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def _require_adapter_weights(adapter_path):
    """Fail before the slow base-model load when an adapter folder has no weights.
    adapter/ in git keeps only config + serving.json (the 132 MB weights exceed
    GitHub's file limit); the weights come from the Kaggle dataset `adapter-v2`
    or a local copy of v2.1-lora-full-lr0.0002-s0/best."""
    if adapter_path.lower() == "none":
        return
    if not any(os.path.isfile(os.path.join(adapter_path, f)) for f in ADAPTER_WEIGHT_FILES):
        raise FileNotFoundError(
            f"no adapter weights in {adapter_path} (expected one of {ADAPTER_WEIGHT_FILES}). "
            "Attach the adapter-v2 dataset and point at v2.1-lora-full-lr0.0002-s0/best, "
            "or pass 'none' for the base model.")


def _resolve_load_dtype(torch):
    """(torch dtype, normalised HIVE_DTYPE). Unset -> fp16, the dtype every
    baseline (adapter v2.1 G1-G3, Kaggle T4) was measured in; 'auto' picks
    bf16 only on a bf16-native GPU."""
    _dt = (os.environ.get("HIVE_DTYPE") or "").strip().lower()
    if _dt in ("", "fp16", "float16"):
        return torch.float16, _dt
    if _dt in ("bf16", "bfloat16"):
        return torch.bfloat16, _dt
    if _dt == "auto":
        if torch.cuda.is_available():
            try:
                bf16_native = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                bf16_native = torch.cuda.get_device_capability()[0] >= 8
            return (torch.bfloat16 if bf16_native else torch.float16), _dt
        return torch.float16, _dt
    raise ValueError(
        f"Invalid HIVE_DTYPE={_dt!r}; expected '', 'fp16', 'float16', 'bf16', 'bfloat16', or 'auto'"
    )


def load_model(adapter_path=None):
    """Base model + tokenizer (+ adapter), as this run serves them. Shared by
    build_orchestrator() and hive_kaggle.ipynb so both load the same way.
    An adapter_path of "none" loads no adapter (the base arm)."""
    adapter_path = (adapter_path.strip() if isinstance(adapter_path, str) else None) or _adapter_path_from_env()
    _require_adapter_weights(adapter_path)
    prof = _load_serving_profile(adapter_path) if adapter_path.lower() != "none" else None
    if not (os.environ.get("HIVE_SERVING") or "").strip() and prof and prof.get("HIVE_SERVING") == "v2":
        os.environ["HIVE_SERVING"] = "v2"
        print("[SERVING] HIVE_SERVING unset; adapter serving.json specifies 'v2' -> enabling HIVE_SERVING=v2.")
    base_rev = _base_revision_from_env()
    # S5: the base revision the adapter was trained on (HIVE_BASE_REVISION);
    # unset loads the hub's current one, as before.
    rev = {"revision": base_rev} if base_rev else {}
    print(f"Loading model: {MODEL_NAME} {base_rev or '(latest)'} | serving: "
          f"{'v2' if serving.is_v2() else 'legacy'} ...")
    tokeniser = AutoTokenizer.from_pretrained(MODEL_NAME, **rev)
    if tokeniser.pad_token_id is None:
        tokeniser.pad_token = tokeniser.eos_token

    load_dtype, _dt = _resolve_load_dtype(torch)
    print(f"[DTYPE] Loading base model in {load_dtype} (HIVE_DTYPE={_dt or 'default(fp16)'})")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=load_dtype,
        # HIVE_ONE_GPU=1 (gate_worker.py): the whole model on the one visible
        # card, or an out-of-memory error; "auto" would quietly put layers on the CPU.
        device_map={"": 0} if os.environ.get("HIVE_ONE_GPU", "").strip() == "1" else "auto",
        **rev
    )

    if adapter_path.lower() == "none":  # the base arm: no adapter at all
        print("No LoRA adapter (adapter path 'none').")
        model = base_model
        model.hive_no_adapter = True  # serving.adapter_off: nothing to disable, on purpose
    else:
        print(f"Loading LoRA adapter: {adapter_path} ...")
        try:
            import peft.tuners.lora.torchao as _pt
            _pt.is_torchao_available = lambda: False
            print("[peft] torchao LoRA dispatch disabled (fp16/bf16 base, no torchao weights).")
        except (ImportError, AttributeError) as e:
            print(f"[peft] torchao dispatch patch not applied ({type(e).__name__}); peft default used.")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        _check_serving_profile(adapter_path, tokeniser, base_revision=base_rev, prof=prof)
    model.eval()

    if hasattr(model, "hf_device_map"):
        devices_used = set(model.hf_device_map.values())
        print(f"[DEVICE MAP] layers spread across: {devices_used}")
        if any(str(d) == "cpu" for d in devices_used):
            print("[DEVICE MAP] WARNING: some layers offloaded to CPU -- "
                  "this will make per-token generation very slow.")
    _report_vram("after model + adapter load")
    return model, tokeniser


def build_call_fns(model, tokeniser):
    """(judge_fn, synth_fn). Legacy: shared prompt format, synth gets a higher token budget.
    v2: judge reasons first (REASONING: prefill, greedy, thinking off) OR with HIVE_JUDGE_THINK=1
    thinks first (<think>...</think>, sampled T=0.6, clean closure); synthesizer stays sampled;
    both adapter-off."""
    if serving.is_v2():
        if serving.judge_thinking():
            max_toks = serving.judge_think_max_tokens()
            fill_toks = serving.judge_think_fill_tokens()
            print(f"[judge] HIVE_JUDGE_THINK=1 (max_new_tokens={max_toks}, fill_tokens={fill_toks}, T=0.6, adapter_off)")
            judge_fn = serving.call_fn(
                model,
                tokeniser,
                greedy=False,
                prefill="",
                max_new_tokens=max_toks,
                thinking=True,
                fill_tokens=fill_toks,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
            )
        else:
            judge_fn = serving.call_fn(
                model, tokeniser, greedy=True, prefill=Judge.REASONING_PREFILL, max_new_tokens=450
            )
        # J-6: asked only when a critique ends without its verdict line.
        judge_fn.verdict_call = serving.call_fn(
            model, tokeniser, greedy=True, prefill=Judge.VERDICT_PREFILL, max_new_tokens=8)
        return (judge_fn, serving.call_fn(model, tokeniser, max_new_tokens=700))
    return (build_llm_call_fn(model, tokeniser, max_new_tokens=300),
            build_llm_call_fn(model, tokeniser, max_new_tokens=700))


def build_orchestrator() -> Orchestrator:
    latent_mode = latent_bridge.get_latent_mode()
    if latent_mode in ("off", "nothink"):
        print(f"[latent] HIVE_LATENT={latent_mode}")
    else:
        latent_steps = latent_bridge.get_latent_steps()
        dec_steps = latent_bridge.get_latent_steps_for_role("decomposer")
        exe_steps = latent_bridge.get_latent_steps_for_role("executor")
        ver_steps = latent_bridge.get_latent_steps_for_role("verifier")
        latent_think_mode = latent_bridge.get_latent_think_mode()
        latent_tau = latent_bridge.get_latent_tau()
        print(f"[latent] HIVE_LATENT={latent_mode} "
              f"(steps={latent_steps} [dec={dec_steps}/exe={exe_steps}/ver={ver_steps}], "
              f"mode={latent_think_mode}, tau={latent_tau})")

    model, tokeniser = load_model()

    print(f"Loading shared embedder: {EMBED_MODEL_NAME} ...")
    shared_embedder = SentenceTransformer(EMBED_MODEL_NAME)

    judge_fn, synth_fn = build_call_fns(model, tokeniser)

    phaser = Problem_Phaser(model, tokeniser, embed_model=shared_embedder)
    judge = Judge(llm_call_fn=judge_fn)
    memory_store = MemoryStore(ghost_persist_path=GHOST_PERSIST_PATH, embed_model=shared_embedder)
    synthesizer = Synthesizer(llm_call_fn=synth_fn)

    # Real fallback, not 0 -- initialize_colony() overwrites this with the
    # phaser's computed colony_budget, but if parse_problem/estimate_complexity
    # ever fails to supply one, a 0-budget colony dies on tick 1 with no
    # actionable error. 100 matches the phaser's own minimum (tier S) budget.
    colony_state = ColonyState(initial_budget=100, goal_embedding=None)
    task_graph = TaskGraph()
    messenger = Messenger()

    seed, seed_source = _seed_everything()
    print(f"[seed] {seed} ({seed_source}) -- replay this run with "
          f"{SEED_ENV}={seed}")

    budget_override = _budget_override_from_env()
    if budget_override is None:
        print(f"[budget] no {BUDGET_OVERRIDE_ENV} set -- using the phaser's "
              f"proposed colony budget for this run.")
    else:
        print(f"[budget] {BUDGET_OVERRIDE_ENV}={budget_override} -- overriding "
              f"the phaser's proposed colony budget.")

    orchestrator = Orchestrator(
        colony_state, task_graph, messenger,
        phaser=phaser,
        judge=judge,
        memory_store=memory_store,
        synthesizer=synthesizer,
        model=model,
        tokeniser=tokeniser,
        embed_model=shared_embedder,
        budget_override=budget_override,
        energy_trace_path=os.environ.get(ENERGY_TRACE_ENV, DEFAULT_ENERGY_TRACE).strip() or None,
    )
    return orchestrator


def main():
    orchestrator = build_orchestrator()

    print("\nProject Hive — Phase 1 Colony")
    problem_spec = input("What can we help you with today?\n")

    if not problem_spec.strip():
        print("Empty input. Exiting.")
        return

    try:
        final_answer = orchestrator.run(problem_spec)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _report_vram("after colony terminate + cache clear")

    print("\n=== FINAL ANSWER ===\n")
    print(final_answer)


if __name__ == "__main__":
    main()