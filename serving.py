"""
serving.py -- the v2 serving contract (TRAINING_SPEC.md §4).

One function turns a runtime prompt (the user turn) into model input ids. The
v2 training script (fine_tuning.py) renders training rows with this same
function, so training bytes and serving bytes cannot drift apart.

The runtime uses it only when HIVE_SERVING=v2 (W1). Unset, every call site
runs exactly as before (legacy: raw text, prompt penalties, adapter on).
Under v2: decide() is chat-templated with no penalty and the adapter on;
think(), the phaser, the judge and the synthesizer run with the adapter off
(it was trained only for decide()); the phaser, judge and synthesizer are
chat-templated with no penalty; think() keeps its raw-text cache seed.
"""
import ast
import contextlib
import hashlib
import os
import threading


def is_v2() -> bool:
    """True when the runtime serves the v2 contract (HIVE_SERVING=v2)."""
    return os.environ.get("HIVE_SERVING", "legacy").strip().lower() == "v2"


def stop_ids(tokenizer):
    """The two ids a v2 turn ends on (S3), passed to generate() explicitly."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    ids = []
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is None:
            continue
        if unk_id is not None and tid == unk_id:
            continue
        if tid not in ids:
            ids.append(tid)
    if not ids:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            ids.append(eos_id)
    return ids


_ADAPTER_OFF_DEPTH: dict[int, int] = {}
_ADAPTER_OFF_LOCK = threading.Lock()


def _is_adapter_merged(model) -> bool:
    if getattr(model, "merged", False):
        return True
    mods = getattr(model, "modules", None)
    if callable(mods):
        try:
            return any(getattr(m, "merged", False) for m in mods())
        except Exception:
            pass
    return False


def _model_device(model):
    """Resolve the model's device safely across unwrapped, PEFT, and fake models."""
    params = getattr(model, "parameters", None)
    if callable(params):
        try:
            first = next(params(), None)
            if first is not None and hasattr(first, "device"):
                return first.device
        except Exception:
            pass
    return getattr(model, "device", "cpu")


@contextlib.contextmanager
def adapter_off(model, force: bool = False):
    """Under v2 (or when force=True, e.g. Thinker), run the block with the LoRA
    adapter disabled. Legacy without force: no change. Re-entrant per model."""
    if not force and not is_v2():
        yield
        return
    if _is_adapter_merged(model):
        raise TypeError("adapter_off requires an unmerged PEFT model; this model's adapter is merged in place")
    if hasattr(model, "disable_adapter"):
        key = id(model)
        with _ADAPTER_OFF_LOCK:
            depth = _ADAPTER_OFF_DEPTH.get(key, 0)
            _ADAPTER_OFF_DEPTH[key] = depth + 1
        try:
            if depth == 0:
                with model.disable_adapter():
                    yield
            else:
                yield
        finally:
            with _ADAPTER_OFF_LOCK:
                remaining = _ADAPTER_OFF_DEPTH.get(key, 1) - 1
                if remaining <= 0:
                    _ADAPTER_OFF_DEPTH.pop(key, None)
                else:
                    _ADAPTER_OFF_DEPTH[key] = remaining
    elif getattr(model, "hive_no_adapter", False):
        yield
    else:
        raise TypeError("HIVE_SERVING=v2 needs an unmerged PEFT model (or the base arm, "
                        "adapter path 'none'): this model cannot switch its adapter off")


def _strip_docstrings(node):
    """Strip leading module/class/function docstrings from `node` in place."""
    for child in ast.walk(node):
        if isinstance(child, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (child.body and isinstance(child.body[0], ast.Expr)
                    and isinstance(child.body[0].value, ast.Constant)
                    and isinstance(child.body[0].value.value, str)):
                child.body = child.body[1:]
    return node


def _extract_prompt_ast(source_text, *, module_consts=(), class_consts=(), methods=(), funcs=()):
    """Collect normalized AST dumps for the specified module/class constants, methods, and functions."""
    tree = ast.parse(source_text)
    out = []
    class_map = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if any(any(t.startswith(p) if p.endswith("_") else t == p for p in module_consts) for t in targets):
                out.append(ast.unparse(_strip_docstrings(stmt)))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            t = stmt.target.id
            if any(t.startswith(p) if p.endswith("_") else t == p for p in module_consts):
                out.append(ast.unparse(_strip_docstrings(stmt)))
        elif isinstance(stmt, ast.FunctionDef) and stmt.name in funcs:
            out.append(ast.unparse(_strip_docstrings(stmt)))
        elif isinstance(stmt, ast.ClassDef) and stmt.name in ("Agent", "Orchestrator"):
            class_map[stmt.name] = stmt
    for cls_name, cls_node in class_map.items():
        for stmt in cls_node.body:
            if isinstance(stmt, ast.Assign):
                targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                if any(t in class_consts for t in targets):
                    out.append(f"{cls_name}.{ast.unparse(_strip_docstrings(stmt))}")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if stmt.target.id in class_consts:
                    out.append(f"{cls_name}.{ast.unparse(_strip_docstrings(stmt))}")
            elif isinstance(stmt, ast.FunctionDef) and stmt.name in methods:
                out.append(f"{cls_name}.{ast.unparse(_strip_docstrings(stmt))}")
    return out


def prompt_builder_hash(root=None) -> str:
    """S6: a hash over only the runtime AST symbols that shape prompts.
    Comments, docstrings, and unrelated runtime edits do not change it."""
    root = root or os.path.dirname(os.path.abspath(__file__))
    specs = {
        "agent_node.py": dict(
            module_consts=("_EX_", "EXEMPLAR_", "PROMPT_EXEMPLARS", "MAX_DECOMPOSER_GENERATION", "MAX_AGENT_GENERATION"),
            funcs=("may_spawn_decomposers", "may_convert_to_decomposer", "role_may_use_tools"),
            class_consts=(
                "TOOL_CAP_MESSAGE", "MAX_NON_TERMINAL_CYCLES", "MAX_CONSECUTIVE_TOOL_FAILURES",
                "MAX_TOOL_ATTEMPTS_PER_AGENT", "MAX_DISABLED_TOOL_ATTEMPTS",
                "_EARLIER_ATTEMPTS_HEADER", "GHOST_REASON_MAX_CHARS", "_NO_STATED_REASON",
            ),
            methods=(
                "_get_format_example", "_get_role_constraint_str", "_goal_referent_str",
                "_request_str", "_ghost_context_str", "_child_status_block",
                "_decomposer_final_rule", "_build_prompt", "final_only", "final_actions",
                "_decomposer_spawn_done", "_decomposer_without_completed_child",
                "_decomposer_awaiting_first_spawn", "receive_tool_result",
                "_tools_blocked", "_role_may_tool", "tool_circuit_open",
                "disabled_tool_closed", "tool_budget_exhausted", "cycles_capped",
            ),
        ),
        "orchestrator.py": dict(
            class_consts=("CHILD_EXCERPT_CHARS", "CHILD_RESULT_MAX_CHARS"),
            methods=("_goal_line", "_child_ghost_context", "_summarize_tool_result"),
        ),
        "text_utils.py": dict(
            funcs=("record_decision_text", "sanitize_thought_text", "strip_special_tokens"),
        ),
    }
    h = hashlib.sha256()
    for fname, kw in specs.items():
        with open(os.path.join(root, fname), "r", encoding="utf-8") as fh:
            chunks = _extract_prompt_ast(fh.read().replace("\r\n", "\n"), **kw)
        h.update(fname.encode("utf-8") + b"\n")
        for chunk in chunks:
            h.update(chunk.encode("utf-8") + b"\n")
    return h.hexdigest()[:12]


def encode(tokenizer, user_text: str, device, prefill: str = ""):
    """generate() inputs for a v2 call: the rendered chat prompt as a batch
    of one, with its attention mask."""
    import torch
    ids = torch.tensor([render(tokenizer, user_text, prefill=prefill)], device=device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def call_fn(model, tokenizer, greedy=False, prefill="", max_new_tokens=300):
    """The v2 prompt -> text call for the judge (greedy, prefill "REASONING:")
    and the synthesizer (sampled): chat template, adapter off, no prompt
    penalty, explicit stops. A prompt ending in `prefill` has it moved out of
    the user turn into the assistant turn (S9), so the model continues directly
    from the prefill; the judge prepends it to the completion as before."""
    import torch

    def call(prompt: str) -> str:
        pre = ""
        stripped_prompt = prompt.rstrip()
        if prefill and stripped_prompt.endswith(prefill):
            prompt, pre = stripped_prompt[:-len(prefill)], prefill
        inputs = encode(tokenizer, prompt, _model_device(model), prefill=pre)
        if greedy:
            sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            min_toks = min(2, max_new_tokens)
        else:
            sampling = dict(do_sample=True, temperature=0.7, top_p=0.9)
            min_toks = min(10, max_new_tokens)
        with torch.no_grad(), adapter_off(model):
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=min_toks,
                                 **sampling, eos_token_id=stop_ids(tokenizer),
                                 pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return call

# Qwen3's generation prompt with thinking off: an empty think block, then the
# answer. Training and serving must both end the prompt exactly here.
EMPTY_THINK_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat_template_sha256(tokenizer) -> str:
    """sha256 of the tokenizer's chat template text (S5 pin)."""
    template = getattr(tokenizer, "chat_template", None) or ""
    if isinstance(template, dict):  # some tokenizers keep named templates
        template = template.get("default") or next(iter(template.values()), "")
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def render_text(tokenizer, user_text: str, thinking: bool = False, prefill: str = "") -> str:
    """The exact prompt string the model reads: one user turn, no system
    turn, generation prompt appended, then an optional assistant prefill."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    if not thinking and not text.endswith(EMPTY_THINK_TAIL):
        raise ValueError("chat template did not end a thinking-off prompt with the "
                         "empty think block; check the pinned tokenizer")
    return text + prefill


def render(tokenizer, user_text: str, thinking: bool = False, prefill: str = ""):
    """Input ids (list of int) for render_text."""
    text = render_text(tokenizer, user_text, thinking=thinking, prefill=prefill)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_training_pair(tokenizer, user_text: str, response: str, max_length: int):
    """{"input_ids", "labels"} for one supervised row (TRAINING_SPEC §11).

    The prompt is rendered by render(); the full conversation by the chat
    template with the assistant turn. The prompt must be an exact prefix of
    the conversation, loss falls on the response and its <|im_end|>, and the
    newline the template writes after <|im_end|> is masked. Rows longer than
    max_length are rejected, never truncated."""
    # The template lstrips a leading newline and splits on </think>: either
    # would make the trained target differ from the row. Loud, not silent.
    if response != response.lstrip("\r\n") or "</think>" in response or "<think>" in response:
        raise ValueError("response starts with a newline or contains a think tag")
    prompt_ids = render(tokenizer, user_text)
    full_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text},
         {"role": "assistant", "content": response}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt is not a prefix of prompt+response under this template")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    # Supervise up to and including the LAST <|im_end|>; mask what follows it.
    try:
        last_end = len(full_ids) - 1 - full_ids[::-1].index(im_end)
    except ValueError:
        raise ValueError("no <|im_end|> after the response")
    if last_end < len(prompt_ids):
        raise ValueError("empty supervised response")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):last_end + 1]
    labels += [-100] * (len(full_ids) - len(labels))
    if len(full_ids) > max_length:
        raise ValueError(f"{len(full_ids)} tokens exceeds max_length {max_length}; "
                         "truncation is forbidden")
    return {"input_ids": full_ids, "labels": labels}
