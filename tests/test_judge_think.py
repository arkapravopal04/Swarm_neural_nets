"""Unit tests for thinking-ON tier-3 judging (HIVE_JUDGE_THINK=1 under HIVE_SERVING=v2)."""
import ast
import contextlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench_runner  # noqa: E402
import serving  # noqa: E402
from judge import Judge  # noqa: E402


def _load_main_build_call_fns():
    """Lift main.build_call_fns + main.build_llm_call_fn without pulling heavy optional deps."""
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    keep = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("build_llm_call_fn", "build_call_fns")
    ]
    assert len(keep) == 2, "main.py must define build_llm_call_fn and build_call_fns"
    ns = {"torch": torch, "serving": serving, "Judge": Judge}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "main.py", "exec"), ns)
    return ns["build_call_fns"]


class _MiniChatTokenizer:
    eos_token_id = 2
    pad_token_id = 2
    unk_token_id = None

    def __init__(self):
        self._v = {"<|im_end|>": 2, "<|endoftext|>": 3}
        self._inv = {2: "<|im_end|>", 3: "<|endoftext|>"}
        self._nxt = 10

    def convert_tokens_to_ids(self, tok):
        return self._v.get(tok)

    def _enc(self, text):
        ids = []
        i = 0
        specials = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>")
        while i < len(text):
            hit = False
            for sp in specials:
                if text.startswith(sp, i):
                    if sp not in self._v:
                        self._v[sp] = self._nxt
                        self._inv[self._nxt] = sp
                        self._nxt += 1
                    ids.append(self._v[sp])
                    i += len(sp)
                    hit = True
                    break
            if not hit:
                ch = text[i]
                if ch not in self._v:
                    self._v[ch] = self._nxt
                    self._inv[self._nxt] = ch
                    self._nxt += 1
                ids.append(self._v[ch])
                i += 1
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        out = f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
        if add_generation_prompt:
            if enable_thinking:
                out += "<|im_start|>assistant\n"
            else:
                out += serving.EMPTY_THINK_TAIL
        return self._enc(out) if tokenize else out

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = self._enc(text)
        if return_tensors == "pt":
            class _Batch(dict):
                def to(self, device):
                    return _Batch({k: v.to(device) for k, v in self.items()})
            return _Batch({"input_ids": torch.tensor([ids], dtype=torch.long)})
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for t in ids:
            s = self._inv.get(int(t), "")
            if skip_special_tokens and s in ("<|im_end|>", "<|endoftext|>"):
                continue
            out.append(s)
        return "".join(out)


class _RecordingModel:
    device = torch.device("cpu")

    def __init__(self, tok, replies):
        self.tok = tok
        self.replies = list(replies)
        self.off = False
        self.calls = []

    @contextlib.contextmanager
    def disable_adapter(self):
        self.off = True
        try:
            yield
        finally:
            self.off = False

    def generate(self, input_ids, attention_mask=None, **kw):
        idx = min(len(self.calls), len(self.replies) - 1)
        prompt_text = self.tok.decode(input_ids[0].tolist(), skip_special_tokens=False)
        self.calls.append({"prompt": prompt_text, "adapter_off": self.off, "kwargs": dict(kw)})
        extra = self.tok(self.replies[idx], add_special_tokens=False)["input_ids"]
        return torch.cat([input_ids, torch.tensor([extra], dtype=torch.long)], dim=1)


def test_judge_thinking_env_helpers(monkeypatch):
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    monkeypatch.delenv("HIVE_JUDGE_THINK", raising=False)
    assert serving.judge_thinking() is False

    # Requires v2 serving
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    assert serving.judge_thinking() is False

    monkeypatch.setenv("HIVE_SERVING", "v2")
    for truthy in ("1", "true", "TRUE", "on", "yes"):
        monkeypatch.setenv("HIVE_JUDGE_THINK", truthy)
        assert serving.judge_thinking() is True
    for falsy in ("", "0", "false", "off", "no"):
        monkeypatch.setenv("HIVE_JUDGE_THINK", falsy)
        assert serving.judge_thinking() is False

    monkeypatch.delenv("HIVE_JUDGE_THINK_TOKENS", raising=False)
    monkeypatch.delenv("HIVE_JUDGE_THINK_FILL", raising=False)
    assert serving.judge_think_max_tokens() == 1536
    assert serving.judge_think_fill_tokens() == 384
    monkeypatch.setenv("HIVE_JUDGE_THINK_TOKENS", "2048")
    monkeypatch.setenv("HIVE_JUDGE_THINK_FILL", "256")
    assert serving.judge_think_max_tokens() == 2048
    assert serving.judge_think_fill_tokens() == 256
    monkeypatch.setenv("HIVE_JUDGE_THINK_TOKENS", "bad")
    assert serving.judge_think_max_tokens() == 1536


def test_call_fn_thinking_on_clean_reply_and_strips_think(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    tok = _MiniChatTokenizer()
    model = _RecordingModel(
        tok,
        ["<think>3 * 4 = 12, candidate says 13 -> wrong.</think>\nREASONING: 3*4 is 12, not 13.\nVERDICT: reject<|im_end|>"],
    )
    fn = serving.call_fn(
        model, tok, greedy=False, prefill="", max_new_tokens=1536,
        thinking=True, fill_tokens=384, temperature=0.6, top_p=0.95, top_k=20,
    )
    out = fn("Judge this.")
    assert len(model.calls) == 1
    c = model.calls[0]
    assert c["adapter_off"] is True
    assert c["prompt"].endswith("<|im_start|>assistant\n")
    assert serving.EMPTY_THINK_TAIL not in c["prompt"]
    assert c["kwargs"]["do_sample"] is True
    assert c["kwargs"]["temperature"] == pytest.approx(0.6)
    assert c["kwargs"]["top_p"] == pytest.approx(0.95)
    assert c["kwargs"]["top_k"] == 20
    assert c["kwargs"]["max_new_tokens"] == 1536
    assert "<think>" not in out and "</think>" not in out
    assert out == "REASONING: 3*4 is 12, not 13.\nVERDICT: reject"


def test_call_fn_thinking_on_clean_closure_when_capped_unclosed_think(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    tok = _MiniChatTokenizer()
    model = _RecordingModel(
        tok,
        [
            "<think>Still checking the integral...",  # no stop token -> capped!
            "REASONING: The integral equals 3.2, not 3.3.\nVERDICT: reject<|im_end|>",
        ],
    )
    fn = serving.call_fn(model, tok, max_new_tokens=64, thinking=True, fill_tokens=128)
    out = fn("Judge this.")
    assert len(model.calls) == 2
    # Closure pass must run adapter-off, greedy, with </think> injected
    assert model.calls[1]["adapter_off"] is True
    assert model.calls[1]["kwargs"]["do_sample"] is False
    assert model.calls[1]["kwargs"]["max_new_tokens"] == 128
    assert "\n</think>\n\n" in model.calls[1]["prompt"]
    assert "<think>" not in out and "</think>" not in out
    assert "VERDICT: reject" in out
    assert fn.last["capped"] is False and fn.last["tokens"] > 0   # J-6: read by the judge


def test_call_fn_thinking_on_clean_closure_when_capped_after_think_before_verdict(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    tok = _MiniChatTokenizer()
    model = _RecordingModel(
        tok,
        [
            "<think>Done.</think>\nREASONING: The answer matches 3.2. VERD",  # capped mid-VERDICT!
            "ICT: accept<|im_end|>",
        ],
    )
    fn = serving.call_fn(model, tok, max_new_tokens=64, thinking=True, fill_tokens=128)
    out = fn("Judge this.")
    assert len(model.calls) == 2
    # Must NOT inject a second </think> when already closed
    assert model.calls[1]["prompt"].count("</think>") == 1
    assert "VERDICT: accept" in out


def test_build_call_fns_and_judge_deep_critique_thinking_on_vs_off(monkeypatch):
    build_call_fns = _load_main_build_call_fns()
    monkeypatch.setenv("HIVE_SERVING", "v2")
    tok = _MiniChatTokenizer()

    # Default (HIVE_JUDGE_THINK unset): thinking-OFF, greedy, REASONING: prefill, 450 tokens
    monkeypatch.delenv("HIVE_JUDGE_THINK", raising=False)
    m_off = _RecordingModel(tok, ["Matches the data.\nVERDICT: accept<|im_end|>"])
    judge_fn_off, _ = build_call_fns(m_off, tok)
    j_off = Judge(llm_call_fn=judge_fn_off)
    r_off = j_off.deep_critique("ANSWER: 12", "Compute 3*4.")
    assert r_off["verdict"] == "accept"
    assert m_off.calls[0]["prompt"].endswith(serving.EMPTY_THINK_TAIL + Judge.REASONING_PREFILL)
    assert m_off.calls[0]["kwargs"]["max_new_tokens"] == 450
    assert m_off.calls[0]["kwargs"]["do_sample"] is False

    # With HIVE_JUDGE_THINK=1: thinking-ON, sampled T=0.6, no REASONING: prefill, 1536+384
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    m_on = _RecordingModel(
        tok,
        ["<think>3*4=12, matches.</think>\nREASONING: 3*4 equals 12.\nVERDICT: accept<|im_end|>"],
    )
    judge_fn_on, synth_fn = build_call_fns(m_on, tok)
    j_on = Judge(llm_call_fn=judge_fn_on)
    r_on = j_on.deep_critique("ANSWER: 12", "Compute 3*4.")
    assert r_on["verdict"] == "accept"
    assert "<think>" not in r_on["reasoning"]
    assert m_on.calls[0]["prompt"].endswith("<|im_start|>assistant\n")
    assert Judge.REASONING_PREFILL not in m_on.calls[0]["prompt"].splitlines()[-1]
    assert m_on.calls[0]["kwargs"]["max_new_tokens"] == 1536
    assert m_on.calls[0]["kwargs"]["do_sample"] is True
    assert m_on.calls[0]["kwargs"]["temperature"] == pytest.approx(0.6)

    # Synthesizer stays thinking-OFF
    synth_fn("Format the answer.")
    assert m_on.calls[1]["prompt"].endswith(serving.EMPTY_THINK_TAIL)
    assert m_on.calls[1]["kwargs"]["max_new_tokens"] == 700


def test_deep_critique_strips_raw_think_and_never_accepts_an_unclosed_think(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")

    # Even if a custom llm_call_fn returns raw <think>...</think>, Judge strips it
    j = Judge(llm_call_fn=lambda p: "<think>secret scratchpad VERDICT: reject</think>\nREASONING: Right.\nVERDICT: accept")
    r = j.deep_critique("ANSWER: 12", "Compute 3*4.")
    assert r["verdict"] == "accept"
    assert "secret scratchpad" not in r["reasoning"]

    # Unclosed <think> is no ruling (J-6) and never leaks scratchpad
    j_unclosed = Judge(llm_call_fn=lambda p: "<think>might be VERDICT: accept but still checking...")
    r_unclosed = j_unclosed.deep_critique("ANSWER: 12", "Compute 3*4.")
    assert r_unclosed["verdict"] == "unknown"
    assert "still checking" not in r_unclosed["reasoning"]


def test_bench_stamp_separates_judge_think_and_preserves_legacy_compat(monkeypatch):
    for k in list(os.environ):
        if k.startswith("HIVE_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HIVE_SERVING", "v2")   # the thinking judge exists only under v2
    base_stamp = bench_runner._run_stamp(24)
    assert "HIVE_JUDGE_THINK" not in base_stamp

    # Explicit '0' / 'off' matches unset
    monkeypatch.setenv("HIVE_JUDGE_THINK", "0")
    assert bench_runner._run_stamp(24) == base_stamp
    monkeypatch.setenv("HIVE_JUDGE_THINK", "off")
    assert bench_runner._run_stamp(24) == base_stamp

    # Enabled '1' / 'true' produces distinct stamp
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    on_stamp = bench_runner._run_stamp(24)
    assert on_stamp != base_stamp
    assert on_stamp["HIVE_JUDGE_THINK"] == "1"
    monkeypatch.setenv("HIVE_JUDGE_THINK", "true")
    assert bench_runner._run_stamp(24) == on_stamp


def test_bench_stamp_ignores_judge_think_settings_when_off(monkeypatch):
    for k in list(os.environ):
        if k.startswith("HIVE_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HIVE_SERVING", "v2")
    base_stamp = bench_runner._run_stamp(24)

    # The notebook always sets the budgets; with the judge off they must not count.
    monkeypatch.setenv("HIVE_JUDGE_THINK_TOKENS", "1536")
    monkeypatch.setenv("HIVE_JUDGE_THINK_FILL", "384")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "0")
    assert bench_runner._run_stamp(24) == base_stamp

    # Legacy serving never thinks, so HIVE_JUDGE_THINK=1 there changes nothing either.
    monkeypatch.setenv("HIVE_SERVING", "legacy")
    legacy_stamp = bench_runner._run_stamp(24)
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")
    assert bench_runner._run_stamp(24) == legacy_stamp

    # On under v2: the switch and both budgets are stamped, and a budget change shows.
    monkeypatch.setenv("HIVE_SERVING", "v2")
    on_stamp = bench_runner._run_stamp(24)
    assert on_stamp["HIVE_JUDGE_THINK"] == "1"
    assert on_stamp["HIVE_JUDGE_THINK_TOKENS"] == "1536"
    assert on_stamp["HIVE_JUDGE_THINK_FILL"] == "384"
    monkeypatch.setenv("HIVE_JUDGE_THINK_TOKENS", "2048")
    assert bench_runner._run_stamp(24) != on_stamp


def test_colony_gates_notebook_valid_python_with_judge_think():
    nb = json.loads((ROOT / "colony_gates_kaggle.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        if src.lstrip().startswith("!"):
            continue
        ast.parse(src, filename=f"gates_cell_{idx}.py")
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "JUDGE_THINK = True" in full_src
    assert "HIVE_JUDGE_THINK" in full_src
    assert "-jthink" in full_src


def test_colony_gates_colab_notebook_valid_python_and_oom_guards():
    nb = json.loads((ROOT / "colony_gates_colab.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        if src.lstrip().startswith("!"):
            continue
        ast.parse(src, filename=f"colab_gates_cell_{idx}.py")
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "PYTORCH_CUDA_ALLOC_CONF" in full_src
    assert "expandable_segments:True" in full_src
    assert "device='cpu'" in full_src
    assert "JUDGE_THINK = True" in full_src
    assert "HIVE_JUDGE_THINK" in full_src
    assert "-jthink" in full_src
    # Allocator env var must be set in an earlier cell than torch is imported
    assert full_src.index("PYTORCH_CUDA_ALLOC_CONF") < full_src.index("shutil, torch")


def test_call_fn_thinking_on_preopened_think_prompt_closes_and_strips(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    monkeypatch.setenv("HIVE_JUDGE_THINK", "1")

    class _PreopenTok(_MiniChatTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            out = f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n<think>\n" if enable_thinking else serving.EMPTY_THINK_TAIL
            return self._enc(out) if tokenize else out

    tok = _PreopenTok()
    model = _RecordingModel(
        tok,
        [
            "still checking arithmetic without emitting opening tag...",  # capped, unclosed
            "REASONING: Arithmetic is wrong.\nVERDICT: reject<|im_end|>",
        ],
    )
    fn = serving.call_fn(model, tok, max_new_tokens=64, thinking=True, fill_tokens=128)
    out = fn("Judge this.")
    assert len(model.calls) == 2
    assert "\n</think>\n\n" in model.calls[1]["prompt"]
    assert "still checking" not in out
    assert out == "REASONING: Arithmetic is wrong.\nVERDICT: reject"

