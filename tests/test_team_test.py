"""Regression tests for cache_logger/team_test.py and its Kaggle notebook."""
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cache_logger"))
import team_test as tt  # noqa: E402


def test_make_jobs_all_answers_are_non_negative_and_balanced():
    jobs = tt.make_jobs(seed=2027)
    assert len(jobs) == 12
    for j in jobs:
        assert len(j["parts"]) == tt.PARTS
        for p in j["parts"]:
            assert isinstance(p["answer"], int) and p["answer"] >= 0
    # Balanced across separate and linked halves: 4 of each of the 6 kinds
    for linked in (False, True):
        counts = {}
        for j in jobs:
            if j["linked"] == linked:
                for p in j["parts"]:
                    counts[p["kind"]] = counts.get(p["kind"], 0) + 1
        assert counts == {k: 4 for k in tt.KINDS}
    # No negative answers (and therefore no ambiguous negative modulo) across 200 seeds
    for s in range(200):
        for j in tt.make_jobs(seed=s):
            for p in j["parts"]:
                assert p["answer"] >= 0


def test_start_rejects_negative_linked_input():
    with pytest.raises(AssertionError, match="negative linked input"):
        tt._start(-32, "the answer to part 3", 343, 97)


@pytest.mark.parametrize("text, expected", [
    ("<think>PART 1: 999</think>\nPART 1: 42\nPART 2: 100", {1: 42, 2: 100}),
    # Unclosed <think> must never scrape scratchpad numbers
    ("<think>Try PART 1: 999, wait that might be wrong", {}),
    # Exact .0 whole numbers parse; non-integer decimals never backtrack to a prefix digit
    ("<think>done</think>\nPART 1: 42.0", {1: 42}),
    ("<think>done</think>\nPART 1: 42.00", {1: 42}),
    ("<think>done</think>\nPART 1: 42.5", {}),
    ("<think>done</think>\nPART 1: 1,234.5", {}),
    ("<think>done</think>\nPART 1: 1,234", {1: 1234}),
    ("<think>done</think>\nPART 1: 42, PART 2: 99", {1: 42, 2: 99}),
    # LaTeX \boxed and markdown
    ("<think>done</think>\nPART 1: \\boxed{42}", {1: 42}),
    ("<think>done</think>\nPART 1: $\\boxed{1,234}$", {1: 1234}),
    ("<think>done</think>\n**PART 1:** **42**", {1: 42}),
    ("<think>done</think>\n- **PART 2:** 77", {2: 77}),
    # Line-anchored final answer must not be overwritten by later prose mentioning "part 1: ..."
    ("<think>done</think>\nPART 1: 185\nNote for part 1: 3 crates were chosen.", {1: 185}),
    # Inline fallback still uses the last inline mention when no line-anchored match exists
    ("<think>done</think>\nSummary: PART 1: 100. Correction: PART 1: 185.", {1: 185}),
    # Unicode minus
    ("<think>done</think>\nPART 1: \u221215", {1: -15}),
])
def test_read_answers_edge_cases(text, expected):
    assert tt.read_answers(text) == expected


def test_close_prefix_respects_already_answered_parts_and_adds_newline():
    assert tt._close_prefix("still thinking", "PART 1:", (1, 2, 3, 4)).endswith("</think>\n\nPART 1:")
    assert tt._close_prefix("ok</think>\nPART 1: 10\nPART 2: 20\nPART 3: 30\nPART 4: ",
                            "PART 1:", (1, 2, 3, 4)) == "\nPART 4:"
    assert tt._close_prefix("ok</think>\nPART 1: 10\nPART 2: 20\nPART 3: 30\nPART 4: 40",
                            "PART 1:", (1, 2, 3, 4)) is None
    assert tt._close_prefix("ok</think>\nThe answer is", "PART 2:", (2,)) == "\nPART 2:"
    assert tt._close_prefix("ok</think>\nPART 2: 77", "PART 2:", (2,)) is None


def test_think_marks_unclosed_think_so_eos_inside_think_yields_no_answer():
    import torch

    class _Enc(dict):
        def to(self, _device):
            return self

    class _FakeTok:
        def convert_tokens_to_ids(self, t):
            return 1 if t == "<|im_end|>" else 2

        def apply_chat_template(self, msgs, **k):
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"

        def __call__(self, texts, **k):
            return _Enc(input_ids=torch.tensor([[10, 11]] * len(texts)))

        def decode(self, ids, skip_special_tokens=False):
            return "maybe PART 1: 999?"

    class _FakeModel:
        device = torch.device("cpu")

        def generate(self, input_ids, **k):
            # 2 prompt tokens + 2 generated tokens + eos (1) -> uncapped, never closed </think>
            return torch.tensor([[10, 11, 20, 21, 1]] * input_ids.shape[0])

    rows = tt.think(_FakeModel(), _FakeTok(), ["solve"], cap=100, forced="PART 1:", expect=(1,))
    assert rows[0]["capped"] is False
    assert rows[0]["text"].startswith("<think>\n")
    assert tt.read_answers(rows[0]["text"]) == {}


def test_run_cleans_taken_lock_on_crash_and_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "load", lambda: (None, None))
    calls = {"n": 0}

    def flaky_chunk(arm, group, call):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash")
        return [{"arm": arm, "job": j["id"], "answers": {1: 1, 2: 2, 3: 3, 4: 4},
                 "calls": [{"text": "<think>ok</think>\nPART 1: 1\nPART 2: 2\nPART 3: 3\nPART 4: 4",
                            "tokens": 10, "capped": False}]} for j in group]

    monkeypatch.setattr(tt, "run_chunk", flaky_chunk)
    args = SimpleNamespace(card="0", first="solo", out=str(tmp_path))
    with pytest.raises(RuntimeError, match="simulated crash"):
        tt.run(args)
    # Lock file and ready marker must be cleaned up on crash so another worker can take the chunk.
    assert list(tmp_path.glob("*.taken")) == []
    assert list(tmp_path.glob(".ready_*")) == []
    # Re-run finishes all 10 chunks cleanly with no lingering lock files.
    tt.run(args)
    assert len(list(tmp_path.glob("*.json"))) == 10
    assert list(tmp_path.glob("*.taken")) == []
    assert list(tmp_path.glob(".ready_*")) == []


def test_chunk_seed_is_order_sensitive():
    assert tt._chunk_seed("solo_separate-1_linked-6") != tt._chunk_seed("solo_separate-2_linked-5")
    team, solo = tt.chunks(tt.make_jobs())
    seeds = [tt._chunk_seed(f"{arm}_{'_'.join(ids)}") for arm, ids in team + solo]
    assert len(seeds) == len(set(seeds)) == 10


def test_notebook_cells_are_valid_hardened_and_synced():
    # Validate syntax of CELL_1 (minus magic !pip) and CELL_3
    cell1_py = "\n".join(l for l in tt.CELL_1.splitlines() if not l.startswith("!"))
    ast.parse(cell1_py)
    ast.parse(tt.CELL_3)
    assert "version('accelerate') == '1.15.0'" in tt.CELL_1
    assert "HF_HUB_DISABLE_XET" in tt.CELL_3
    assert ".ready_" in tt.CELL_3
    assert "w.wait(" in tt.CELL_3
    assert "log.close()" in tt.CELL_3
    nb_path = ROOT / "cache_logger" / "drill" / "team_test_kaggle.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "".join(nb["cells"][0]["source"]) == tt.CELL_1
        assert "".join(nb["cells"][1]["source"]) == tt.CELL_2 + (ROOT / "cache_logger" / "team_test.py").read_text(encoding="utf-8")
        assert "".join(nb["cells"][2]["source"]) == tt.CELL_3


def test_a_reply_at_the_cap_is_closed_in_the_same_run():
    """A second pass over a long reply filled the T4, so there must not be one."""
    import torch
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    class _Tok:
        def decode(self, ids, skip_special_tokens=False):
            return "".join(map(chr, ids))

        def __call__(self, text, **k):
            return {"input_ids": [ord(c) for c in text]}

    eos, plen, cap = [1, 2], 2, 20
    said = ["x" * 20, "ok</think>\nPART 1: 7", "done" + chr(1) + chr(2) * 15]
    assert [len(r) for r in said] == [20, 20, 20]
    ids = torch.tensor([[9, 9] + [ord(c) for c in r] for r in said])
    step = tt.closer(_Tok(), plen, cap, "PART 1:", (1,), eos)
    warpers = [TemperatureLogitsWarper(0.6), TopKLogitsWarper(20), TopPLogitsWarper(0.95)]
    scores = torch.zeros(3, 128)
    scores[:, ord("5")] = 1.0
    assert step(ids[:, :-1], scores) is scores          # nothing is touched before the cap
    wrote = ["", "", ""]
    for _ in range(80):
        s = step(ids, scores)
        for w in warpers:
            s = w(ids, s)
        probs = torch.softmax(s, dim=-1)
        assert not torch.isnan(probs).any()
        nxt = torch.multinomial(probs, num_samples=1).squeeze(1)
        wrote = [w + chr(t) for w, t in zip(wrote, nxt.tolist())]
        ids = torch.cat([ids, nxt[:, None]], 1)
    close = tt._close_prefix("x", "PART 1:", (1,))
    assert wrote[0].startswith(close + "5")             # still thinking: told to stop, then goes on by itself
    assert wrote[1][0] == chr(1) and set(wrote[1][1:]) == {chr(2)}   # already answered: ends immediately, then pads
    assert set(wrote[2]) == {chr(2)}                    # already finished before cap: stays padded, never injects close

    # Partial multi-part answer after </think> forces only the next missing part
    partial = "ok</think>\nPART 1: 7"
    ids_p = torch.tensor([[9, 9] + [ord(c) for c in partial]])
    step_p = tt.closer(_Tok(), plen, len(partial), "PART 1:", (1, 2), eos)
    scores_p = torch.zeros(1, 128)
    scores_p[:, ord("8")] = 1.0
    wrote_p = ""
    for _ in range(20):
        nxt = step_p(ids_p, scores_p).argmax(-1)
        wrote_p += chr(int(nxt[0]))
        ids_p = torch.cat([ids_p, nxt[:, None]], 1)
    assert wrote_p.startswith("\nPART 2:8")


def test_teller_runs_safely_on_cpu_at_interval(capsys):
    import torch
    tell = tt.teller(prompt_len=4)
    ids = torch.zeros(2, 4 + tt.TELL_EVERY, dtype=torch.long)
    out = tell(ids, None)
    assert out.dtype == torch.bool and out.shape == (2,) and not out.any()
    captured = capsys.readouterr().out
    assert f"{tt.TELL_EVERY} tokens, 2 at once," in captured
    assert "card memory" not in captured
