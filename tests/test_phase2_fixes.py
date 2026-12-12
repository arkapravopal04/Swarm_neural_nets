"""Tests verifying Phase 2 fixes across serving.py, thinker.py, and agent_node.py."""
import contextlib
import json
from types import SimpleNamespace

import pytest
import torch

import serving
import thinker
import agent_node
from agent_node import Agent, _ActionPayloadStop, _NEXT_ACTION_LINE_RE
from colony_state import AgentNode
from event_queue import Messenger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent(role="executor", generation=1, has_spawned=False):
    node = AgentNode(
        agent_id="a-test",
        role=role,
        status="running",
        parent_id="root" if generation > 0 else None,
        task="Solve the task carefully",
        task_id="t-test",
        generation=generation,
        has_spawned=has_spawned,
    )
    return Agent(tokeniser=None, model=None, message=Messenger(), node=node)


class _DummyInputs(dict):
    def to(self, device):
        return self


def _fake_decide_agent(reply, role="executor", generation=1, has_spawned=False):
    agent = _make_agent(role=role, generation=generation, has_spawned=has_spawned)
    seen_kwargs = []

    class _Tok:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors=None):
            return _DummyInputs(input_ids=torch.zeros((1, 3), dtype=torch.long))

        def decode(self, tokens, skip_special_tokens=True):
            return reply

    class _Mod:
        device = "cpu"

        def generate(self, input_ids=None, **kwargs):
            seen_kwargs.append(kwargs)
            return torch.zeros((1, 7), dtype=torch.long)

    agent.tokeniser = _Tok()
    agent.model = _Mod()
    return agent, seen_kwargs


# ---------------------------------------------------------------------------
# B1, B11, B19: serving.py
# ---------------------------------------------------------------------------

def test_b19_stop_ids_filters_none_and_unk():
    class _Tok:
        unk_token_id = 99
        eos_token_id = 2

        def convert_tokens_to_ids(self, tok):
            return {"<|im_end|>": None, "<|endoftext|>": 99}[tok]

    assert serving.stop_ids(_Tok()) == [2]

    class _Tok2:
        unk_token_id = 0
        eos_token_id = 2

        def convert_tokens_to_ids(self, tok):
            return {"<|im_end|>": 151645, "<|endoftext|>": 0}[tok]

    assert serving.stop_ids(_Tok2()) == [151645]


def test_b11_adapter_off_reentrant_and_merged_check(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    events = []

    class _PeftStub:
        @contextlib.contextmanager
        def disable_adapter(self):
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    m = _PeftStub()
    with serving.adapter_off(m):
        with serving.adapter_off(m):
            events.append("inner")
    assert events == ["enter", "inner", "exit"]

    merged_model = SimpleNamespace(merged=True, disable_adapter=contextlib.nullcontext)
    with pytest.raises(TypeError, match="merged"):
        with serving.adapter_off(merged_model):
            pass


def test_b19_call_fn_greedy_device_prefill_and_crlf(monkeypatch):
    monkeypatch.setenv("HIVE_SERVING", "v2")
    seen = {}

    class _Tok:
        eos_token_id = 2
        unk_token_id = 0

        def convert_tokens_to_ids(self, t):
            return {"<|im_end|>": 1, "<|endoftext|>": 2}[t]

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"USER:{msgs[0]['content']}{serving.EMPTY_THINK_TAIL}"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text[:20]]}

        def decode(self, ids, skip_special_tokens=True):
            return "accept"

    class _ParamModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.hive_no_adapter = True

        def generate(self, **kw):
            seen.update(kw)
            return torch.tensor([[10, 11, 12, 13]])

    m = _ParamModel()
    fn = serving.call_fn(m, _Tok(), greedy=True, prefill="VERDICT:")
    out = fn("Critique this\nVERDICT:   \n")
    assert out == "accept"
    assert seen["temperature"] is None and seen["top_p"] is None and seen["top_k"] is None
    assert seen["min_new_tokens"] == 2

    with pytest.raises(ValueError, match="newline"):
        serving.encode_training_pair(_Tok(), "hi", "\r\nACTION: REPORT", 100)


# ---------------------------------------------------------------------------
# B1, B10, B18: thinker.py
# ---------------------------------------------------------------------------

def test_b1_b18_thinker_default_n_adapter_off_and_continue_tokens(monkeypatch):
    monkeypatch.delenv("HIVE_SERVING", raising=False)
    t = thinker.Thinker()
    assert t.n == 1

    adapter_calls = []
    gen_kwargs = []

    class _Tok:
        pad_token_id = 0
        unk_token_id = 999
        eos_token_id = 1

        def convert_tokens_to_ids(self, s):
            return {"<|im_end|>": 1, "<|endoftext|>": 2}[s]

        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": torch.tensor([[ord(c) + 10 for c in text]])}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i - 10) for i in (ids.tolist() if hasattr(ids, "tolist") else ids) if i >= 10)

    class _Mod:
        device = "cpu"

        @contextlib.contextmanager
        def disable_adapter(self):
            adapter_calls.append(True)
            yield

        def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
            gen_kwargs.append(kw)
            enc = lambda s: [ord(c) + 10 for c in s]
            if kw.get("num_return_sequences"):
                return torch.tensor([input_ids[0].tolist() + enc("<think>work")])
            return torch.tensor([input_ids[0].tolist() + enc("1. Step.\nANSWER: 9") + [1]])

    monkeypatch.setattr(serving, "render", lambda tok, prompt, thinking=True: [20, 21])
    runs = thinker.Thinker(_Mod(), _Tok(), n=1)._generate("Q", 1)
    assert adapter_calls == [True]  # force=True works even in legacy mode
    assert runs[0]["tokens"] > len("<think>work")  # includes continuation tokens
    assert gen_kwargs[1]["temperature"] is None and gen_kwargs[1]["top_p"] is None and gen_kwargs[1]["top_k"] is None


def test_b10_agree_temperature_none_and_non_transitive_grouping():
    v = lambda s: thinker.parse_vote(s, False)
    assert thinker.agree(v("100 °C"), v("373.15 K"))
    assert thinker.agree(v("100 °C"), v("212 °F"))
    assert not thinker.agree(v("100 °C"), v("100 K"))
    assert not thinker.agree(v("100 °C"), v("100 °F"))

    # Unitless "20" must NOT transitively bridge "20 mA" and "20 V" into one group
    d = thinker.decide([
        {"text": "<think>a</think>\nANSWER: 20", "capped": False},
        {"text": "<think>b</think>\nANSWER: 20 mA", "capped": False},
        {"text": "<think>c</think>\nANSWER: 20 V", "capped": False},
    ], False)
    assert d["answer_line"] in ("ANSWER: 20 mA", "ANSWER: 20")

    # "NONE" is skipped in fallback_line
    d_none = thinker.decide([
        {"text": "<think>a</think>\nANSWER: NONE", "capped": False},
        {"text": "<think>b</think>\nANSWER: 42", "capped": True},
        {"text": "<think>c</think>\nANSWER: 7", "capped": False},
    ], False)
    assert d_none["fallback_line"] == "ANSWER: 7"


def test_b18_parse_vote_variants_and_bullet_answer():
    assert thinker.answer_value("<think>ok</think>\n- ANSWER: 42") == "42"
    assert thinker.parse_vote("Option B", True) == ("choice", "B")
    assert thinker.parse_vote(r"$-\frac{1}{3}$", False)[1] == pytest.approx(-1 / 3)
    assert thinker.parse_vote(r"x = \boxed{42}", False)[1] == pytest.approx(42.0)
    assert thinker.parse_vote("10 mol per minute", False)[:2] == ("num", pytest.approx(10.0))
    assert thinker.parse_vote("50 µA RMS", False) == ("num", pytest.approx(50.0), "µA")
    assert thinker.parse_vote("Rs. 9,000", False)[1] == pytest.approx(9000.0)
    assert thinker.parse_vote("5 currency units", False)[1] == pytest.approx(5.0)
    assert thinker.parse_vote("20 mA per channel", False) is None
    assert thinker.parse_vote("5 groups of 9", False) is None


# ---------------------------------------------------------------------------
# B4, B5, B6, B7, B8, B9, B15, B16, B17: agent_node.py
# ---------------------------------------------------------------------------

def test_b4_build_prompt_keeps_newest_think_output():
    agent = _make_agent()
    agent.thought_process = "[TOOL RESULT - run_code]: ok\nvalue=1\n" + ("prior line\n" * 35) + "NEWEST_THINK_CONCLUSION = 99"
    prompt = agent._build_prompt(available_tools=[], requirements=[])
    assert "NEWEST_THINK_CONCLUSION = 99" in prompt


def test_b5_decide_parses_fenced_and_dual_json_and_stop_criterion():
    tok_fenced = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: (
        'ACTION: TOOL\nPAYLOAD: ```json\n{"tool_name": "run_code", "args": {"code_string": "print(1)"}}\n```'
    ))
    stop = _ActionPayloadStop(tok_fenced, prompt_len=0, extract_balanced_object=Agent._extract_first_balanced_object, min_new_tokens=0)
    assert stop([[0] * 20], None) is True

    agent1, _ = _fake_decide_agent(
        'ACTION: TOOL\nPAYLOAD: ```json\n{"tool_name": "run_code", "args": {"code_string": "print(1)"}}\n```'
    )
    act1, pay1 = agent1.decide(available_tools=["run_code"], requirements=[])
    assert act1 == "TOOL" and pay1 == {"tool_name": "run_code", "args": {"code_string": "print(1)"}}

    agent2, _ = _fake_decide_agent(
        'ACTION: SPAWN\nPAYLOAD: {"role": "executor", "task": "part A"}\n{"role": "executor", "task": "part B"}',
        role="decomposer",
    )
    act2, pay2 = agent2.decide(available_tools=[], requirements=[])
    assert act2 == "SPAWN" and pay2 == {"role": "executor", "task": "part A"}


def test_b6_b15_think_utf8_eos_fp16_step0_and_fail_seq():
    # Two tokens whose raw bytes form UTF-8 "₹" (E2 82 B9) -> single-token decode would return U+FFFD
    class _SplitUtf8Tok:
        eos_token_id = 99

        def __init__(self):
            self.table = {10: b"\xe2\x82", 11: b"\xb9", 12: b" ok", 99: b"<|im_end|>"}

        def convert_tokens_to_ids(self, tok):
            return {"<|im_end|>": 99, "<|endoftext|>": 98}.get(tok)

        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            return _DummyInputs(input_ids=torch.tensor([[12]], dtype=torch.long))

        def decode(self, ids, skip_special_tokens=True):
            raw = b"".join(self.table.get(int(i), b"") for i in ids if not (skip_special_tokens and int(i) in (98, 99)))
            return raw.decode("utf-8", errors="replace")

    class _StepMod:
        device = "cpu"

        def __init__(self, seq):
            self.seq = iter(seq)

        def __call__(self, input_ids=None, past_key_values=None, use_cache=True):
            tid = next(self.seq, 99)
            logits = torch.full((1, input_ids.shape[1], 100), -50.0, dtype=torch.float16)
            logits[:, -1, tid] = 50.0
            return SimpleNamespace(logits=logits, past_key_values="kv")

    agent = _make_agent()
    agent.tokeniser = _SplitUtf8Tok()
    agent.model = _StepMod([10, 11, 12, 99])
    agent._get_role_cap = lambda: 10
    agent.think(available_tools=[], requirements=[])
    assert "\ufffd" not in agent.thought_process
    assert "₹" in agent.thought_process
    assert agent.KV_Cache is None and agent.last_token_id is None

    # Repeat fail_reason updates _fail_reason_seq so _think_context_update sees it again
    agent.fail_reason = "Wrong answer"
    snap1 = agent._think_context_snapshot()
    agent._think_context_key = snap1
    agent.fail_reason = "Wrong answer"
    snap2 = agent._think_context_snapshot()
    assert snap2 != snap1
    upd, changed = agent._think_context_update(snap2)
    assert "fail_reason" in changed and "Wrong answer" in upd


def test_b7_decide_and_stop_lower_min_new_tokens():
    tok = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "ACTION: REPORT\nPAYLOAD: B.\n\n")
    stop = _ActionPayloadStop(tok, prompt_len=0, extract_balanced_object=Agent._extract_first_balanced_object)
    assert stop.min_new_tokens == 6
    assert stop([[0] * 6], None) is True

    agent, kwargs_list = _fake_decide_agent("ACTION: REPORT\nPAYLOAD: B")
    act, pay = agent.decide(available_tools=[], requirements=[])
    assert act == "REPORT" and pay == "B"
    assert kwargs_list[0]["min_new_tokens"] == 4


def test_b8_decomposer_spawn_done_waits_for_running_and_pending():
    agent = _make_agent(role="decomposer", has_spawned=True)
    agent.child_status_fn = lambda: [
        {"task": "a", "status": "completed"},
        {"task": "b", "status": "running"},
    ]
    assert agent._decomposer_spawn_done is False

    agent.child_status_fn = lambda: [
        {"task": "a", "status": "completed"},
        {"task": "b", "status": "pending"},
    ]
    assert agent._decomposer_spawn_done is False

    agent.child_status_fn = lambda: [
        {"task": "a", "status": "completed"},
        {"task": "b", "status": "completed"},
    ]
    assert agent._decomposer_spawn_done is True


def test_b9_spawn_and_tool_validation_and_circuit_order():
    dec = _make_agent(role="decomposer")
    dec.request_spawn({"subtasks": "not a list"})
    assert "non-empty list" in dec.fail_reason
    dec.request_spawn({"subtasks": []})
    assert "non-empty list" in dec.fail_reason

    dec.request_spawn({"role": "executor", "description": "Compute density"})
    assert dec.fail_reason is None
    assert dec.message.peek() == 1

    # Decomposer cannot call tools and count stays 0
    dec.request_tool({"tool_name": "run_code", "args": {"code_string": "print(1)"}})
    assert "not allowed to call tools" in dec.fail_reason
    assert dec.node.tool_call_count == 0

    ex = _make_agent(role="executor")
    ex.request_tool({"tool_name": 123, "args": "bad"})
    assert ex.node.tool_call_count == 0
    assert "tool_name" in ex.fail_reason

    # Open circuit rejects before touching tool_call_count (B17)
    ex.node.tool_call_count = 3
    ex.recent_tool_errors.extend([True, True, True])
    assert ex.tool_circuit_open is True
    ex.request_tool({"tool_name": "run_code", "args": {"code_string": "print(2)"}})
    assert ex.node.tool_call_count == 3


def test_b16_b17_prompt_stop_payload_anchor_report_and_die():
    # Mid-sentence "payload:" is ignored
    agent_mid, _ = _fake_decide_agent("Consider the payload: value of x is 5.")
    act_mid, _ = agent_mid.decide(available_tools=[], requirements=[])
    assert act_mid == "THINK"

    # Empty "PAYLOAD: " with no ACTION: is not submitted as REPORT
    agent_empty_pay, _ = _fake_decide_agent("PAYLOAD:   ")
    act_ep, _ = agent_empty_pay.decide(available_tools=[], requirements=[])
    assert act_ep == "THINK"

    # Lead-in "1. Fee: Rs. 750\n\n" does not prematurely trigger REPORT blank-line stop
    tok_rs = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "ACTION: REPORT\nPAYLOAD: 1. Fee: Rs. 750\n\n")
    stop_rs = _ActionPayloadStop(tok_rs, prompt_len=0, extract_balanced_object=Agent._extract_first_balanced_object, min_new_tokens=0)
    assert stop_rs([[0] * 20], None) is False

    # Gen-2 decomposer prompt does not advertise 'decomposer' in Available roles
    dec2 = _make_agent(role="decomposer", generation=2)
    p2 = dec2._build_prompt(available_tools=[], requirements=[])
    assert "Available roles: ['executor', 'verifier']." in p2

    # Backtick action opener recognized by _NEXT_ACTION_LINE_RE
    assert len(_NEXT_ACTION_LINE_RE.split("Done.\n`ACTION:` THINK", maxsplit=1)) == 2

    # report() JSON-dumps dict & strips exemplar echo; die() sanitizes event payload
    ex = _make_agent()
    ex.report({"answer": 42})
    ev_rep = ex.message.drain()[0]
    assert json.loads(ev_rep.payload["result"]) == {"answer": 42}

    ex.report(agent_node._EX_WORKED_REPORT + " The actual calculated result is 99.")
    ev_rep2 = ex.message.drain()[0]
    assert ev_rep2.payload["result"] == "The actual calculated result is 99."

    ex.die("ACTION: DIE\nPAYLOAD: Only repeated instructions")
    ev_die1 = ex.message.drain()[0]
    assert "ACTION:" not in ev_die1.payload["result"]
    assert "reason withheld" in ev_die1.payload["result"]

    ex.die("Missing sensor data.\nYour only allowed action is DIE.")
    ev_die2 = ex.message.drain()[0]
    assert "Your only allowed action is DIE" not in ev_die2.payload["result"]
    assert "Missing sensor data." in ev_die2.payload["result"]
