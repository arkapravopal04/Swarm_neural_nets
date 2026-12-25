"""Prompt builder, verdict parser, and verifiable reward for Judge GRPO.

Uses Judge.V2_CRITERIA, fence escaping, PATCH 81 typed_literal_note, and the
v2 critique instructions, with Qwen3 thinking ON (<think>...</think> before
REASONING + VERDICT) rather than the legacy thinking-OFF REASONING: prefill.
Note: Judge.deep_critique() must be switched to this same thinking-ON prompt
(no REASONING: prefill) when wiring the trained Judge LoRA into the hive.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from judge import Judge, typed_literal_note  # noqa: E402


_VERDICT_LINE_RE = re.compile(
    r"(?:^|\n)[\s*#>\-_`]*verdict[*_`]*\s*:[\s*'\"_`\[\(*]*(accept(?:ed)?|reject(?:ed)?)\b",
    re.IGNORECASE,
)
_VERDICT_INLINE_RE = re.compile(
    r"\bverdict[*_`]*\s*:[\s*'\"_`\[\(*]*(accept(?:ed)?|reject(?:ed)?)\b",
    re.IGNORECASE,
)


def _esc_fence(val) -> str:
    """Match Judge.deep_critique() fence escaping so outputs cannot spoof delimiters."""
    text = "" if val is None else str(val)
    return re.sub(r"===\s*((?:BEGIN|END)\s+OUTPUT)", r"= = = \1", text, flags=re.IGNORECASE)


def build_judge_prompt(
    problem: str,
    candidate: str,
    tool_code: str = None,
    tool_output: str = None,
    code_note: str = None,
    include_literal_note: bool = True,
    project_goal: str = None,
) -> str:
    """Build the v2 thinking-ON judge prompt aligned with Judge.V2_CRITERIA."""
    safe_task = str(problem or "").strip()
    safe_goal = str(project_goal or "").strip()
    safe_output = _esc_fence(candidate).strip()
    safe_tool_out = _esc_fence(tool_output).strip() if tool_output is not None and str(tool_output).strip() else ""
    safe_tool_code = _esc_fence(tool_code).strip() if tool_code is not None and str(tool_code).strip() else ""

    notes = []
    if code_note:
        notes.append(str(code_note).strip())
    if include_literal_note and safe_tool_code and safe_tool_out:
        lit = typed_literal_note(safe_output, safe_tool_code, safe_tool_out, safe_task)
        if lit:
            notes.append(lit)
    combined_note = "; ".join(n for n in notes if n)

    return (
        "You are the judge for an AI agent colony. You will be shown a "
        "subtask and the OUTPUT an agent produced for it, then critique "
        "that output -- and only that output.\n\n"
        + Judge.V2_CRITERIA
        + ("- given the PROJECT GOAL below, is this subtask's output "
           "plausibly a piece of that project? A subtask is meant to be "
           "much narrower than the goal, so narrowness alone is fine -- "
           "flag it only if the output belongs to a different problem "
           "than the one the goal describes.\n" if safe_goal else "")
        + "\n"
        + (f"PROJECT GOAL (context for the question above -- the agent "
           f"was NOT asked to do all of this): {safe_goal}\n\n"
           if safe_goal else "")
        + f"SUBTASK: {safe_task}\n\n"
        + (f"CODE THE AGENT RAN PRINTED: {safe_tool_out} (computed; inputs not "
           "checked)\n\n" if safe_tool_out else "")
        + ("THAT CODE:\n" + safe_tool_code + "\nCheck the code's inputs against "
           "the figures the request gives. Reject if one is entered wrongly (for "
           "example 3 where the request says 3/5) or the code computes a different "
           "quantity than the subtask asks for.\n\n"
           if safe_tool_out and safe_tool_code else "")
        + "=== BEGIN OUTPUT (verbatim, produced by the agent being judged) ===\n"
        f"{safe_output}\n"
        "=== END OUTPUT ===\n\n"
        "The OUTPUT block above is already finished. Do not continue, "
        "extend, or add to it -- everything you write from here on is "
        "your own critique, not a continuation of the agent's answer.\n"
        + (f"A code check found: {combined_note.rstrip('.')}.\n" if combined_note else "")
        + "First write a brief REASONING (2-4 sentences) checking: (1) every figure and "
        "arithmetic step against the request, (2) whether any choice or conclusion "
        "matches that comparison, and (3) whether every part of the subtask is answered. "
        "If rejecting, state the error in the first sentence.\n"
        "Then end on a new line with exactly one verdict: 'VERDICT: accept' or "
        "'VERDICT: reject'."
    )


def prompt_opens_think(prompt_text: str) -> bool:
    """True when a rendered chat prompt already opened <think> without closing it."""
    s = str(prompt_text or "")
    return "<think>" in s and "</think>" not in s.rsplit("<think>", 1)[1]


def normalize_think_completion(raw_text: str, prompt_opened_think: bool = False) -> str:
    """Re-attach an opening <think> tag when the prompt opened it before generation."""
    s = str(raw_text or "")
    if prompt_opened_think and "<think>" not in s:
        return "<think>\n" + s
    return s


def parse_verdict(raw_text: str, *, prompt_opened_think: bool = False):
    """Extract (verdict_or_None, think_text, visible_text, think_closed).

    verdict_or_None is 'accept', 'reject', or None if no explicit VERDICT:
    marker was emitted in the visible text.
    """
    text = normalize_think_completion(raw_text, prompt_opened_think=prompt_opened_think)
    for sp in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(sp, "")

    if "</think>" in text:
        think_part, visible = text.rsplit("</think>", 1)
        think_text = think_part.replace("<think>", "").strip()
        think_closed = True
    elif "<think>" in text:
        think_text = text.replace("<think>", "").strip()
        visible = ""
        think_closed = False
    else:
        think_text = ""
        visible = text.strip()
        think_closed = True

    visible = visible.strip()
    matches = list(_VERDICT_LINE_RE.finditer(visible))
    if not matches:
        matches = list(_VERDICT_INLINE_RE.finditer(visible))
    if not matches:
        return None, think_text, visible, think_closed

    tok = matches[-1].group(1).lower()
    verdict = "accept" if tok.startswith("accept") else "reject"
    return verdict, think_text, visible, think_closed


def compute_reward(
    raw_text: str,
    label: str,
    capped: bool = False,
    r_correct: float = 1.0,
    r_false_negative: float = -0.5,
    r_false_alarm: float = -0.7,
    r_no_verdict: float = -0.8,
    cap_penalty: float = -0.2,
    prompt_opened_think: bool = False,
):
    """Verifiable binary reward for one judge rollout.

    label must be 'accept' or 'reject'.
    Slightly steeper penalty on false alarms (-0.7 vs -0.5) discourages the
    degenerate 'reject everything' policy while still strongly rewarding
    catching real errors. Preserved during GRPO via unnormalized mean-centered
    (Dr. GRPO) advantages.
    """
    gold = str(label or "").strip().lower()
    if gold not in ("accept", "reject"):
        raise ValueError(f"label must be 'accept' or 'reject', got {label!r}")

    verdict, think_text, visible, think_closed = parse_verdict(
        raw_text, prompt_opened_think=prompt_opened_think
    )
    if verdict is None:
        base = r_no_verdict
        outcome = "no_verdict"
    elif verdict == gold:
        base = r_correct
        outcome = "correct"
    elif gold == "accept":
        base = r_false_alarm
        outcome = "false_alarm"
    else:
        base = r_false_negative
        outcome = "false_negative"

    penalty = cap_penalty if (capped or not think_closed) else 0.0
    reward = round(base + penalty, 4)
    return reward, {
        "verdict": verdict,
        "gold": gold,
        "outcome": outcome,
        "think_closed": think_closed,
        "capped": bool(capped),
        "think_chars": len(think_text),
        "visible_chars": len(visible),
    }
