"""
latent_data.py - Data loading and formatting for Coconut latent reasoning models.
"""

import json
import random
from typing import Any

FINISH = "\n\nFinish with a last line ANSWER: followed by only the final value with its unit, or only the option letter."


def parse_gsm8k_answer(raw_answer: str) -> tuple[list[str], str]:
    """Parse GSM8K answer containing reasoning steps and a final answer separated by '####'.

    Returns:
        (steps, final_answer)
    """
    parts = raw_answer.split("####")
    if len(parts) == 2:
        reasoning = parts[0]
        final_answer = parts[1].strip()
    else:
        reasoning = raw_answer
        final_answer = ""

    steps = [l.strip() for l in reasoning.splitlines() if l.strip()]
    return steps, final_answer


def load_gsm8k(
    split: str = "train",
    max_samples: int | None = 1200,
    min_steps: int = 2,
    max_steps: int = 6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load and filter GSM8K dataset using datasets library lazily."""
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split=split)
    examples = []

    for i, row in enumerate(dataset):
        steps, final_ans = parse_gsm8k_answer(row["answer"])
        if min_steps <= len(steps) <= max_steps and final_ans:
            examples.append(
                {
                    "id": f"gsm8k_{split}_{i}",
                    "question": row["question"].strip(),
                    "steps": steps,
                    "answer": final_ans,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(examples)
    if max_samples is not None and len(examples) > max_samples:
        examples = examples[:max_samples]

    return examples


def load_gsm8k_splits(
    n_train: int | None = None,
    n_val: int = 200,
    min_steps: int = 2,
    max_steps: int = 6,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load disjoint GSM8K train and test splits deterministically."""
    train_examples = load_gsm8k(
        split="train",
        max_samples=n_train,
        min_steps=min_steps,
        max_steps=max_steps,
        seed=seed,
    )
    val_examples = load_gsm8k(
        split="test",
        max_samples=n_val,
        min_steps=min_steps,
        max_steps=max_steps,
        seed=seed,
    )
    return train_examples, val_examples


def load_gsm8k_3way_splits(
    n_train: int | None = 4000,
    n_dev: int = 200,
    n_test: int = 200,
    min_steps: int = 2,
    max_steps: int = 6,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly disjoint (train, dev, test) GSM8K splits.

    - `dev` is carved from GSM8K `train` strictly for checkpoint & arm selection.
    - `train` is the remaining disjoint subset of GSM8K `train`.
    - `test` is carved strictly from GSM8K `test` and NEVER used for selection.
    """
    full_train = load_gsm8k(
        split="train",
        max_samples=None,
        min_steps=min_steps,
        max_steps=max_steps,
        seed=seed,
    )
    if n_dev >= len(full_train):
        raise ValueError(f"n_dev={n_dev} >= available filtered GSM8K train ({len(full_train)})")
    dev_examples = full_train[:n_dev]
    rem_train = full_train[n_dev:]
    train_examples = rem_train[:n_train] if (n_train is not None and len(rem_train) > n_train) else rem_train
    test_examples = load_gsm8k(
        split="test",
        max_samples=n_test,
        min_steps=min_steps,
        max_steps=max_steps,
        seed=seed,
    )
    return train_examples, dev_examples, test_examples


def load_jsonl_examples(path: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Load examples from a JSONL file."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                examples.append(ex)
    if max_samples is not None and len(examples) > max_samples:
        examples = examples[:max_samples]
    return examples


def _step_c_latent(step_text: str, base_c: int) -> int:
    """Variable latent slots per replaced step, scaling lightly with step complexity."""
    ops = sum(step_text.count(ch) for ch in ("=", "+", "-", "*", "/"))
    bonus = (len(step_text) // 80) + max(0, ops - 1) // 2
    return max(2, min(max(base_c * 2, 8), int(base_c) + bonus))


def format_stage_example(
    ex: dict[str, Any],
    stage: int,
    c_latent: int = 4,
    *,
    direct_no_cot: bool = False,
    variable_c: bool = False,
    final_all_latent: bool = False,
    fixed_n_latent: int | None = None,
) -> dict[str, Any]:
    """Format an example for a specific Coconut curriculum stage (or direct No-CoT).

    Preserves `target == target_reasoning + target_format + target_answer` and
    `target_answer == target_answer_value + target_stop + target_trailing` so
    trainers can mask formatting & trailing newline tokens while isolating
    pure answer-value loss (`loss_answer`) from stop token `<|im_end|>`.

    When `final_all_latent=True` (Coconut's final stage), ALL remaining text
    reasoning steps are removed (even for 5-6 step items) and `n_latent` is
    fixed to `fixed_n_latent` (default `max(1, stage) * c_latent`) so training
    and evaluation use the exact same latent count on every item.
    """
    prefix = f"<|im_start|>user\n{ex['question']}{FINISH}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    target_format = "\n</think>\n\nANSWER: "
    target_answer_value = f"{ex['answer']}"
    target_stop = "<|im_end|>"
    target_trailing = "\n"
    target_answer = target_answer_value + target_stop + target_trailing

    if direct_no_cot:
        target_reasoning = ""
        n_latent = 0
        c_per_step: list[int] = []
        eff_stage = 0
        eff_c = 0
    elif final_all_latent:
        eff_stage = int(stage)
        eff_c = int(c_latent)
        n_latent = int(fixed_n_latent) if fixed_n_latent is not None else max(1, eff_stage) * eff_c
        c_per_step = [n_latent]
        target_reasoning = ""
    else:
        eff_stage = int(stage)
        eff_c = int(c_latent)
        n_replace = min(max(0, eff_stage), len(ex["steps"]))
        replaced_steps = ex["steps"][:n_replace]
        rem_steps = ex["steps"][n_replace:]
        if variable_c and replaced_steps:
            c_per_step = [_step_c_latent(st, eff_c) for st in replaced_steps]
            n_latent = sum(c_per_step)
        else:
            c_per_step = [eff_c] * n_replace
            n_latent = n_replace * eff_c
        target_reasoning = "\n".join(rem_steps) if rem_steps else ""

    target = target_reasoning + target_format + target_answer

    return {
        "id": ex["id"],
        "stage": eff_stage,
        "c_latent": eff_c,
        "c_per_step": c_per_step,
        "n_latent": n_latent,
        "prefix": prefix,
        "target_reasoning": target_reasoning,
        "target_format": target_format,
        "target_answer_value": target_answer_value,
        "target_stop": target_stop,
        "target_trailing": target_trailing,
        "target_answer": target_answer,
        "target": target,
        "answer": ex["answer"],
        "direct_no_cot": bool(direct_no_cot),
        "final_all_latent": bool(final_all_latent),
    }


def make_synthetic_examples(n: int = 8) -> list[dict[str, Any]]:
    """Generate tiny deterministic math word-problem examples for offline smoke tests."""
    examples = []
    for i in range(n):
        val1 = (i + 1) * 2
        val2 = (i + 1) * 3
        ans = val1 + val2
        steps = [
            f"First, we take the initial value {val1}.",
            f"Next, we add {val2}.",
            f"The sum is {val1} + {val2} = {ans}.",
        ]
        examples.append(
            {
                "id": f"synthetic_{i}",
                "question": f"What is {val1} plus {val2}?",
                "steps": steps,
                "answer": str(ans),
            }
        )
    return examples


if __name__ == "__main__":
    # Smoke test
    sample_raw = "Alice has 5 apples.\nShe eats 2.\n#### 3"
    steps, final_ans = parse_gsm8k_answer(sample_raw)
    assert steps == ["Alice has 5 apples.", "She eats 2."]
    assert final_ans == "3"

    synth = make_synthetic_examples(n=4)
    assert len(synth) == 4
    assert synth[0]["answer"] == "5"

    ex = synth[0]
    for stage in range(5):
        formatted = format_stage_example(ex, stage=stage, c_latent=4)
        n_replace = min(stage, len(ex["steps"]))
        expected_n_latent = n_replace * 4
        assert formatted["n_latent"] == expected_n_latent
        assert formatted["stage"] == stage
        assert formatted["id"] == ex["id"]
        assert formatted["target"] == (
            formatted["target_reasoning"]
            + formatted["target_format"]
            + formatted["target_answer"]
        )
        assert formatted["target_answer"] == (
            formatted["target_answer_value"]
            + formatted["target_stop"]
            + formatted["target_trailing"]
        )

    # Test final_all_latent fixes n_latent across 2-step and 6-step items
    ex_short = dict(ex, steps=["One.", "Two."])
    ex_long = dict(ex, steps=["1.", "2.", "3.", "4.", "5.", "6."])
    f_short = format_stage_example(ex_short, stage=4, c_latent=4, final_all_latent=True, fixed_n_latent=16)
    f_long = format_stage_example(ex_long, stage=4, c_latent=4, final_all_latent=True, fixed_n_latent=16)
    assert f_short["n_latent"] == 16 and f_short["target_reasoning"] == ""
    assert f_long["n_latent"] == 16 and f_long["target_reasoning"] == ""

    direct = format_stage_example(ex, stage=4, c_latent=4, direct_no_cot=True)
    assert direct["n_latent"] == 0 and direct["target_reasoning"] == ""

    var = format_stage_example(ex, stage=3, c_latent=4, variable_c=True)
    assert len(var["c_per_step"]) == 3 and var["n_latent"] == sum(var["c_per_step"]) > 0

    print("PASS latent_data smoke")
