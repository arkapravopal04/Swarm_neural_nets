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
    max_samples: int = 1200,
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


def format_stage_example(ex: dict[str, Any], stage: int, c_latent: int = 4) -> dict[str, Any]:
    """Format an example for a specific Coconut curriculum stage."""
    n_replace = min(stage, len(ex["steps"]))
    n_latent = n_replace * c_latent
    rem_steps = ex["steps"][n_replace:]

    prefix = f"<|im_start|>user\n{ex['question']}{FINISH}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    if rem_steps:
        target = "\n".join(rem_steps) + f"\n</think>\n\nANSWER: {ex['answer']}<|im_end|>\n"
    else:
        target = f"\n</think>\n\nANSWER: {ex['answer']}<|im_end|>\n"

    return {
        "id": ex["id"],
        "stage": stage,
        "n_latent": n_latent,
        "prefix": prefix,
        "target": target,
        "answer": ex["answer"],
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
    # 1. Test parse_gsm8k_answer
    sample_raw = "Alice has 5 apples.\nShe eats 2.\n#### 3"
    steps, final_ans = parse_gsm8k_answer(sample_raw)
    assert steps == ["Alice has 5 apples.", "She eats 2."]
    assert final_ans == "3"

    # 2. Test make_synthetic_examples
    synth = make_synthetic_examples(n=4)
    assert len(synth) == 4
    assert synth[0]["answer"] == "5"  # 2 + 3 = 5

    # 3. Test format_stage_example across stages 0 to 4
    ex = synth[0]
    for stage in range(5):
        formatted = format_stage_example(ex, stage=stage, c_latent=4)
        n_replace = min(stage, len(ex["steps"]))
        expected_n_latent = n_replace * 4
        assert formatted["n_latent"] == expected_n_latent
        assert formatted["stage"] == stage
        assert formatted["id"] == ex["id"]

    print("PASS latent_data smoke")
