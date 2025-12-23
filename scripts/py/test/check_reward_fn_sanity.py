"""
Sanity-check reward parsing/scoring for the structured output contract:

<analysis>...</analysis>
<final>ANSWER</final>

This is a runnable script (not a pytest test). It does not require torch/transformers.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

from sft_rl_circuits.training import OutputTagParser
from sft_rl_circuits.training.rewards import (
    RewardWeights,
    make_trl_grpo_reward_fn,
    score_answer_output,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check reward_fn on fixed cases.")
    parser.add_argument(
        "--format-bonus",
        type=float,
        default=0.0,
        help="Reward weight for semantically valid outputs (in addition to correctness).",
    )
    return parser.parse_args()


def _wrap(answer_text: str, analysis_text: str = "N/A") -> str:
    return f"<analysis>\n{analysis_text}\n</analysis>\n<final>\n{answer_text}\n</final>\n"


def _print_case(name: str, raw_output: str, metadata: Dict[str, object], weights: RewardWeights):
    result = score_answer_output(raw_output, metadata, parser=OutputTagParser(), weights=weights)
    print(
        f"[{name}] reward={result.reward:.3f} correct={result.correct} valid={result.format_valid}"
    )
    print(f"  parsed_ok={result.parsed_ok} parsed_answer={result.parsed_answer!r}")
    print(f"  expected={metadata.get('answer')!r} response_type={metadata.get('response_type')!r}")


def main() -> int:
    args = parse_args()
    weights = RewardWeights(correct=1.0, format_valid=float(args.format_bonus))

    print("=== score_answer_output cases ===")
    cases: List[Tuple[str, str, Dict[str, object]]] = [
        ("numeric_correct", _wrap("7"), {"answer": 7, "response_type": "numeric"}),
        ("numeric_wrong_but_valid", _wrap("6"), {"answer": 7, "response_type": "numeric"}),
        ("numeric_invalid_word", _wrap("BIG"), {"answer": 7, "response_type": "numeric"}),
        # Common failure mode we want to *stay invalid* under the strict contract:
        ("numeric_punctuation_invalid", _wrap("7."), {"answer": 7, "response_type": "numeric"}),
        (
            "classification_correct",
            _wrap("BIG"),
            {
                "answer": "BIG",
                "response_type": "classification",
                "classification_labels": ["BIG", "SMALL"],
            },
        ),
        (
            "classification_wrong_but_valid",
            _wrap("SMALL"),
            {
                "answer": "BIG",
                "response_type": "classification",
                "classification_labels": ["BIG", "SMALL"],
            },
        ),
        (
            "classification_invalid_label",
            _wrap("MAYBE"),
            {
                "answer": "BIG",
                "response_type": "classification",
                "classification_labels": ["BIG", "SMALL"],
            },
        ),
        (
            "missing_analysis_tag_invalid",
            "<final>\n7\n</final>\n",
            {"answer": 7, "response_type": "numeric"},
        ),
        (
            "missing_final_tag_invalid",
            "<analysis>\nN/A\n</analysis>\n",
            {"answer": 7, "response_type": "numeric"},
        ),
        (
            "multi_line_final_invalid",
            "<analysis>\nN/A\n</analysis>\n<final>\n7\nbecause...\n</final>\n",
            {"answer": 7, "response_type": "numeric"},
        ),
    ]

    for name, raw, meta in cases:
        _print_case(name, raw, meta, weights)

    print("\n=== make_trl_grpo_reward_fn adapter cases ===")
    reward_fn = make_trl_grpo_reward_fn(
        weights=weights, parser=OutputTagParser(), include_prompt_in_output=True
    )
    prompt = "Rule: x\nCards:\n...\n\nAnswer:\n"
    rewards = reward_fn(
        prompts=[prompt, prompt],
        completions=[_wrap("7"), _wrap("BIG")],
        answer=[7, "BIG"],
        response_type=["numeric", "classification"],
        classification_labels=[None, ["BIG", "SMALL"]],
    )
    print(f"rewards={rewards}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
