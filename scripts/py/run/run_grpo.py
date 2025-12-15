"""
Run GRPO RL training on the in-distribution (ID) card-game task using TRL.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from sft_rl_circuits.config import GRPOConfig, TaskConfig, build_datasets
from sft_rl_circuits.training.grpo_trainer import run_grpo
from sft_rl_circuits.training.rewards import RewardWeights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO RL training for the scoring task (ID only).")
    parser.add_argument(
        "--output-dir", default="outputs/grpo", help="Directory for checkpoints and logs."
    )
    parser.add_argument(
        "--policy-model",
        default="openai-community/gpt2",
        help="HF model name or local path for the policy initialization (typically an SFT checkpoint).",
    )
    parser.add_argument(
        "--ref-model",
        default=None,
        help="Reference model name/path (optional). If unset, defaults to policy model. "
        "Note: current wrapper requires ref==policy or None.",
    )

    # GRPO knobs
    parser.add_argument(
        "--group-size", type=int, default=8, help="Number of completions per prompt (K)."
    )
    parser.add_argument(
        "--beta", type=float, default=0.1, help="KL coefficient vs reference policy."
    )

    # Training knobs
    parser.add_argument("--max-steps", type=int, default=10_000, help="Total GRPO steps.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device prompts per step.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=5e-6, help="Learning rate.")

    # Prompt/completion lengths + generation
    parser.add_argument(
        "--max-prompt-tokens", type=int, default=256, help="Max prompt tokens for generation."
    )
    parser.add_argument(
        "--max-completion-tokens", type=int, default=8, help="Max completion tokens to generate."
    )
    parser.add_argument(
        "--stop-token",
        action="append",
        default=[],
        help="Stop token string (can be passed multiple times).",
    )
    parser.add_argument(
        "--do-sample", action="store_true", default=True, help="Use sampling generation."
    )
    parser.add_argument("--no-sample", dest="do_sample", action="store_false")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus sampling.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling.")

    # Dataset sizes (ID only)
    parser.add_argument(
        "--train-size", type=int, default=10_000, help="Number of ID train prompts."
    )
    parser.add_argument(
        "--id-test-size", type=int, default=512, help="Number of ID test examples for eval."
    )
    parser.add_argument("--seed", type=int, default=0, help="Dataset seed.")

    # Reward shaping
    parser.add_argument(
        "--format-bonus",
        type=float,
        default=0.0,
        help="Optional reward bonus for semantically valid outputs.",
    )
    return parser.parse_args()


def save_configs(output_dir: str, task_cfg: TaskConfig, grpo_cfg: GRPOConfig) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "task_config.json"), "w") as f:
        json.dump(asdict(task_cfg), f, indent=2)
    with open(os.path.join(output_dir, "grpo_config.json"), "w") as f:
        json.dump(asdict(grpo_cfg), f, indent=2)


def main() -> None:
    args = parse_args()

    # Build ID-only dataset bundle.
    task_cfg = TaskConfig()
    task_cfg.rules.include_ood = False
    task_cfg.dataset.seed = args.seed
    task_cfg.dataset.train_size = args.train_size
    task_cfg.dataset.val_size = 0
    task_cfg.dataset.id_test_size = args.id_test_size
    task_cfg.dataset.ood_test_size = 0
    bundle = build_datasets(task_cfg)

    grpo_cfg = GRPOConfig(
        policy_model_name_or_path=args.policy_model,
        ref_model_name_or_path=args.ref_model,
        output_dir=args.output_dir,
        group_size=args.group_size,
        beta=args.beta,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        max_prompt_tokens=args.max_prompt_tokens,
        max_completion_tokens=args.max_completion_tokens,
        stop_tokens=tuple(args.stop_token) if args.stop_token else (),
    )
    grpo_cfg.generation_config.do_sample = args.do_sample
    grpo_cfg.generation_config.temperature = args.temperature
    grpo_cfg.generation_config.top_p = args.top_p
    grpo_cfg.generation_config.top_k = args.top_k

    save_configs(args.output_dir, task_cfg, grpo_cfg)

    reward_weights = RewardWeights(correct=1.0, format_valid=args.format_bonus)
    trainer = run_grpo(cfg=grpo_cfg, bundle=bundle, reward_weights=reward_weights)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
