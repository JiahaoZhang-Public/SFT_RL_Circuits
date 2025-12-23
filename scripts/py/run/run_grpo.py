"""
Run GRPO RL training on the in-distribution (ID) card-game task using TRL.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from sft_rl_circuits.config import GRPOConfig, TaskConfig, build_datasets
from sft_rl_circuits.training import EvalConfig, GenerationConfig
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
        "--beta", type=float, default=0.01, help="KL coefficient vs reference policy."
    )

    # Training knobs
    parser.add_argument("--max-steps", type=int, default=10_000, help="Total GRPO steps.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device prompts per step.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=5e-6, help="Learning rate.")
    parser.add_argument("--eval-steps", type=int, default=500, help="Evaluate every N steps.")

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max new tokens to generate per completion (HF generate-style).",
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

    # Evaluation (generation-based) knobs + output saving (used by the periodic eval callback)
    parser.add_argument("--eval-device", default="auto", help="Eval device (cpu/cuda/mps/auto).")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="Eval batch size.")
    parser.add_argument(
        "--eval-max-examples",
        type=int,
        default=0,
        help="Max examples per split for eval (0 = no cap).",
    )
    parser.add_argument(
        "--eval-split",
        action="append",
        default=["id_test"],
        help="Split to evaluate (repeatable), e.g. id_test, ood_new_colors.",
    )
    parser.add_argument(
        "--eval-max-new-tokens",
        type=int,
        default=128,
        help="Generation length for eval (HF generate-style).",
    )
    parser.add_argument("--eval-do-sample", action="store_true", default=False)
    parser.add_argument("--eval-temperature", type=float, default=1.0)
    parser.add_argument("--eval-top-p", type=float, default=None)
    parser.add_argument("--eval-top-k", type=int, default=None)
    parser.add_argument(
        "--eval-stop-token",
        action="append",
        default=[],
        help="Stop token string for eval (repeatable).",
    )
    parser.add_argument(
        "--save-eval-outputs",
        action="store_true",
        default=True,
        help="Save per-example outputs for each eval.",
    )
    parser.add_argument("--no-save-eval-outputs", dest="save_eval_outputs", action="store_false")
    parser.add_argument(
        "--eval-save-dir",
        default=None,
        help="Directory to write eval outputs (defaults to <output-dir>/eval).",
    )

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
        eval_steps=args.eval_steps,
        stop_tokens=tuple(args.stop_token) if args.stop_token else (),
    )
    grpo_cfg.generation_config.max_new_tokens = args.max_new_tokens
    grpo_cfg.generation_config.do_sample = args.do_sample
    grpo_cfg.generation_config.temperature = args.temperature
    grpo_cfg.generation_config.top_p = args.top_p
    grpo_cfg.generation_config.top_k = args.top_k

    grpo_cfg.eval_config = EvalConfig(
        device=args.eval_device,
        batch_size=args.eval_batch_size,
        max_examples_per_split=None if args.eval_max_examples <= 0 else args.eval_max_examples,
        splits_to_eval=tuple(args.eval_split) if args.eval_split else None,
        generation=GenerationConfig(
            max_new_tokens=args.eval_max_new_tokens,
            do_sample=args.eval_do_sample,
            temperature=args.eval_temperature,
            top_k=args.eval_top_k,
            top_p=args.eval_top_p,
            stop_tokens=args.eval_stop_token if args.eval_stop_token else None,
        ),
        save_outputs=args.save_eval_outputs,
        save_outputs_dir=args.eval_save_dir,
    )

    save_configs(args.output_dir, task_cfg, grpo_cfg)

    reward_weights = RewardWeights(correct=1.0, format_valid=args.format_bonus)
    trainer = run_grpo(cfg=grpo_cfg, bundle=bundle, reward_weights=reward_weights)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
