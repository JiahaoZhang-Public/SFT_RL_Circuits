"""
Train SFT on the rule-based scoring task with GPT-2 and log to Weights & Biases.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import wandb

from sft_rl_circuits.config import SFTConfig, TaskConfig, build_datasets
from sft_rl_circuits.training import GenerationConfig
from sft_rl_circuits.training.sft_trainer import run_sft


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT training for the scoring task.")
    parser.add_argument(
        "--output-dir", default="outputs/sft", help="Directory for checkpoints and logs."
    )
    parser.add_argument(
        "--model-name", default="openai-community/gpt2", help="HF model name or local path."
    )
    parser.add_argument("--project", default="sft-rl-circuits", help="wandb project name.")
    parser.add_argument("--run-name", default=None, help="wandb run name.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max training steps.")
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Per-device train/eval batch size."
    )
    parser.add_argument("--max-seq-length", type=int, default=256, help="Max sequence length.")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument(
        "--mask-prompt-loss", action="store_true", default=True, help="Mask prompt tokens in loss."
    )
    parser.add_argument("--no-mask-prompt-loss", dest="mask_prompt_loss", action="store_false")
    parser.add_argument("--seed", type=int, default=0, help="Dataset seed.")
    parser.add_argument(
        "--include-ood",
        action="store_true",
        default=True,
        help="Include OOD splits to evaluate, this will not be used for training.",
    )
    parser.add_argument("--no-ood", dest="include_ood", action="store_false")
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=500,
        help="Run evaluation every N training steps (also triggers output dumping).",
    )

    # Evaluation (generation-based) knobs + output saving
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
        default=8,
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
    return parser.parse_args()


def save_configs(output_dir: str, task_cfg: TaskConfig, sft_cfg: SFTConfig) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "task_config.json"), "w") as f:
        json.dump(asdict(task_cfg), f, indent=2)
    with open(os.path.join(output_dir, "sft_config.json"), "w") as f:
        json.dump(asdict(sft_cfg), f, indent=2)


def main() -> None:
    args = parse_args()
    task_cfg = TaskConfig()
    task_cfg.rules.include_ood = args.include_ood
    task_cfg.dataset.seed = args.seed

    bundle = build_datasets(task_cfg)

    sft_cfg = SFTConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        eval_steps=args.eval_steps,
        run_name=args.run_name,
        report_to=("wandb",),
        mask_prompt_loss=args.mask_prompt_loss,
    )
    sft_cfg.eval_config.device = args.eval_device
    sft_cfg.eval_config.batch_size = args.eval_batch_size
    sft_cfg.eval_config.max_examples_per_split = (
        None if args.eval_max_examples <= 0 else args.eval_max_examples
    )
    sft_cfg.eval_config.splits_to_eval = tuple(args.eval_split) if args.eval_split else None
    sft_cfg.eval_config.generation = GenerationConfig(
        max_new_tokens=args.eval_max_new_tokens,
        do_sample=args.eval_do_sample,
        temperature=args.eval_temperature,
        top_k=args.eval_top_k,
        top_p=args.eval_top_p,
        stop_tokens=args.eval_stop_token if args.eval_stop_token else None,
    )
    sft_cfg.eval_config.save_outputs = args.save_eval_outputs
    sft_cfg.eval_config.save_outputs_dir = args.eval_save_dir

    save_configs(args.output_dir, task_cfg, sft_cfg)

    wandb.init(
        project=args.project,
        name=args.run_name,
        config={"task": asdict(task_cfg), "sft": asdict(sft_cfg)},
    )

    trainer = run_sft(cfg=sft_cfg, bundle=bundle)
    wandb.log({"global_step": trainer.state.global_step})
    wandb.finish()


if __name__ == "__main__":
    main()
