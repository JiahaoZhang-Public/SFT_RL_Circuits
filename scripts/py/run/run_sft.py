"""
Train SFT on the rule-based scoring task with GPT-2 and log to Weights & Biases.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import wandb

from sft_rl_circuits.config import SFTConfig, TaskConfig, build_id_only_bundle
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
    )  # 8->3GB, 64->9GB, 256->24GB
    parser.add_argument("--max-seq-length", type=int, default=256, help="Max sequence length.")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument(
        "--mask-prompt-loss", action="store_true", default=True, help="Mask prompt tokens in loss."
    )
    parser.add_argument("--no-mask-prompt-loss", dest="mask_prompt_loss", action="store_false")
    parser.add_argument("--seed", type=int, default=0, help="Dataset seed.")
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
    task_cfg.dataset.seed = args.seed

    # ID-only bundle for training/validation
    bundle = build_id_only_bundle(seed=args.seed)

    sft_cfg = SFTConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        run_name=args.run_name,
        report_to=("wandb",),
        mask_prompt_loss=args.mask_prompt_loss,
    )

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
