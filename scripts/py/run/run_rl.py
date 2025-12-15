"""
Run RL (PPO) fine-tuning starting from an SFT checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import wandb

from sft_rl_circuits.config import RLConfig, TaskConfig, build_id_only_bundle
from sft_rl_circuits.training.rl_trainer import run_rl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL (PPO) training for the scoring task.")
    parser.add_argument(
        "--sft-dir", required=True, help="Path to the SFT checkpoint to initialize from."
    )
    parser.add_argument(
        "--model-name", default="openai-community/gpt2", help="HF model name (fallback)."
    )
    parser.add_argument(
        "--output-dir", default="outputs/rl", help="Directory for RL checkpoints/logs."
    )
    parser.add_argument("--project", default="sft-rl-circuits", help="wandb project name.")
    parser.add_argument("--run-name", default=None, help="wandb run name.")
    parser.add_argument(
        "--total-steps", type=int, default=1000, help="Total PPO steps (by samples)."
    )
    parser.add_argument("--rollout-batch-size", type=int, default=8, help="Batch size per rollout.")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per update.")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Discount factor.")
    parser.add_argument("--lam", type=float, default=0.95, help="GAE lambda.")
    parser.add_argument("--eval-every", type=int, default=100, help="Eval cadence in samples.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling and PPO.")
    return parser.parse_args()


def save_configs(output_dir: str, id_task_cfg: TaskConfig, rl_cfg: RLConfig) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "task_config_id.json"), "w") as f:
        json.dump(asdict(id_task_cfg), f, indent=2)
    with open(os.path.join(output_dir, "rl_config.json"), "w") as f:
        json.dump(asdict(rl_cfg), f, indent=2)


def main() -> None:
    args = parse_args()

    id_task_cfg = TaskConfig()
    id_task_cfg.rules.include_ood = False
    id_task_cfg.dataset.seed = args.seed

    rl_cfg = RLConfig(
        sft_checkpoint_dir=args.sft_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        total_steps=args.total_steps,
        rollout_batch_size=args.rollout_batch_size,
        ppo_epochs=args.ppo_epochs,
        learning_rate=args.learning_rate,
        clip_range=args.clip_range,
        gamma=args.gamma,
        lam=args.lam,
        eval_every=args.eval_every,
        wandb_project=args.project,
        run_name=args.run_name,
        seed=args.seed,
        report_to=("wandb",),
    )

    wandb.init(
        project=args.project,
        name=args.run_name,
        config={"rl": asdict(rl_cfg), "id_task": asdict(id_task_cfg)},
    )

    save_configs(args.output_dir, id_task_cfg, rl_cfg)

    # ID-only bundle to keep training strictly in-distribution
    id_bundle = build_id_only_bundle(seed=args.seed)
    run_rl(cfg=rl_cfg, id_task_config=id_task_cfg, eval_bundle=id_bundle)
    wandb.finish()


if __name__ == "__main__":
    main()
