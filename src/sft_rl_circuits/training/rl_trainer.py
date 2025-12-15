"""
PPO trainer for RL fine-tuning starting from SFT.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, replace
from typing import Dict, List, Optional

import torch
from ..config import RLConfig, TaskConfig, build_datasets
from ..envs import TextScoringEnv
from ..models import load_sft_policy
from ..tasks import rules
from ..training.evaluation import AnswerPrefixParser, EvalConfig, evaluate_id_only


def _init_wandb(cfg: RLConfig, id_task_config: TaskConfig):
    """
    Initialize wandb if enabled in report_to. Returns the wandb module or None.

    If a wandb run is already active (e.g., initialized by the caller), reuse it.
    """
    if "wandb" not in cfg.report_to:
        return None
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "wandb is required for logging; install wandb or remove from report_to."
        ) from exc
    if wandb.run is None:
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            config={
                "rl": asdict(cfg),
                "id_task": asdict(id_task_config),
            },
        )
    return wandb


def _build_ppo_trainer(cfg: RLConfig, policy_model, tokenizer):
    """
    Construct a TRL PPOTrainer with cfg hyperparameters.
    """
    try:
        from trl import PPOConfig, PPOTrainer
    except Exception as exc:  # pragma: no cover
        raise ImportError("trl is required for RL training. Install `trl`.") from exc

    mini_batch = cfg.mini_batch_size or max(1, cfg.rollout_batch_size // 2)
    ppo_config = PPOConfig(
        model_name=cfg.sft_checkpoint_dir or cfg.model_name,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.rollout_batch_size,
        mini_batch_size=mini_batch,
        ppo_epochs=cfg.ppo_epochs,
        cliprange=cfg.clip_range,
        gamma=cfg.gamma,
        lam=cfg.lam,
        log_with="wandb" if "wandb" in cfg.report_to else None,
        seed=cfg.seed,
    )
    return PPOTrainer(config=ppo_config, model=policy_model, tokenizer=tokenizer)


def _decode_outputs(tokenizer, output_tensors) -> List[str]:
    if hasattr(output_tensors, "cpu"):
        output_tensors = output_tensors.cpu()
    return tokenizer.batch_decode(output_tensors, skip_special_tokens=True)


def run_rl(
    cfg: RLConfig,
    id_task_config: TaskConfig,
    eval_bundle=None,
    eval_config: Optional[EvalConfig] = None,
):
    """
    Run PPO-based RL fine-tuning starting from an SFT checkpoint.

    Notes
    -----
    - Training prompts/rewards are ID-only (no OOD exposure).
    - Mid-training eval is ID-only; run separate OOD eval after training if needed.
    """
    if id_task_config.rules.include_ood:
        raise ValueError("id_task_config must have include_ood=False for RL training.")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    parser = AnswerPrefixParser()
    env_config = cfg.env
    if env_config.id_card_count_range != id_task_config.dataset.id_card_count_range:
        env_config = replace(
            env_config, id_card_count_range=id_task_config.dataset.id_card_count_range
        )
    env = TextScoringEnv(
        rule_pool=rules.IN_DISTRIBUTION_RULES,
        env_config=env_config,
        parser=parser,
        rng=random.Random(cfg.seed),
    )

    policy_model, tokenizer = load_sft_policy(
        cfg.model_name, cfg.sft_checkpoint_dir, use_value_head=True
    )
    ppo_trainer = _build_ppo_trainer(cfg, policy_model, tokenizer)
    device = ppo_trainer.accelerator.device

    wandb_module = _init_wandb(cfg, id_task_config)

    # ID-only eval during training to avoid OOD exposure
    eval_cfg = eval_config or EvalConfig()
    eval_cfg.splits_to_eval = ("id_test",)
    if eval_bundle is None:
        eval_bundle = build_datasets(id_task_config)
    total_steps = 0

    gen_kwargs: Dict[str, object] = {"max_new_tokens": cfg.env.max_new_tokens, "do_sample": True}
    if cfg.env.max_prompt_tokens is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    while total_steps < cfg.total_steps:
        batch = env.sample_batch(cfg.rollout_batch_size)
        prompts = [ex.prompt for ex in batch]

        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.env.max_prompt_tokens,
        )
        query_tensors = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)

        response_tensors = ppo_trainer.generate(
            query_tensors, attention_mask=attention_mask, **gen_kwargs
        )
        decoded_outputs = _decode_outputs(tokenizer, response_tensors)
        rewards = env.compute_rewards(batch, decoded_outputs)

        train_stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
        reward_mean = sum(rewards) / len(rewards) if rewards else 0.0
        total_steps += len(batch)

        if wandb_module:
            wandb_module.log(
                {"train/reward_mean": reward_mean, "train/steps": total_steps}, step=total_steps
            )
            # Flatten scalar stats for logging
            flat_stats: Dict[str, float] = {}
            for key, value in train_stats.items():
                if isinstance(value, (int, float)):
                    flat_stats[f"train/{key}"] = value
            if flat_stats:
                wandb_module.log(flat_stats, step=total_steps)

        if total_steps % cfg.eval_every == 0 or total_steps >= cfg.total_steps:
            ppo_trainer.model.eval()
            results = evaluate_id_only(
                model=ppo_trainer.model,
                tokenizer=tokenizer,
                dataset_bundle=eval_bundle,
                parser=parser,
                eval_config=eval_cfg,
            )
            if wandb_module:
                log_payload: Dict[str, float] = {"eval/steps": total_steps}
                for name, metrics in results.split_metrics.items():
                    log_payload[f"eval/{name}_acc"] = metrics.accuracy
                    log_payload[f"eval/{name}_valid"] = metrics.format_validity
                for name, gap in results.generalization_gaps.items():
                    log_payload[f"eval/gap_{name}"] = gap
                wandb_module.log(log_payload, step=total_steps)
            else:
                print(f"[eval @ step {total_steps}]")
                for name, metrics in results.split_metrics.items():
                    print(
                        f"  {name}: acc={metrics.accuracy:.3f}, valid={metrics.format_validity:.3f}"
                    )
            ppo_trainer.model.train()

    os.makedirs(cfg.output_dir, exist_ok=True)
    ppo_trainer.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    if wandb_module:
        wandb_module.log({"global_step": total_steps}, step=total_steps)
        wandb_module.finish()
    return ppo_trainer


__all__ = ["run_rl"]
