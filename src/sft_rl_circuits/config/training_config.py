"""
Training configuration schemas for SFT and future RL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..training.evaluation import EvalConfig, GenerationConfig


@dataclass
class SFTConfig:
    model_name: str = "openai-community/gpt2"
    learning_rate: float = 5e-5
    weight_decay: float = 0.0
    num_train_epochs: int = 3
    max_steps: Optional[int] = None
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 0
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    run_name: Optional[str] = None
    report_to: Tuple[str, ...] = ("wandb",)
    max_seq_length: int = 256
    pad_to_max_length: bool = False
    mask_prompt_loss: bool = True
    output_dir: str = "outputs/sft"
    eval_config: EvalConfig = field(default_factory=EvalConfig)
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass
class GRPOConfig:
    """
    Configuration for RL fine-tuning with TRL GRPOTrainer.

    This config is intentionally lightweight and focused on the knobs we need for the
    card-game task. A wrapper can translate these fields into TRL/Transformers arguments.
    """

    policy_model_name_or_path: str = "openai-community/gpt2"
    ref_model_name_or_path: Optional[str] = None
    output_dir: str = "outputs/grpo"

    # GRPO-specific
    group_size: int = 4  # number of completions sampled per prompt (K)
    beta: float = 0.1  # KL coefficient vs. reference policy

    # Optimizer/training loop
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    max_steps: int = 10_000
    warmup_steps: int = 0
    gradient_accumulation_steps: int = 1

    # Prompt/completion lengths + sampling behavior
    max_prompt_tokens: int = 256
    max_completion_tokens: int = 8
    stop_tokens: Tuple[str, ...] = ()
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)

    # Batching + logging/checkpoint cadence
    per_device_train_batch_size: int = (
        4  # number of prompts per device (each gets group_size samples)
    )
    logging_steps: int = 50
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 2
    run_name: Optional[str] = None
    report_to: Tuple[str, ...] = ("wandb",)
    eval_config: EvalConfig = field(default_factory=EvalConfig)

    def resolved_ref_model_name_or_path(self) -> str:
        return self.ref_model_name_or_path or self.policy_model_name_or_path

    def resolved_generation_config(self) -> GenerationConfig:
        """
        Return a GenerationConfig with GRPO-relevant overrides applied.
        """
        cfg = GenerationConfig(**self.generation_config.__dict__)
        cfg.max_new_tokens = self.max_completion_tokens
        cfg.max_prompt_tokens = self.max_prompt_tokens
        cfg.stop_tokens = list(self.stop_tokens) if self.stop_tokens else None
        return cfg


__all__ = ["GRPOConfig", "SFTConfig"]
