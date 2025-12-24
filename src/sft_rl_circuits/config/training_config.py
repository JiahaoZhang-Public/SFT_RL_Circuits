"""
Training configuration schemas for SFT and future RL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..training.evaluation import GenerationConfig


@dataclass
class SFTConfig:
    model_name_or_path: str = "openai-community/gpt2"
    output_dir: str = "outputs/sft"

    # Training loop
    max_steps: int = 1000
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2

    # Evaluation driver (generation uses `generation_config`)
    eval_batch_size: int = 16
    eval_splits_to_eval: Optional[Tuple[str, ...]] = None
    eval_max_examples_per_split: Optional[int] = None
    eval_save_outputs: bool = False
    eval_save_outputs_dir: Optional[str] = None

    run_name: Optional[str] = None

    max_length: int = 256
    mask_prompt_loss: bool = True
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass
class GRPOConfig:
    """
    Configuration for RL fine-tuning with TRL GRPOTrainer.

    This config is intentionally lightweight and focused on the knobs we need for the
    card-game task. A wrapper can translate these fields into TRL/Transformers arguments.
    """

    model_name_or_path: str = "openai-community/gpt2"
    ref_model_name_or_path: Optional[str] = None
    output_dir: str = "outputs/grpo"

    # GRPO-specific
    group_size: int = 4  # number of completions sampled per prompt (K)
    beta: float = 0.1  # KL coefficient vs. reference policy

    # Optimizer/training loop
    learning_rate: float = 1e-6
    max_steps: int = 10_000
    gradient_accumulation_steps: int = 1

    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    max_length: int = 256

    # Batching + logging/checkpoint cadence
    per_device_train_batch_size: int = (
        4  # number of prompts per device (each gets group_size samples)
    )
    logging_steps: int = 50
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 2

    # Evaluation driver (generation uses `generation_config`)
    eval_batch_size: int = 16
    eval_splits_to_eval: Optional[Tuple[str, ...]] = None
    eval_max_examples_per_split: Optional[int] = None
    eval_save_outputs: bool = False
    eval_save_outputs_dir: Optional[str] = None

    run_name: Optional[str] = None

    def resolved_ref_model_name_or_path(self) -> str:
        return self.ref_model_name_or_path or self.model_name_or_path

    def resolved_generation_config(self) -> GenerationConfig:
        return GenerationConfig(**self.generation_config.__dict__)


__all__ = ["GRPOConfig", "SFTConfig"]
