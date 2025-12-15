"""
Training configuration schemas for SFT and RL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..tasks import generators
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
class EnvConfig:
    """
    Environment configuration for the RL text scoring game.
    """

    id_card_count_range: Tuple[int, int] = (3, 6)
    value_range: Tuple[int, int] = generators.DEFAULT_VALUE_RANGE
    max_prompt_tokens: Optional[int] = None
    max_new_tokens: int = 8
    paraphrase_probability: float = 0.0

    def to_generation_config(self) -> GenerationConfig:
        """
        Convert to a GenerationConfig for model.generate calls during rollouts.
        """
        return GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            max_prompt_tokens=self.max_prompt_tokens,
        )


@dataclass
class RLConfig:
    """
    PPO-style RL training hyperparameters and paths.
    """

    sft_checkpoint_dir: str = "outputs/sft/checkpoint-last"
    model_name: str = "openai-community/gpt2"
    output_dir: str = "outputs/rl"

    # PPO / RL hyperparameters
    total_steps: int = 1000
    rollout_batch_size: int = 8
    mini_batch_size: Optional[int] = None
    ppo_epochs: int = 4
    learning_rate: float = 1e-5
    clip_range: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95

    # Evaluation cadence
    eval_every: int = 100

    # Logging
    report_to: Tuple[str, ...] = ("wandb",)
    wandb_project: str = "sft-rl-circuits"
    run_name: Optional[str] = None
    seed: int = 0

    env: EnvConfig = field(default_factory=EnvConfig)


__all__ = ["EnvConfig", "RLConfig", "SFTConfig"]
