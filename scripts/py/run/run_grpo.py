"""
Run GRPO training from Hydra config (loads a pre-generated dataset from `data/`).
"""

from __future__ import annotations

import os

from sft_rl_circuits.config import GRPOConfig
from sft_rl_circuits.data.io import load_dataset
from sft_rl_circuits.training import GenerationConfig
from sft_rl_circuits.training.grpo_trainer import run_grpo
from sft_rl_circuits.training.rewards import RewardWeights

try:
    import hydra
    from omegaconf import OmegaConf
except ImportError as exc:  # pragma: no cover
    raise ImportError("Hydra is required. Install it with `pip install hydra-core`.") from exc


def _is_world_process_zero() -> bool:
    for key in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value) == 0
        except ValueError:
            continue
    return True


def _build_grpo_config(cfg) -> GRPOConfig:
    raw = OmegaConf.to_container(cfg.gpro, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cfg.gpro must be a mapping.")

    gen_raw = dict(raw.pop("generation_config", {}))
    generation_cfg = GenerationConfig(**gen_raw)

    grpo_cfg = GRPOConfig(**raw)
    grpo_cfg.generation_config = generation_cfg
    return grpo_cfg


_CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../configs"))


@hydra.main(config_path=_CONFIG_PATH, config_name="gpro", version_base="1.3")
def main(cfg) -> None:
    grpo_cfg = _build_grpo_config(cfg)
    dataset_dir = str(cfg.dataset.dir)
    bundle = load_dataset(dataset_dir)

    os.makedirs(grpo_cfg.output_dir, exist_ok=True)
    with open(os.path.join(grpo_cfg.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))

    wandb_cfg = cfg.wandb if "wandb" in cfg else {}
    if bool(wandb_cfg.get("enable", True)):
        os.environ.setdefault("WANDB_PROJECT", str(wandb_cfg.get("project", "sft-rl-circuits")))
    if wandb_cfg.get("run_name"):
        grpo_cfg.run_name = str(wandb_cfg.get("run_name"))
    if _is_world_process_zero():
        # Keep legacy behavior: save a lightweight snapshot of configs.
        with open(os.path.join(grpo_cfg.output_dir, "dataset_dir.txt"), "w") as f:
            f.write(dataset_dir + "\n")

    reward_cfg = cfg.reward if "reward" in cfg else {}
    reward_weights = RewardWeights(
        correct=1.0, format_valid=float(reward_cfg.get("format_bonus", 0.0))
    )
    run_grpo(cfg=grpo_cfg, bundle=bundle, reward_weights=reward_weights)


if __name__ == "__main__":
    main()
