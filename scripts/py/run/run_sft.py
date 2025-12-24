"""
Run SFT training from Hydra config (loads a pre-generated dataset from `data/`).
"""

from __future__ import annotations

import os
from dataclasses import asdict

from sft_rl_circuits.config import SFTConfig
from sft_rl_circuits.data.io import load_dataset, load_saved_task_config
from sft_rl_circuits.training import GenerationConfig
from sft_rl_circuits.training.sft_trainer import run_sft

try:
    import hydra
    from omegaconf import OmegaConf
except ImportError as exc:  # pragma: no cover
    raise ImportError("Hydra is required. Install it with `pip install hydra-core`.") from exc

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None  # type: ignore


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


def _build_sft_config(cfg) -> SFTConfig:
    raw = OmegaConf.to_container(cfg.sft, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cfg.sft must be a mapping.")

    gen_raw = dict(raw.pop("generation_config", {}))
    generation_cfg = GenerationConfig(**gen_raw)

    sft_cfg = SFTConfig(**raw)
    sft_cfg.generation_config = generation_cfg
    return sft_cfg


_CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../configs"))


@hydra.main(config_path=_CONFIG_PATH, config_name="sft", version_base="1.3")
def main(cfg) -> None:
    sft_cfg = _build_sft_config(cfg)
    dataset_dir = str(cfg.dataset.dir)
    bundle = load_dataset(dataset_dir)

    os.makedirs(sft_cfg.output_dir, exist_ok=True)
    with open(os.path.join(sft_cfg.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))

    task_cfg = None
    try:
        task_cfg = load_saved_task_config(dataset_dir)
    except FileNotFoundError:
        task_cfg = None

    wandb_cfg = cfg.wandb if "wandb" in cfg else {}
    if wandb_cfg.get("run_name"):
        sft_cfg.run_name = str(wandb_cfg.get("run_name"))
    if wandb is not None and bool(wandb_cfg.get("enable", True)) and _is_world_process_zero():
        os.environ.setdefault("WANDB_PROJECT", str(wandb_cfg.get("project", "sft-rl-circuits")))
        wandb.init(
            project=os.environ["WANDB_PROJECT"],
            name=str(wandb_cfg.get("run_name") or sft_cfg.run_name),
            config={
                "sft": OmegaConf.to_container(cfg.sft, resolve=True),
                "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
                "task": (asdict(task_cfg) if task_cfg is not None else None),
            },
        )

    trainer = run_sft(cfg=sft_cfg, bundle=bundle)

    if wandb is not None and bool(wandb_cfg.get("enable", True)) and _is_world_process_zero():
        wandb.log({"global_step": trainer.state.global_step})
        wandb.finish()


if __name__ == "__main__":
    main()
