"""
Generate and save the card-game dataset to disk (ID train/val/test + OOD test splits).

Default config lives in `configs/dataset.yaml` and can be overridden via Hydra, e.g.:
  python scripts/py/run/generate_dataset.py dataset.name=debug task.dataset.train_size=100
"""

from __future__ import annotations

import os

from sft_rl_circuits.config import build_datasets
from sft_rl_circuits.config.task_config import task_config_from_dict
from sft_rl_circuits.data.io import save_dataset
from sft_rl_circuits.tasks.validation import validate_bundle

try:
    import hydra
    from omegaconf import OmegaConf
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Hydra is required for dataset generation. Install it with `pip install hydra-core`."
    ) from exc


_CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../configs"))


@hydra.main(config_path=_CONFIG_PATH, config_name="dataset", version_base="1.3")
def main(cfg) -> None:
    task_cfg = task_config_from_dict(OmegaConf.to_container(cfg.task, resolve=True))
    bundle = build_datasets(task_cfg)
    validate_bundle(bundle)

    out_dir = str(cfg.dataset.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    save_dataset(bundle=bundle, task_config=task_cfg, out_dir=out_dir, name=str(cfg.dataset.name))
    print(out_dir)


if __name__ == "__main__":
    main()
