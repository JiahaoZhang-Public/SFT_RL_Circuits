from dataclasses import asdict

from sft_rl_circuits.config import TaskConfig, build_datasets
from sft_rl_circuits.data.io import load_dataset, save_dataset


def test_save_and_load_dataset_roundtrip(tmp_path):
    task_cfg = TaskConfig()
    task_cfg.dataset.train_size = 5
    task_cfg.dataset.val_size = 3
    task_cfg.dataset.id_test_size = 2
    task_cfg.dataset.ood_test_size = 1
    task_cfg.rules.include_ood = True

    bundle = build_datasets(task_cfg)

    out_dir = tmp_path / "ds"
    save_dataset(bundle=bundle, task_config=task_cfg, out_dir=str(out_dir), name="tmp")

    loaded = load_dataset(str(out_dir))
    assert len(loaded.train.formatted) == len(bundle.train.formatted)
    assert len(loaded.val.formatted) == len(bundle.val.formatted)
    assert len(loaded.id_test.formatted) == len(bundle.id_test.formatted)
    assert set(loaded.ood.keys()) == set(bundle.ood.keys())
    for key in bundle.ood.keys():
        assert len(loaded.ood[key].formatted) == len(bundle.ood[key].formatted)

    # uid should survive roundtrip
    assert loaded.train.formatted[0].uid == bundle.train.formatted[0].uid
