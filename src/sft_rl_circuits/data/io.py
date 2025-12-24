from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, Iterable, List, Optional

from ..config.task_config import TaskConfig, load_task_config
from ..tasks.dataset import TaskDatasetBundle, TaskSplit
from .sample import Sample


def _write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False)
            f.write("\n")


def _read_jsonl(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Invalid JSONL row in {path}: expected object.")
            rows.append(obj)
    return rows


def save_dataset(
    *,
    bundle: TaskDatasetBundle,
    task_config: TaskConfig,
    out_dir: str,
    name: Optional[str] = None,
) -> str:
    """
    Save a dataset bundle to disk under `out_dir`.

    Layout
    ------
    out_dir/
      manifest.json
      task_config.json
      id/
        train.jsonl
        val.jsonl
        test.jsonl
      ood/
        <category>.jsonl
    """
    os.makedirs(out_dir, exist_ok=True)

    def _samples(split: TaskSplit) -> List[Sample]:
        samples = split.formatted
        if not (isinstance(samples, list) and (not samples or isinstance(samples[0], Sample))):
            raise TypeError("Expected TaskSplit.formatted to be a list[Sample].")
        return samples  # type: ignore[return-value]

    _write_jsonl(
        os.path.join(out_dir, "id", "train.jsonl"), (s.to_dict() for s in _samples(bundle.train))
    )
    _write_jsonl(
        os.path.join(out_dir, "id", "val.jsonl"), (s.to_dict() for s in _samples(bundle.val))
    )
    _write_jsonl(
        os.path.join(out_dir, "id", "test.jsonl"), (s.to_dict() for s in _samples(bundle.id_test))
    )
    for category, split in bundle.ood.items():
        _write_jsonl(
            os.path.join(out_dir, "ood", f"{category}.jsonl"),
            (s.to_dict() for s in _samples(split)),
        )

    with open(os.path.join(out_dir, "task_config.json"), "w") as f:
        json.dump(asdict(task_config), f, indent=2)

    manifest = {
        "name": name,
        "counts": {
            "id_train": len(bundle.train.formatted),
            "id_val": len(bundle.val.formatted),
            "id_test": len(bundle.id_test.formatted),
            "ood": {k: len(v.formatted) for k, v in bundle.ood.items()},
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return out_dir


def load_dataset(dataset_dir: str) -> TaskDatasetBundle:
    """
    Load a dataset saved by `save_dataset`.

    Returns a `TaskDatasetBundle` where `raw` lists are empty.
    """
    id_train_path = os.path.join(dataset_dir, "id", "train.jsonl")
    id_val_path = os.path.join(dataset_dir, "id", "val.jsonl")
    id_test_path = os.path.join(dataset_dir, "id", "test.jsonl")
    if not (
        os.path.exists(id_train_path)
        and os.path.exists(id_val_path)
        and os.path.exists(id_test_path)
    ):
        raise FileNotFoundError(
            f"Dataset directory {dataset_dir!r} missing required id/*.jsonl files."
        )

    def _load_split(path: str) -> TaskSplit:
        rows = _read_jsonl(path)
        samples = [Sample.from_dict(row) for row in rows]
        return TaskSplit(formatted=samples, raw=[])

    train = _load_split(id_train_path)
    val = _load_split(id_val_path)
    id_test = _load_split(id_test_path)

    ood_dir = os.path.join(dataset_dir, "ood")
    ood: Dict[str, TaskSplit] = {}
    if os.path.isdir(ood_dir):
        for filename in sorted(os.listdir(ood_dir)):
            if not filename.endswith(".jsonl"):
                continue
            category = filename[: -len(".jsonl")]
            ood[category] = _load_split(os.path.join(ood_dir, filename))

    return TaskDatasetBundle(train=train, val=val, id_test=id_test, ood=ood)


def load_saved_task_config(dataset_dir: str) -> TaskConfig:
    return load_task_config(os.path.join(dataset_dir, "task_config.json"))
