"""
Task-related configuration objects for the textual scoring game.

These configs keep rule selection and dataset sampling parameters centralized so
that scripts can construct reproducible datasets without importing generation
logic directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Tuple

from ..tasks import dataset as task_dataset
from ..tasks import rules


@dataclass
class RuleSelectionConfig:
    """
    Controls which rules and OOD categories are used when sampling datasets.
    """

    include_ood: bool = True
    id_rule_names: Tuple[str, ...] = field(default_factory=tuple)
    ood_categories: Tuple[str, ...] = task_dataset.DEFAULT_OOD_CATEGORIES

    def resolve_id_rules(self) -> Tuple[rules.RuleSpec, ...]:
        """Return the chosen in-distribution rule objects."""
        if not self.id_rule_names:
            return rules.IN_DISTRIBUTION_RULES
        available = {rule.name: rule for rule in rules.all_rules(include_ood=True)}
        missing = [name for name in self.id_rule_names if name not in available]
        if missing:
            raise ValueError(f"Unknown rule names: {missing}")
        return tuple(available[name] for name in self.id_rule_names)


@dataclass
class TaskConfig:
    """
    End-to-end task configuration for dataset construction and rule selection.
    """

    dataset: task_dataset.TaskDatasetConfig = field(default_factory=task_dataset.TaskDatasetConfig)
    rules: RuleSelectionConfig = field(default_factory=RuleSelectionConfig)

    def to_dataset_config(self) -> task_dataset.TaskDatasetConfig:
        """
        Convert to a TaskDatasetConfig, applying OOD category overrides if needed.
        """
        ood_categories: Tuple[str, ...] = self.rules.ood_categories
        if not self.rules.include_ood:
            ood_categories = ()
        return replace(self.dataset, ood_categories=ood_categories)


def build_datasets(config: TaskConfig) -> task_dataset.TaskDatasetBundle:
    """
    Convenience wrapper around tasks.dataset.build_task_datasets using TaskConfig.
    """
    ds_config = config.to_dataset_config()
    return task_dataset.build_task_datasets(ds_config)


def task_config_from_dict(data: Dict[str, Any]) -> TaskConfig:
    """
    Build a `TaskConfig` from a JSON-serializable dict (e.g. saved via `dataclasses.asdict`).
    """
    dataset_raw = data.get("dataset", {})
    rules_raw = data.get("rules", {})

    # Coerce tuple-typed fields which become lists in JSON.
    dataset_raw = dict(dataset_raw)
    for key in ("id_card_count_range", "ood_card_count_range", "ood_categories"):
        if key in dataset_raw and dataset_raw[key] is not None:
            dataset_raw[key] = tuple(dataset_raw[key])

    rules_raw = dict(rules_raw)
    for key in ("id_rule_names", "ood_categories"):
        if key in rules_raw and rules_raw[key] is not None:
            rules_raw[key] = tuple(rules_raw[key])

    return TaskConfig(
        dataset=task_dataset.TaskDatasetConfig(**dataset_raw),
        rules=RuleSelectionConfig(**rules_raw),
    )


def load_task_config(path: str) -> TaskConfig:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Task config JSON must be an object.")
    return task_config_from_dict(data)


__all__ = [
    "RuleSelectionConfig",
    "TaskConfig",
    "build_datasets",
    "load_task_config",
    "task_config_from_dict",
]
