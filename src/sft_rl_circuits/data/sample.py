from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, Optional, Tuple


def compute_sample_uid(rule_name: str, cards: Tuple[Tuple[str, int], ...]) -> str:
    """
    Compute a stable uid for a sample based on the underlying task instance.

    Notes
    -----
    - Uses `(rule_name, cards)` so paraphrasing does not change the uid.
    - `cards` is an ordered tuple of (color, value) pairs.
    """
    payload = {"rule_name": rule_name, "cards": cards}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


@dataclass(frozen=True)
class Sample:
    """
    Canonical per-example record shared by SFT and GRPO pipelines.
    """

    uid: str
    distribution: str  # "id" | "ood"
    split: str  # "train" | "val" | "test"
    ood_category: Optional[str]
    prompt: str
    target: Optional[str]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uid": self.uid,
            "distribution": self.distribution,
            "split": self.split,
            "ood_category": self.ood_category,
            "prompt": self.prompt,
            "target": self.target,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Sample":
        return Sample(
            uid=str(data["uid"]),
            distribution=str(data["distribution"]),
            split=str(data["split"]),
            ood_category=(None if data.get("ood_category") is None else str(data["ood_category"])),
            prompt=str(data["prompt"]),
            target=(None if data.get("target") is None else str(data["target"])),
            metadata=dict(data.get("metadata", {})),
        )
