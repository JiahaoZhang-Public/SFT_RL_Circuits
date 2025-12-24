"""
Dataset validation utilities.

These helpers are intended to catch label/metadata corruption early (e.g. stale
datasets generated with older rule implementations).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.sample import Sample, compute_sample_uid
from . import rules
from .dataset import TaskDatasetBundle


def _rule_by_name() -> Dict[str, rules.RuleSpec]:
    return {rule.name: rule for rule in rules.all_rules(include_ood=True)}


def _cards_signature(cards: Sequence[rules.Card]) -> Tuple[Tuple[str, int], ...]:
    return tuple((card.color.value, int(card.value)) for card in cards)


def _parse_cards(raw_cards: object) -> List[rules.Card]:
    if not isinstance(raw_cards, list):
        raise TypeError("metadata['cards'] must be a list.")
    parsed: List[rules.Card] = []
    for idx, item in enumerate(raw_cards):
        if not isinstance(item, dict):
            raise TypeError(f"metadata['cards'][{idx}] must be a dict.")
        color_raw = item.get("color")
        value_raw = item.get("value")
        if not isinstance(color_raw, str):
            raise TypeError(f"metadata['cards'][{idx}]['color'] must be a string.")
        if not isinstance(value_raw, int):
            raise TypeError(f"metadata['cards'][{idx}]['value'] must be an int.")
        try:
            color = rules.Color(color_raw)
        except ValueError as exc:
            raise ValueError(f"Unknown card color: {color_raw!r}") from exc
        parsed.append(rules.Card(color=color, value=int(value_raw)))
    return parsed


def _expected_answer(rule: rules.RuleSpec, cards: Sequence[rules.Card]) -> str:
    result = rule.evaluate(cards)
    if rule.response_type == rules.ResponseType.CLASSIFICATION:
        assert result.classification is not None
        return str(result.classification)
    return str(result.total)


@dataclass(frozen=True)
class ValidationError(ValueError):
    message: str
    sample_uid: Optional[str] = None

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.sample_uid:
            return f"{self.message} (uid={self.sample_uid})"
        return self.message


def validate_sample(sample: Sample, *, allow_unknown_rules: bool = False) -> None:
    md = sample.metadata
    rule_name = md.get("rule_name")
    if not isinstance(rule_name, str):
        raise ValidationError("Sample metadata missing string 'rule_name'.", sample.uid)

    rule_map = _rule_by_name()
    if rule_name not in rule_map:
        if allow_unknown_rules:
            return
        raise ValidationError(f"Unknown rule_name {rule_name!r}.", sample.uid)

    rule = rule_map[rule_name]
    cards = _parse_cards(md.get("cards"))

    expected_uid = compute_sample_uid(rule_name, _cards_signature(cards))
    if sample.uid != expected_uid:
        raise ValidationError(
            f"Sample uid mismatch: expected {expected_uid}, got {sample.uid}.",
            sample.uid,
        )

    answer = md.get("answer")
    if not isinstance(answer, str):
        raise ValidationError("Sample metadata missing string 'answer'.", sample.uid)
    expected = _expected_answer(rule, cards)
    if answer.strip() != expected.strip():
        raise ValidationError(
            f"Answer mismatch for rule={rule_name}: expected {expected!r}, got {answer!r}.",
            sample.uid,
        )

    response_type = md.get("response_type")
    if response_type != rule.response_type.value:
        raise ValidationError(
            f"response_type mismatch: expected {rule.response_type.value!r}, got {response_type!r}.",
            sample.uid,
        )

    labels = md.get("classification_labels")
    if rule.response_type == rules.ResponseType.CLASSIFICATION:
        if not (isinstance(labels, list) and all(isinstance(x, str) for x in labels)):
            raise ValidationError(
                "classification_labels must be a list[str] for classification tasks.", sample.uid
            )
        if len(set(labels)) < 2:
            raise ValidationError(
                "classification_labels must contain >=2 unique labels.", sample.uid
            )
        if expected not in set(labels):
            raise ValidationError(
                f"classification_labels missing expected answer {expected!r}.", sample.uid
            )


def validate_bundle(bundle: TaskDatasetBundle, *, allow_unknown_rules: bool = False) -> None:
    all_samples: List[Sample] = []
    all_samples.extend(bundle.train.formatted)
    all_samples.extend(bundle.val.formatted)
    all_samples.extend(bundle.id_test.formatted)
    for split in bundle.ood.values():
        all_samples.extend(split.formatted)

    seen: set[str] = set()
    for sample in all_samples:
        if sample.uid in seen:
            raise ValidationError(f"Duplicate uid found in dataset: {sample.uid}.", sample.uid)
        seen.add(sample.uid)
        validate_sample(sample, allow_unknown_rules=allow_unknown_rules)
