"""
Reward utilities for RL training on the card-game task.

These functions intentionally reuse the same parsing/validity/correctness
semantics as `sft_rl_circuits.training.evaluation` so that RL reward signals
match offline evaluation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .evaluation import AnswerParser, AnswerPrefixParser


@dataclass(frozen=True)
class RewardWeights:
    """
    Linear reward composed of correctness and format validity.
    """

    correct: float = 1.0
    format_valid: float = 0.0


@dataclass(frozen=True)
class RewardResult:
    parsed_ok: bool
    parsed_answer: Optional[object]
    format_valid: bool
    correct: bool
    reward: float


def _to_text(obj: object) -> str:
    """
    Best-effort conversion for TRL prompt/completion formats.

    - Standard format: strings
    - Conversational format: list[dict] messages with "content" keys
    """
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        # Common chat message format: {"role": "...", "content": "..."}
        if "content" in obj and isinstance(obj["content"], str):
            return obj["content"]
        if "text" in obj and isinstance(obj["text"], str):
            return obj["text"]
        return str(obj)
    if isinstance(obj, list):
        parts: List[str] = []
        for item in obj:
            if isinstance(item, dict) and "content" in item and isinstance(item["content"], str):
                parts.append(item["content"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(obj)


def _canonicalize_answer(value: object) -> object:
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value.upper()
    return value


def _is_semantically_valid(
    parsed: object,
    response_type: Optional[str],
    expected_answer: object,
    allowed_labels: Optional[Sequence[object]],
) -> bool:
    if response_type == "numeric":
        return isinstance(parsed, int)
    if response_type == "classification":
        if not isinstance(parsed, str) and not isinstance(parsed, int):
            return False
        parsed_canon = _canonicalize_answer(parsed)
        if allowed_labels:
            label_set = {_canonicalize_answer(label) for label in allowed_labels}
            return parsed_canon in label_set
        expected = _canonicalize_answer(expected_answer)
        return isinstance(expected, (str, int)) and parsed_canon == expected
    return parsed is not None


def score_answer_output(
    raw_output: str,
    metadata: Dict[str, object],
    *,
    parser: Optional[AnswerParser] = None,
    weights: RewardWeights = RewardWeights(),
) -> RewardResult:
    """
    Convert a decoded model output into reward components.

    Parameters
    ----------
    raw_output:
        Decoded model output string (may include prompt).
    metadata:
        Example metadata produced by `tasks.generators.GeneratedExample.to_dict()`.
        Must include at least: `answer`, `response_type`. May include `classification_labels`.
    parser:
        Answer parser. Defaults to AnswerPrefixParser() (expects "Answer:" prefix).
    weights:
        Linear weights for correctness and format validity.
    """
    if "answer" not in metadata:
        raise ValueError("Missing required metadata field: 'answer'")
    if "response_type" not in metadata:
        raise ValueError("Missing required metadata field: 'response_type'")

    parser = parser or AnswerPrefixParser()
    parsed_ok, parsed_answer = parser.parse(raw_output)
    response_type = metadata.get("response_type")  # expected: "numeric" or "classification"
    expected = metadata.get("answer")
    allowed_labels = metadata.get("classification_labels")

    format_valid = bool(
        parsed_ok
        and _is_semantically_valid(
            parsed_answer,
            response_type=str(response_type) if response_type is not None else None,
            expected_answer=expected,
            allowed_labels=allowed_labels if isinstance(allowed_labels, Sequence) else None,
        )
    )
    correct = bool(
        format_valid and _canonicalize_answer(parsed_answer) == _canonicalize_answer(expected)
    )

    reward = (weights.correct * (1.0 if correct else 0.0)) + (
        weights.format_valid * (1.0 if format_valid else 0.0)
    )
    return RewardResult(
        parsed_ok=parsed_ok,
        parsed_answer=parsed_answer,
        format_valid=format_valid,
        correct=correct,
        reward=float(reward),
    )


def score_answer_outputs(
    raw_outputs_and_metadata: Sequence[Tuple[str, Dict[str, object]]],
    *,
    parser: Optional[AnswerParser] = None,
    weights: RewardWeights = RewardWeights(),
) -> Sequence[RewardResult]:
    """
    Batch helper for `score_answer_output`.
    """
    parser = parser or AnswerPrefixParser()
    return [
        score_answer_output(raw_output, metadata, parser=parser, weights=weights)
        for raw_output, metadata in raw_outputs_and_metadata
    ]


def make_trl_grpo_reward_fn(
    *,
    weights: RewardWeights = RewardWeights(correct=1.0, format_valid=0.0),
    parser: Optional[AnswerParser] = None,
    include_prompt_in_output: bool = True,
):
    """
    Factory for a TRL GRPOTrainer-compatible custom reward function.

    TRL calls the reward function with keyword arguments including:
    - prompts, completions, completions_ids, trainer_state
    - any dataset columns besides the prompt column

    This adapter expects the dataset to provide at least:
    - answer
    - response_type
    Optionally:
    - classification_labels

    Returns
    -------
    callable
        A function returning `list[float]` reward values (one per completion).
    """

    parser = parser or AnswerPrefixParser()

    def reward_fn(
        *,
        prompts: Sequence[object],
        completions: Sequence[object],
        completions_ids: Optional[object] = None,  # noqa: ARG001 - TRL interface
        trainer_state: Optional[object] = None,  # noqa: ARG001 - TRL interface
        **kwargs: Any,
    ) -> List[float]:
        answers = kwargs.get("answer")
        response_types = kwargs.get("response_type")
        classification_labels = kwargs.get("classification_labels")

        if answers is None or response_types is None:
            raise ValueError(
                "TRL reward_fn requires dataset columns: 'answer' and 'response_type'."
            )

        rewards: List[float] = []
        for idx, (prompt_obj, completion_obj) in enumerate(zip(prompts, completions)):
            prompt_text = _to_text(prompt_obj)
            completion_text = _to_text(completion_obj)

            if include_prompt_in_output and prompt_text:
                raw_output = (
                    completion_text
                    if completion_text.startswith(prompt_text)
                    else f"{prompt_text}{completion_text}"
                )
            else:
                raw_output = completion_text

            meta: Dict[str, object] = {
                "answer": answers[idx],
                "response_type": response_types[idx],
                "classification_labels": (
                    classification_labels[idx] if classification_labels is not None else None
                ),
            }
            result = score_answer_output(raw_output, meta, parser=parser, weights=weights)
            rewards.append(result.reward)

        return rewards

    return reward_fn


__all__ = [
    "RewardResult",
    "RewardWeights",
    "make_trl_grpo_reward_fn",
    "score_answer_output",
    "score_answer_outputs",
]
