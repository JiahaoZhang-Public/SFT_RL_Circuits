"""
RL environment for the rule-based text scoring task.

This is a lightweight, gym-style helper that can:
1) Sample a batch of ID-only prompts.
2) Compute rewards from model outputs using the same parsing/validity rules as evaluation.
"""

from __future__ import annotations

import random
from typing import Iterable, List, Sequence

from ..config import EnvConfig
from ..tasks import formatting, generators, rules
from ..training.evaluation import AnswerPrefixParser, _canonicalize_answer, _is_semantically_valid


class TextScoringEnv:
    """
    Minimal environment for PPO-style training on the text scoring game.
    """

    def __init__(
        self,
        rule_pool: Sequence[rules.RuleSpec] | None = None,
        env_config: EnvConfig | None = None,
        parser: AnswerPrefixParser | None = None,
        rng: random.Random | None = None,
    ):
        self.rule_pool = tuple(rule_pool) if rule_pool is not None else rules.IN_DISTRIBUTION_RULES
        self.config = env_config or EnvConfig()
        self.parser = parser or AnswerPrefixParser()
        self.rng = rng or random.Random()

    def sample_batch(self, batch_size: int) -> List[formatting.FormattedExample]:
        """
        Online-sample a batch of ID tasks (rule + cards + prompt + metadata).
        """
        examples = generators.generate_batch(
            rule_pool=self.rule_pool,
            num_examples=batch_size,
            card_count_range=self.config.id_card_count_range,
            rng=self.rng,
            paraphrase_probability=self.config.paraphrase_probability,
            allow_extra_colors=True,
            split="rl_train",
        )
        return formatting.format_batch(examples)

    def compute_rewards(
        self, examples: Iterable[formatting.FormattedExample], outputs: List[str]
    ) -> List[float]:
        """
        Compute rewards for a batch of outputs using evaluation semantics.

        - 1.0 if format is valid and answer is correct.
        - 0.1 if format is valid but answer is incorrect.
        - 0.0 otherwise.
        """
        formatted_examples = list(examples)
        if len(formatted_examples) != len(outputs):
            raise ValueError(
                f"Number of outputs ({len(outputs)}) does not match number of examples "
                f"({len(formatted_examples)})."
            )

        rewards: List[float] = []
        for example, raw_output in zip(formatted_examples, outputs):
            metadata = example.metadata
            is_valid, parsed = self.parser.parse(raw_output)
            response_type = metadata.get("response_type")
            expected = metadata.get("answer")
            labels = metadata.get("classification_labels")
            reward = 0.0
            if is_valid and _is_semantically_valid(parsed, response_type, expected, labels):
                expected_canon = _canonicalize_answer(expected)
                parsed_canonical = _canonicalize_answer(parsed)
                if parsed_canonical == expected_canon:
                    reward = 1.0
                else:
                    reward = 0.1
            rewards.append(reward)
        return rewards


__all__ = ["TextScoringEnv"]
