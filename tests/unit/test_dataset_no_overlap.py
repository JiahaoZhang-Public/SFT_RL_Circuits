import random

import pytest

from sft_rl_circuits.tasks import dataset as task_dataset
from sft_rl_circuits.tasks import generators, rules


def test_build_task_datasets_avoids_cross_split_overlap(monkeypatch):
    base_rule = rules.IN_DISTRIBUTION_RULES[0]

    def make_example(cards, split):
        result = base_rule.evaluate(cards)
        return generators.GeneratedExample(
            rule=base_rule,
            rule_text=base_rule.description,
            cards=cards,
            result=result,
            paraphrased=False,
            split=split,
        )

    # Force an overlap attempt: first train sample == first val sample.
    cards_a = [
        rules.Card(color=rules.Color.RED, value=1),
        rules.Card(color=rules.Color.BLUE, value=2),
        rules.Card(color=rules.Color.GREEN, value=3),
    ]
    cards_b = [
        rules.Card(color=rules.Color.RED, value=4),
        rules.Card(color=rules.Color.BLUE, value=5),
        rules.Card(color=rules.Color.GREEN, value=6),
    ]
    stream = [cards_a, cards_a, cards_b]
    index = {"i": 0}

    def fake_generate_example(
        *,
        rule,
        card_count_range,
        rng=None,
        paraphrase_probability=0.0,
        allow_extra_colors=True,
        split="train",
    ):
        assert rule is base_rule
        cards = stream[index["i"]]
        index["i"] += 1
        return make_example(cards, split)

    monkeypatch.setattr(generators, "generate_example", fake_generate_example)
    monkeypatch.setattr(rules, "sample_rule", lambda rule_pool, rng=None: base_rule)

    cfg = task_dataset.TaskDatasetConfig(
        train_size=1,
        val_size=1,
        id_test_size=0,
        ood_test_size=0,
        seed=0,
        ood_categories=(),
    )
    bundle = task_dataset.build_task_datasets(cfg)

    train_cards = bundle.train.raw[0].cards
    val_cards = bundle.val.raw[0].cards
    assert train_cards != val_cards


def test_generate_unique_batch_raises_when_exhausted(monkeypatch):
    base_rule = rules.IN_DISTRIBUTION_RULES[1]
    cards = [rules.Card(color=rules.Color.RED, value=1)]

    def fake_generate_example(
        *,
        rule,
        card_count_range,
        rng=None,
        paraphrase_probability=0.0,
        allow_extra_colors=True,
        split="train",
    ):
        result = base_rule.evaluate(cards)
        return generators.GeneratedExample(
            rule=base_rule,
            rule_text=base_rule.description,
            cards=list(cards),
            result=result,
            paraphrased=False,
            split=split,
        )

    monkeypatch.setattr(generators, "generate_example", fake_generate_example)
    monkeypatch.setattr(rules, "sample_rule", lambda rule_pool, rng=None: base_rule)

    with pytest.raises(RuntimeError):
        task_dataset._generate_unique_batch(
            rule_pool=(base_rule,),
            num_examples=2,
            card_count_range=(1, 1),
            rng=random.Random(0),
            paraphrase_probability=0.0,
            allow_extra_colors=True,
            split="train",
            seen=set(),
            max_attempts_per_example=2,
        )
