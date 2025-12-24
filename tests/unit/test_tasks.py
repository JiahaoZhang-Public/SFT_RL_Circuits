import random


from sft_rl_circuits.tasks import dataset, formatting, generators, rules
from sft_rl_circuits.tasks.validation import ValidationError, validate_sample


def test_rule_evaluation_color_add_subtract():
    rule = rules.IN_DISTRIBUTION_RULES[0]  # RED minus BLUE
    cards = [
        rules.Card(color=rules.Color.RED, value=3),
        rules.Card(color=rules.Color.BLUE, value=5),
        rules.Card(color=rules.Color.RED, value=4),
    ]
    result = rule.evaluate(cards)
    assert result.total == 2
    assert result.per_color_sums[rules.Color.RED] == 7
    assert result.per_color_sums[rules.Color.BLUE] == 5
    # Ensure clause bookkeeping is present
    assert len(result.clause_results) == 2
    assert result.clause_results[0].weighted_contribution == 7
    assert result.clause_results[1].weighted_contribution == -5


def test_sample_cards_cover_required_colors():
    rule = rules.IN_DISTRIBUTION_RULES[0]  # needs RED and BLUE
    rng = random.Random(0)
    cards = generators.sample_cards_for_rule(
        rule=rule,
        num_cards=5,
        rng=rng,
        allow_extra_colors=True,
    )
    colors = {card.color for card in cards}
    for color in rule.required_colors():
        assert color in colors


def test_formatting_produces_prompt_and_target():
    rng = random.Random(1)
    rule = rules.IN_DISTRIBUTION_RULES[1]
    example = generators.generate_example(
        rule=rule,
        card_count_range=(3, 3),
        rng=rng,
        paraphrase_probability=0.0,
        allow_extra_colors=False,
        split="train",
    )
    formatted = formatting.format_example(example)
    assert formatted.prompt.startswith("Rule:")
    assert "Cards:" in formatted.prompt
    assert formatted.prompt.rstrip().endswith("Answer:")
    assert formatted.target.startswith("<analysis>")
    assert "</analysis>" in formatted.target
    assert "<final>" in formatted.target
    assert "</final>" in formatted.target
    assert formatted.metadata["rule_name"] == rule.name
    assert formatted.metadata["response_type"] == rule.response_type.value


def test_dataset_builder_creates_expected_sizes():
    config = dataset.TaskDatasetConfig(
        train_size=10,
        val_size=4,
        id_test_size=3,
        ood_test_size=2,
        seed=42,
        ood_categories=("new_colors", "length_shift"),
    )
    bundle = dataset.build_task_datasets(config)
    assert len(bundle.train.formatted) == 10
    assert len(bundle.val.formatted) == 4
    assert len(bundle.id_test.formatted) == 3
    assert set(bundle.ood.keys()) == {"new_colors", "length_shift"}
    assert len(bundle.ood["new_colors"].formatted) == 2
    assert len(bundle.ood["length_shift"].formatted) == 2
    # Ensure length shift actually increases cards
    short_cards = bundle.train.raw[0].cards
    long_cards = bundle.ood["length_shift"].raw[0].cards
    assert len(long_cards) >= len(short_cards)


def test_to_hf_grpo_dataset_contains_required_columns():
    try:
        import datasets as _  # noqa: F401
    except ImportError:
        return

    config = dataset.TaskDatasetConfig(
        train_size=0, val_size=0, id_test_size=2, ood_test_size=0, seed=0
    )
    bundle = dataset.build_task_datasets(config)
    hf = bundle.id_test.to_hf_grpo_dataset()
    assert set(hf.column_names) == {"prompt", "answer", "response_type", "classification_labels"}
    row = hf[0]
    assert isinstance(row["prompt"], str)
    assert row["answer"] is not None
    assert row["response_type"] in ("numeric", "classification")


def test_classification_rule_uses_total_sum_and_validates():
    rule = rules.OOD_RULE_FAMILIES["classification"][0]
    cards = [
        rules.Card(color=rules.Color.BLUE, value=4),
        rules.Card(color=rules.Color.GREEN, value=7),
    ]
    result = rule.evaluate(cards)
    assert result.total == 11
    assert result.classification == "BIG"

    ex = generators.GeneratedExample(
        rule=rule,
        rule_text="Return BIG when the sum exceeds 10; otherwise return SMALL.",
        cards=list(cards),
        result=result,
        paraphrased=True,
        split="ood_classification",
    )
    sample = formatting.format_example(ex)
    assert sample.metadata["answer"] == "BIG"
    validate_sample(sample)

    bad = formatting.format_example(ex)
    bad.metadata["answer"] = "SMALL"
    try:
        validate_sample(bad)
        assert False, "expected ValidationError"
    except ValidationError:
        pass
