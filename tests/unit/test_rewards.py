from sft_rl_circuits.training.rewards import (
    RewardWeights,
    make_trl_grpo_reward_fn,
    score_answer_output,
)


def test_numeric_invalid_output_has_zero_reward():
    metadata = {"answer": 5, "response_type": "numeric"}
    raw = "Rule: x\nCards:\n\nAnswer:\nAnswer: BIG"
    result = score_answer_output(
        raw, metadata, weights=RewardWeights(correct=1.0, format_valid=1.0)
    )
    assert result.format_valid is False
    assert result.correct is False
    assert result.reward == 0.0


def test_numeric_correct_output_rewards_correctness():
    metadata = {"answer": 7, "response_type": "numeric"}
    raw = "Rule: x\nCards:\n\nAnswer:\nAnswer: 7"
    result = score_answer_output(
        raw, metadata, weights=RewardWeights(correct=1.0, format_valid=0.0)
    )
    assert result.format_valid is True
    assert result.correct is True
    assert result.reward == 1.0


def test_classification_validity_uses_label_set():
    metadata = {
        "answer": "BIG",
        "response_type": "classification",
        "classification_labels": ["BIG", "SMALL"],
    }
    raw = "Rule: x\nCards:\n\nAnswer:\nAnswer: SMALL"
    result = score_answer_output(
        raw, metadata, weights=RewardWeights(correct=0.0, format_valid=1.0)
    )
    assert result.format_valid is True
    assert result.correct is False
    assert result.reward == 1.0


def test_classification_without_labels_validity_collapses_to_exact_match():
    metadata = {"answer": "BIG", "response_type": "classification", "classification_labels": None}
    raw = "Rule: x\nCards:\n\nAnswer:\nAnswer: SMALL"
    result = score_answer_output(
        raw, metadata, weights=RewardWeights(correct=0.0, format_valid=1.0)
    )
    assert result.format_valid is False
    assert result.correct is False
    assert result.reward == 0.0


def test_trl_grpo_reward_fn_returns_one_reward_per_completion():
    reward_fn = make_trl_grpo_reward_fn(weights=RewardWeights(correct=1.0, format_valid=0.0))
    prompts = ["Rule: x\nCards:\n\nAnswer:"]
    completions = [" 7"]
    rewards = reward_fn(
        prompts=prompts,
        completions=completions,
        completions_ids=None,
        trainer_state=None,
        answer=[7],
        response_type=["numeric"],
    )
    assert rewards == [1.0]


def test_trl_grpo_reward_fn_supports_chat_like_prompts():
    reward_fn = make_trl_grpo_reward_fn(weights=RewardWeights(correct=0.0, format_valid=1.0))
    prompts = [[{"role": "user", "content": "Rule: x\nCards:\n\nAnswer:"}]]
    completions = [[{"role": "assistant", "content": "Answer: BIG"}]]
    rewards = reward_fn(
        prompts=prompts,
        completions=completions,
        completions_ids=None,
        trainer_state=None,
        answer=["BIG"],
        response_type=["classification"],
        classification_labels=[["BIG", "SMALL"]],
    )
    assert rewards == [1.0]
