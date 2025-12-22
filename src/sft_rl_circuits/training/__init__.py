"""
Training and evaluation utilities.
"""

from .evaluation import (
    AnswerParser,
    AnswerPrefixParser,
    EvalConfig,
    EvalResults,
    GenerationConfig,
    OutputTagParser,
    SplitMetrics,
    compute_generalization_gaps,
    evaluate_model_on_id,
    evaluate_model_on_ood,
    evaluate_model_on_task,
    evaluate_split,
)
from .rewards import (
    RewardResult,
    RewardWeights,
    make_trl_grpo_reward_fn,
    score_answer_output,
    score_answer_outputs,
)

__all__ = [
    "AnswerParser",
    "AnswerPrefixParser",
    "OutputTagParser",
    "EvalConfig",
    "EvalResults",
    "GenerationConfig",
    "SplitMetrics",
    "compute_generalization_gaps",
    "evaluate_model_on_id",
    "evaluate_model_on_ood",
    "evaluate_model_on_task",
    "evaluate_split",
    "RewardResult",
    "RewardWeights",
    "make_trl_grpo_reward_fn",
    "score_answer_output",
    "score_answer_outputs",
]
