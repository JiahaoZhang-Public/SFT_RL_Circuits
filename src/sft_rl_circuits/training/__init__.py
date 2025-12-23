"""
Training and evaluation utilities.
"""

from .evaluation import (
    AnswerParser,
    AnswerPrefixParser,
    EvalConfig,
    EvalResults,
    ExampleEvalRecord,
    GenerationConfig,
    OutputTagParser,
    SplitMetrics,
    compute_generalization_gaps,
    evaluate_model_on_id,
    evaluate_model_on_ood,
    evaluate_model_on_task,
    evaluate_split,
    evaluate_model_on_task_with_outputs,
    evaluate_split_with_outputs,
)
from .output_contract import OUTPUT_SPECIAL_TOKENS, ensure_output_contract_tokens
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
    "ExampleEvalRecord",
    "GenerationConfig",
    "SplitMetrics",
    "compute_generalization_gaps",
    "evaluate_model_on_id",
    "evaluate_model_on_ood",
    "evaluate_model_on_task",
    "evaluate_split",
    "evaluate_model_on_task_with_outputs",
    "evaluate_split_with_outputs",
    "RewardResult",
    "RewardWeights",
    "make_trl_grpo_reward_fn",
    "score_answer_output",
    "score_answer_outputs",
    "OUTPUT_SPECIAL_TOKENS",
    "ensure_output_contract_tokens",
]
