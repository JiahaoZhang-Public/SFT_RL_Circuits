"""
Policy wrappers for RL training starting from an SFT checkpoint.
"""

from __future__ import annotations

from typing import Tuple


def _ensure_pad_token(tokenizer, model) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def load_sft_policy(
    model_name: str,
    sft_checkpoint_dir: str,
    use_value_head: bool = True,
) -> Tuple[object, object]:
    """
    Load a causal LM from an SFT checkpoint and wrap it as a policy model.

    Returns
    -------
    (policy_model, tokenizer)
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "transformers is required to load policies; install transformers."
        ) from exc
    try:
        from trl import AutoModelForCausalLMWithValueHead
    except Exception:
        AutoModelForCausalLMWithValueHead = None  # type: ignore

    try:
        tokenizer = AutoTokenizer.from_pretrained(sft_checkpoint_dir)
        model_load_path = sft_checkpoint_dir
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_load_path = model_name

    policy_model: object
    if use_value_head and AutoModelForCausalLMWithValueHead is not None:
        policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(model_load_path)
    else:
        policy_model = AutoModelForCausalLM.from_pretrained(model_load_path)

    _ensure_pad_token(tokenizer, policy_model)
    return policy_model, tokenizer


__all__ = ["load_sft_policy"]
