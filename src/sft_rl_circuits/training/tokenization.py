"""
Tokenization and loss masking utilities for SFT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
from transformers import PreTrainedTokenizerBase

from ..tasks.formatting import FormattedExample
from .output_contract import OUTPUT_SPECIAL_TOKENS


@dataclass
class TokenizedExample:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]
    metadata: Dict[str, object]


def tokenize_formatted_example(
    example: FormattedExample,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    pad_to_max_length: bool,
    mask_prompt_loss: bool = True,
) -> TokenizedExample:
    """
    Tokenize a FormattedExample and mask losses so training starts at `<analysis>`.

    We want SFT to teach the model the *full output format*:
    `<analysis> ... </analysis> <final> ... </final>`, including the closing `</final>` stop token.
    """
    # Build a combined text: prompt + target (targets are fully structured and self-contained).
    combined = f"{example.prompt}{example.target}"
    encoded = tokenizer(
        combined,
        max_length=max_length,
        padding="max_length" if pad_to_max_length else False,
        truncation=True,
        return_attention_mask=True,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    labels = input_ids.copy()

    # Force loss to start at the target's `<analysis>` token.
    # Note: the prompt instructions also contain these tags, so we use the *last* occurrence.
    analysis_token = OUTPUT_SPECIAL_TOKENS[0]
    analysis_id = tokenizer.convert_tokens_to_ids(analysis_token)
    analysis_positions = [idx for idx, tok_id in enumerate(input_ids) if tok_id == analysis_id]
    if analysis_positions:
        loss_start = analysis_positions[-1]
        labels[:loss_start] = [-100] * loss_start
    elif mask_prompt_loss:
        # Fallback for cases where special tokens are not registered.
        prompt_ids = tokenizer(example.prompt, add_special_tokens=False)["input_ids"]
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

    return TokenizedExample(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        metadata=example.metadata,
    )


def collate_tokenized(
    batch: Sequence[TokenizedExample], pad_token_id: int
) -> Dict[str, torch.Tensor]:
    max_len = max(len(ex.input_ids) for ex in batch)
    input_ids, attention_mask, labels = [], [], []
    for ex in batch:
        pad_length = max_len - len(ex.input_ids)
        input_ids.append(ex.input_ids + [pad_token_id] * pad_length)
        attention_mask.append(ex.attention_mask + [0] * pad_length)
        labels.append(ex.labels + [-100] * pad_length)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
