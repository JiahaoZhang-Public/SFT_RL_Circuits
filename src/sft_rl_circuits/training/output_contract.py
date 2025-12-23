"""
Helpers for the structured output contract tokens.

We treat the tags as special tokens so models can learn them as atomic units and
use `</final>` as a reliable stopping signal during generation.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


OUTPUT_SPECIAL_TOKENS: Tuple[str, ...] = ("<analysis>", "</analysis>", "<final>", "</final>")
FINAL_CLOSE_TOKEN = "</final>"


def add_output_special_tokens(tokenizer) -> int:
    """
    Register output tags as `additional_special_tokens` on the tokenizer.

    Returns
    -------
    int
        Number of tokens added to the vocabulary.
    """
    existing = set(getattr(tokenizer, "additional_special_tokens", []) or [])
    to_add = [tok for tok in OUTPUT_SPECIAL_TOKENS if tok not in existing]
    if not to_add:
        return 0
    return int(tokenizer.add_special_tokens({"additional_special_tokens": to_add}))


def final_close_token_id(tokenizer) -> Optional[int]:
    """
    Return token id for `</final>` if present in the tokenizer vocab, else None.
    """
    if not hasattr(tokenizer, "convert_tokens_to_ids"):
        return None
    # Require atomic tokenization; otherwise convert_tokens_to_ids can be misleading.
    if not tokenize_is_atomic(tokenizer, FINAL_CLOSE_TOKEN):
        return None
    token_id = tokenizer.convert_tokens_to_ids(FINAL_CLOSE_TOKEN)
    if token_id is None:
        return None
    unk = getattr(tokenizer, "unk_token_id", None)
    if unk is not None and token_id == unk:
        return None
    return int(token_id)


def configure_model_for_final_eos(model, tokenizer) -> Optional[int]:
    """
    Configure `</final>` as an additional EOS for generation.

    Returns the `</final>` token id if available.
    """
    tok_id = final_close_token_id(tokenizer)
    if tok_id is None:
        return None

    # Keep the original EOS too.
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids: List[int] = []
    if isinstance(eos, int):
        eos_ids.append(int(eos))
    if tok_id not in eos_ids:
        eos_ids.append(tok_id)

    # Transformers allows eos_token_id to be an int or list[int].
    if hasattr(model, "generation_config"):
        model.generation_config.eos_token_id = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    if hasattr(model, "config"):
        model.config.eos_token_id = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    return tok_id


def ensure_output_contract_tokens(tokenizer, model=None) -> Optional[int]:
    """
    End-to-end helper:
    - add special tokens for tags
    - resize model embeddings if needed
    - configure `</final>` as EOS on the model

    Returns `</final>` token id (or None if unavailable).
    """
    added = add_output_special_tokens(tokenizer)
    if model is not None and added:
        if hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
    if model is not None:
        return configure_model_for_final_eos(model, tokenizer)
    return final_close_token_id(tokenizer)


def tokenize_is_atomic(tokenizer, token: str) -> bool:
    """
    Best-effort check that a token is treated atomically by the tokenizer.
    """
    if not hasattr(tokenizer, "tokenize"):
        return False
    pieces: Sequence[str] = tokenizer.tokenize(token)
    return len(pieces) == 1 and pieces[0] == token
