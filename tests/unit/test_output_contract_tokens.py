from transformers import AutoTokenizer

from sft_rl_circuits.training.output_contract import (
    FINAL_CLOSE_TOKEN,
    OUTPUT_SPECIAL_TOKENS,
    add_output_special_tokens,
    tokenize_is_atomic,
)


def test_output_tags_are_atomic_tokens_after_registration():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    added = add_output_special_tokens(tokenizer)
    assert added >= 0
    for tok in OUTPUT_SPECIAL_TOKENS:
        assert tokenize_is_atomic(tokenizer, tok), f"{tok} is not atomic after add_special_tokens"
    assert tokenizer.convert_tokens_to_ids(FINAL_CLOSE_TOKEN) is not None
