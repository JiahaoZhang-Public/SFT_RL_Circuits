from transformers import AutoTokenizer

from sft_rl_circuits.training.output_contract import FINAL_CLOSE_TOKEN, add_output_special_tokens
from sft_rl_circuits.training.tokenization import tokenize_formatted_example


class DummyExample:
    def __init__(self, prompt: str, target: str):
        self.prompt = prompt
        self.target = target
        self.metadata = {}


def test_prompt_tokens_are_masked():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    add_output_special_tokens(tokenizer)
    ex = DummyExample(
        prompt="Rule: Add\nCards:\nRED 1\n\nAnswer:\n",
        target="<analysis>\nN/A\n</analysis>\n<final>\n5\n</final>\n",
    )
    tok = tokenize_formatted_example(
        example=ex,
        tokenizer=tokenizer,
        max_length=32,
        pad_to_max_length=False,
        mask_prompt_loss=True,
    )
    # Labels for prompt portion should be -100.
    prompt_ids = tokenizer(ex.prompt, add_special_tokens=False)["input_ids"]
    assert tok.labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
    # The target format tokens should be unmasked (at least one </final> occurrence).
    final_id = tokenizer.convert_tokens_to_ids(FINAL_CLOSE_TOKEN)
    positions = [i for i, t in enumerate(tok.input_ids) if t == final_id]
    assert positions, "expected </final> token id to appear in tokenized input"
    assert any(tok.labels[i] != -100 for i in positions)


def test_no_masking_when_disabled():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    add_output_special_tokens(tokenizer)
    ex = DummyExample(
        prompt="Rule: Add\nCards:\nRED 1\n\nAnswer:\n",
        target="<analysis>\nN/A\n</analysis>\n<final>\n5\n</final>\n",
    )
    tok = tokenize_formatted_example(
        example=ex,
        tokenizer=tokenizer,
        max_length=32,
        pad_to_max_length=False,
        mask_prompt_loss=False,
    )
    # Even if mask_prompt_loss is disabled, we still force loss to start at `<analysis>`.
    assert any(label == -100 for label in tok.labels)
