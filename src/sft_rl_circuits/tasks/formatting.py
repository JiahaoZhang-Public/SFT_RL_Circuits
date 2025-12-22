"""
Utilities to render structured task examples into plain-text prompts for GPT-2.

Output contract (used for SFT, RL, and evaluation):
Model responses must contain:

<analysis>
...
</analysis>
<final>
ANSWER
</final>

Only the content inside `<final>...</final>` is scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

from . import generators, rules


ANSWER_CUE = "Answer:"
ANALYSIS_OPEN = "<analysis>"
ANALYSIS_CLOSE = "</analysis>"
FINAL_OPEN = "<final>"
FINAL_CLOSE = "</final>"


def build_output_format_instructions(
    *, response_type: rules.ResponseType, classification_labels: Optional[Sequence[str]] = None
) -> str:
    if response_type == rules.ResponseType.NUMERIC:
        task_type = "NUMERIC"
        type_hint = "an integer"
    else:
        task_type = "CLASSIFICATION"
        label_hint = (
            " / ".join(classification_labels) if classification_labels else "one of the labels"
        )
        type_hint = f"one of: {label_hint}"

    contract = (
        "Output format (must match exactly):\n"
        f"{ANALYSIS_OPEN}\n"
        "N/A\n"
        f"{ANALYSIS_CLOSE}\n"
        f"{FINAL_OPEN}\n"
        "ANSWER\n"
        f"{FINAL_CLOSE}\n"
    )
    return (
        f"Task type: {task_type}\n"
        f"Answer type: {type_hint}\n"
        f"{contract}"
        "Only put the answer inside <final> (no extra text)."
    )


def format_cards(cards: Iterable[rules.Card]) -> str:
    return "\n".join(f"{card.color.value} {card.value}" for card in cards)


@dataclass
class FormattedExample:
    prompt: str
    target: str
    metadata: Dict[str, object]


def build_prompt(rule_text: str, cards: Iterable[rules.Card]) -> str:
    card_block = format_cards(cards)
    return f"Rule: {rule_text}\nCards:\n{card_block}\n\n"


def format_example(example: generators.GeneratedExample) -> FormattedExample:
    base_prompt = build_prompt(example.rule_text, example.cards)
    labels = (
        [example.rule.classification.above_label, example.rule.classification.below_label]
        if example.rule.classification
        else None
    )
    prompt = (
        base_prompt
        + build_output_format_instructions(
            response_type=example.rule.response_type, classification_labels=labels
        )
        + "\n\n"
        + f"{ANSWER_CUE}\n"
    )
    target = (
        f"{ANALYSIS_OPEN}\n"
        "N/A\n"
        f"{ANALYSIS_CLOSE}\n"
        f"{FINAL_OPEN}\n"
        f"{example.answer_text()}\n"
        f"{FINAL_CLOSE}\n"
    )
    metadata = example.to_dict()
    return FormattedExample(prompt=prompt, target=target, metadata=metadata)


def format_batch(examples: Iterable[generators.GeneratedExample]) -> List[FormattedExample]:
    return [format_example(example) for example in examples]
