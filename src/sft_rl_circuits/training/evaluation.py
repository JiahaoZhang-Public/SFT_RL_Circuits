"""
Evaluation utilities for the rule-based scoring task.

The API follows a three-layer design:
1) Per-example evaluation inside `evaluate_split`.
2) Split-level aggregation into `SplitMetrics`.
3) Bundle-level aggregation into `EvalResults` with generalization gaps.

Validity semantics:
- Numeric tasks: outputs are valid only if we can parse an integer.
- Classification tasks: outputs are valid only if they match an expected label (e.g., BIG/SMALL).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict, Union

try:
    import torch
except ImportError:
    torch = None  # type: ignore

from .output_contract import FINAL_CLOSE_TOKEN, final_close_token_id


@dataclass
class GenerationConfig:
    max_new_tokens: int = 128
    do_sample: bool = False
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    stop_tokens: Optional[List[str]] = None

    def to_generate_kwargs(self) -> Dict[str, object]:
        kwargs: Dict[str, object] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
        }
        if self.top_k is not None:
            kwargs["top_k"] = self.top_k
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        return kwargs


class AnswerParser(abc.ABC):
    @abc.abstractmethod
    def parse(self, raw_output: str) -> Tuple[bool, Optional[object]]:
        """
        Convert a raw decoded string into a structured answer.

        Returns
        -------
        is_valid : bool
            Whether the output could be parsed.
        parsed_answer : Optional[object]
            Parsed answer object if valid, else None.
        """
        raise NotImplementedError


ANALYSIS_OPEN = "<analysis>"
ANALYSIS_CLOSE = "</analysis>"
FINAL_OPEN = "<final>"
FINAL_CLOSE = "</final>"


def _extract_single_tag_content(
    text: str, *, open_tag: str, close_tag: str, require_single_line: bool = True
) -> Tuple[bool, Optional[str]]:
    """
    Extract exactly one tag pair content. Treat missing/multiple/malformed tags as invalid.
    """
    pattern = re.compile(
        rf"{re.escape(open_tag)}(.*?){re.escape(close_tag)}", flags=re.DOTALL | re.IGNORECASE
    )
    matches = pattern.findall(text)
    if len(matches) != 1:
        return False, None

    content = matches[0]
    # Keep only non-empty lines.
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return False, None
    if require_single_line and len(lines) != 1:
        return False, None
    return True, lines[0] if require_single_line else "\n".join(lines)


class OutputTagParser(AnswerParser):
    """
    Parser for the stable output contract:

    <analysis>...</analysis>
    <final>ANSWER</final>

    Only extracts from <final>; missing/malformed tags are treated as invalid.
    """

    _int_pattern = re.compile(r"^[+-]?\d+$")

    def parse(self, raw_output: str) -> Tuple[bool, Optional[object]]:
        # Many callers (HF generate / TRL adapters) operate on decoded strings that include
        # the original prompt. Our prompts also contain literal tag strings in the *instructions*.
        # To avoid confusing prompt instructions with the model response, try to isolate the
        # response region by cutting after the prompt's instruction anchor, then after the first
        # "Answer:" cue that follows it.
        anchor = "Only put the answer inside <final> (no extra text)."
        anchor_idx = raw_output.rfind(anchor)
        candidate = raw_output[anchor_idx + len(anchor) :] if anchor_idx != -1 else raw_output

        cue = "Answer:"
        cue_idx = candidate.lower().find(cue.lower())
        if cue_idx != -1:
            candidate = candidate[cue_idx + len(cue) :]

        # Require the analysis tag pair to be present (even if it's N/A).
        ok_analysis, _ = _extract_single_tag_content(
            candidate, open_tag=ANALYSIS_OPEN, close_tag=ANALYSIS_CLOSE, require_single_line=False
        )
        if not ok_analysis:
            return False, None

        ok_final, final_text = _extract_single_tag_content(
            candidate, open_tag=FINAL_OPEN, close_tag=FINAL_CLOSE, require_single_line=True
        )
        if not ok_final or final_text is None:
            return False, None

        final_text = final_text.strip()
        if not final_text:
            return False, None
        if self._int_pattern.match(final_text):
            try:
                return True, int(final_text)
            except ValueError:
                return False, None
        return True, final_text


@dataclass
class SplitMetrics:
    split_name: str
    n_examples: int
    accuracy: float
    format_validity: float


@dataclass
class EvalResults:
    split_metrics: Dict[str, SplitMetrics]
    generalization_gaps: Dict[str, float] = field(default_factory=dict)


class ExampleEvalRecord(TypedDict, total=False):
    split: str
    index: int
    prompt: str
    raw_output: str
    parsed_ok: bool
    parsed_answer: Optional[Union[int, str]]
    expected_answer: Optional[Union[int, str]]
    response_type: Optional[str]
    classification_labels: Optional[Sequence[object]]
    format_valid: bool
    correct: bool
    metadata: Dict[str, object]


def _compact_metadata(metadata: Dict[str, object]) -> Dict[str, object]:
    """
    Keep eval artifacts readable by excluding large intermediates.
    """
    keep = (
        "rule_name",
        "rule_text",
        "cards",
        "answer",
        "response_type",
        "classification_labels",
        "paraphrased",
        "split",
    )
    return {k: metadata[k] for k in keep if k in metadata}


def _canonicalize_answer(value: object) -> object:
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value.upper()
    return value


def _is_semantically_valid(
    parsed: object,
    response_type: Optional[str],
    expected_answer: object,
    allowed_labels: Optional[Sequence[object]],
) -> bool:
    if response_type == "numeric":
        return isinstance(parsed, int)
    if response_type == "classification":
        if not isinstance(parsed, str) and not isinstance(parsed, int):
            return False
        parsed_canon = _canonicalize_answer(parsed)
        if allowed_labels:
            label_set = {_canonicalize_answer(label) for label in allowed_labels}
            return parsed_canon in label_set
        expected = _canonicalize_answer(expected_answer)
        return isinstance(expected, (str, int)) and parsed_canon == expected
    return parsed is not None


def _get_prompt(ex: object) -> str:
    if hasattr(ex, "prompt"):
        return ex.prompt
    if isinstance(ex, dict) and "prompt" in ex:
        return ex["prompt"]
    raise ValueError("Example is missing a 'prompt' field.")


def _get_metadata(ex: object) -> Dict[str, object]:
    if hasattr(ex, "metadata"):
        return getattr(ex, "metadata")
    if isinstance(ex, dict) and "metadata" in ex:
        return ex["metadata"]
    raise ValueError(
        "Example is missing 'metadata'; ensure formatted examples are passed to evaluation."
    )


def _decode_outputs(outputs, tokenizer) -> List[str]:
    # Already decoded strings.
    if isinstance(outputs, list) and outputs and isinstance(outputs[0], str):
        return outputs
    if torch is None:
        raise RuntimeError("Torch is required for decoding non-string outputs.")
    if hasattr(outputs, "to") and hasattr(outputs, "cpu"):
        outputs = outputs.cpu()
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def _apply_stop_tokens(
    texts: List[str], stop_tokens: Optional[List[str]], prompts: Optional[Sequence[str]] = None
) -> List[str]:
    if not stop_tokens:
        return texts
    cleaned: List[str] = []
    for idx_text, text in enumerate(texts):
        prefix = ""
        if prompts is not None:
            prompt = prompts[idx_text]
            if text.startswith(prompt):
                prefix = prompt
                suffix = text[len(prompt) :]
            else:
                suffix = text
        else:
            suffix = text

        # Find the earliest position of any stop token
        earliest_stop_idx = None
        for stop in stop_tokens:
            stop_idx = suffix.find(stop)
            if stop_idx != -1:
                if earliest_stop_idx is None or stop_idx < earliest_stop_idx:
                    earliest_stop_idx = stop_idx

        if earliest_stop_idx is not None:
            truncated_suffix = suffix[:earliest_stop_idx]
        else:
            truncated_suffix = suffix
        cleaned.append(prefix + truncated_suffix)
    return cleaned


def _generate_text(
    model,
    tokenizer,
    prompts: Sequence[str],
    gen_config: GenerationConfig,
    device: str,
    *,
    max_length: Optional[int] = None,
) -> List[str]:
    gen_kwargs = gen_config.to_generate_kwargs()
    # Prefer stopping on the atomic `</final>` token if it exists in the tokenizer.
    final_id = final_close_token_id(tokenizer)
    if final_id is not None:
        eos_ids: List[int] = [final_id]
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and eos not in eos_ids:
            eos_ids.append(int(eos))
        gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

    max_prompt_length: Optional[int] = None
    if max_length is not None:
        max_prompt_length = max(1, int(max_length) - int(gen_config.max_new_tokens))

    if max_prompt_length is not None:
        # Ensure prompt + generated tokens stays within `max_length` by truncating prompts.
        prompt_enc = tokenizer(
            list(prompts),
            padding=False,
            truncation=True,
            max_length=max_prompt_length,
            return_tensors=None,
        )
        prompts = tokenizer.batch_decode(prompt_enc["input_ids"], skip_special_tokens=True)

    # If torch is unavailable or the model opts into text-only generation, call generate with raw prompts.
    if getattr(model, "text_only_generate", False) or torch is None:
        outputs = model.generate(prompts, **gen_kwargs)
        # Fallback: if eos didn't fire, truncate after the first `</final>` occurrence (inclusive).
        cleaned = _apply_stop_tokens(outputs, gen_config.stop_tokens, prompts)
        return [_truncate_after_final_close(text, prompt) for text, prompt in zip(cleaned, prompts)]

    inputs = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=max_prompt_length is not None,
        max_length=max_prompt_length,
    )
    if device and hasattr(inputs, "to"):
        inputs = inputs.to(device)
    output_ids = model.generate(**inputs, **gen_kwargs)
    decoded = _decode_outputs(output_ids, tokenizer)
    cleaned = _apply_stop_tokens(decoded, gen_config.stop_tokens, prompts)
    return [_truncate_after_final_close(text, prompt) for text, prompt in zip(cleaned, prompts)]


def _truncate_after_final_close(text: str, prompt: str) -> str:
    """
    String-level fallback to stop after `</final>` (inclusive).

    We only search in the generated suffix to avoid matching the prompt instructions.
    """
    suffix = text[len(prompt) :] if text.startswith(prompt) else text
    idx = suffix.find(FINAL_CLOSE_TOKEN)
    if idx == -1:
        return text
    end = idx + len(FINAL_CLOSE_TOKEN)
    if text.startswith(prompt):
        return prompt + suffix[:end]
    return suffix[:end]


def evaluate_split(
    model,
    tokenizer,
    examples: Sequence[object],
    parser: AnswerParser,
    split_name: str,
    *,
    generation_config: GenerationConfig,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples: Optional[int] = None,
    device: Optional[str] = None,
) -> SplitMetrics:
    if max_examples is not None:
        examples = examples[:max_examples]

    total = len(examples)
    if total == 0:
        return SplitMetrics(split_name=split_name, n_examples=0, accuracy=0.0, format_validity=0.0)

    correct = 0
    valid = 0
    batch_size = max(1, int(batch_size))
    if device is None:
        device = str(getattr(model, "device", "cpu"))

    for start in range(0, total, batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_get_prompt(ex) for ex in batch]
        model_outputs = _generate_text(
            model, tokenizer, prompts, generation_config, device, max_length=max_length
        )
        for ex, raw_output in zip(batch, model_outputs):
            metadata = _get_metadata(ex)
            is_valid, parsed = parser.parse(raw_output)
            response_type = metadata.get("response_type")
            expected = metadata.get("answer")
            labels = metadata.get("classification_labels")
            if is_valid and _is_semantically_valid(parsed, response_type, expected, labels):
                valid += 1
                expected_canon = _canonicalize_answer(expected)
                parsed_canonical = _canonicalize_answer(parsed)
                if parsed_canonical == expected_canon:
                    correct += 1

    accuracy = correct / total
    format_validity = valid / total
    return SplitMetrics(
        split_name=split_name, n_examples=total, accuracy=accuracy, format_validity=format_validity
    )


def evaluate_split_with_outputs(
    model,
    tokenizer,
    examples: Sequence[object],
    parser: AnswerParser,
    split_name: str,
    *,
    generation_config: GenerationConfig,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples: Optional[int] = None,
    device: Optional[str] = None,
) -> Tuple[SplitMetrics, List[ExampleEvalRecord]]:
    if max_examples is not None:
        examples = examples[:max_examples]

    total = len(examples)
    if total == 0:
        return (
            SplitMetrics(split_name=split_name, n_examples=0, accuracy=0.0, format_validity=0.0),
            [],
        )

    correct = 0
    valid = 0
    records: List[ExampleEvalRecord] = []
    batch_size = max(1, int(batch_size))
    if device is None:
        device = str(getattr(model, "device", "cpu"))

    for start in range(0, total, batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_get_prompt(ex) for ex in batch]
        model_outputs = _generate_text(
            model, tokenizer, prompts, generation_config, device, max_length=max_length
        )
        for offset, (ex, raw_output) in enumerate(zip(batch, model_outputs)):
            metadata = _get_metadata(ex)
            is_valid, parsed = parser.parse(raw_output)
            response_type = metadata.get("response_type")
            expected = metadata.get("answer")
            labels = metadata.get("classification_labels")
            format_valid = bool(
                is_valid and _is_semantically_valid(parsed, response_type, expected, labels)
            )
            is_correct = bool(
                format_valid and _canonicalize_answer(parsed) == _canonicalize_answer(expected)
            )
            if format_valid:
                valid += 1
            if is_correct:
                correct += 1

            record: ExampleEvalRecord = {
                "split": split_name,
                "index": start + offset,
                "prompt": _get_prompt(ex),
                "raw_output": raw_output,
                "parsed_ok": bool(is_valid),
                "parsed_answer": parsed if isinstance(parsed, (int, str)) else None,
                "expected_answer": expected if isinstance(expected, (int, str)) else None,
                "response_type": str(response_type) if response_type is not None else None,
                "classification_labels": labels if isinstance(labels, Sequence) else None,
                "format_valid": format_valid,
                "correct": is_correct,
                "metadata": _compact_metadata(metadata),
            }
            records.append(record)

    accuracy = correct / total
    format_validity = valid / total
    return (
        SplitMetrics(
            split_name=split_name,
            n_examples=total,
            accuracy=accuracy,
            format_validity=format_validity,
        ),
        records,
    )


def compute_generalization_gaps(
    split_metrics: Dict[str, SplitMetrics],
    id_split_name: str = "id_test",
) -> Dict[str, float]:
    if id_split_name not in split_metrics:
        return {}
    id_acc = split_metrics[id_split_name].accuracy
    return {
        name: id_acc - metrics.accuracy
        for name, metrics in split_metrics.items()
        if name != id_split_name
    }


def evaluate_model_on_task(
    model,
    tokenizer,
    dataset_bundle,
    parser: AnswerParser,
    *,
    generation_config: Optional[GenerationConfig] = None,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples_per_split: Optional[int] = None,
    splits_to_eval: Optional[Tuple[str, ...]] = None,
    device: Optional[str] = None,
) -> EvalResults:
    generation_config = generation_config or GenerationConfig()
    split_metrics: Dict[str, SplitMetrics] = {}

    # Collect splits from bundle. Expected attributes: id_test, ood (dict of splits).
    candidate_splits: List[Tuple[str, Sequence[object]]] = []
    if hasattr(dataset_bundle, "id_test"):
        candidate_splits.append(("id_test", dataset_bundle.id_test.formatted))
    if hasattr(dataset_bundle, "ood"):
        for name, split in dataset_bundle.ood.items():
            candidate_splits.append((f"ood_{name}", split.formatted))

    if splits_to_eval is not None:
        allowed = set(splits_to_eval)
        candidate_splits = [(name, data) for name, data in candidate_splits if name in allowed]

    for split_name, split_examples in candidate_splits:
        split_metrics[split_name] = evaluate_split(
            model=model,
            tokenizer=tokenizer,
            examples=split_examples,
            parser=parser,
            split_name=split_name,
            generation_config=generation_config,
            max_length=max_length,
            batch_size=batch_size,
            max_examples=max_examples_per_split,
            device=device,
        )

    gaps = compute_generalization_gaps(split_metrics, id_split_name="id_test")
    return EvalResults(split_metrics=split_metrics, generalization_gaps=gaps)


def evaluate_model_on_task_with_outputs(
    model,
    tokenizer,
    dataset_bundle,
    parser: AnswerParser,
    *,
    generation_config: Optional[GenerationConfig] = None,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples_per_split: Optional[int] = None,
    splits_to_eval: Optional[Tuple[str, ...]] = None,
    device: Optional[str] = None,
) -> Tuple[EvalResults, Dict[str, List[ExampleEvalRecord]]]:
    generation_config = generation_config or GenerationConfig()
    split_metrics: Dict[str, SplitMetrics] = {}
    outputs_by_split: Dict[str, List[ExampleEvalRecord]] = {}

    candidate_splits: List[Tuple[str, Sequence[object]]] = []
    if hasattr(dataset_bundle, "id_test"):
        candidate_splits.append(("id_test", dataset_bundle.id_test.formatted))
    if hasattr(dataset_bundle, "ood"):
        for name, split in dataset_bundle.ood.items():
            candidate_splits.append((f"ood_{name}", split.formatted))

    if splits_to_eval is not None:
        allowed = set(splits_to_eval)
        candidate_splits = [(name, data) for name, data in candidate_splits if name in allowed]

    for split_name, split_examples in candidate_splits:
        metrics, records = evaluate_split_with_outputs(
            model=model,
            tokenizer=tokenizer,
            examples=split_examples,
            parser=parser,
            split_name=split_name,
            generation_config=generation_config,
            max_length=max_length,
            batch_size=batch_size,
            max_examples=max_examples_per_split,
            device=device,
        )
        split_metrics[split_name] = metrics
        outputs_by_split[split_name] = records

    gaps = compute_generalization_gaps(split_metrics, id_split_name="id_test")
    return EvalResults(split_metrics=split_metrics, generalization_gaps=gaps), outputs_by_split


def evaluate_model_on_id(
    model,
    tokenizer,
    dataset_bundle,
    parser: AnswerParser,
    id_split_name: str = "id_test",
    *,
    generation_config: Optional[GenerationConfig] = None,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples: Optional[int] = None,
    device: Optional[str] = None,
) -> EvalResults:
    """
    Evaluate only the in-distribution test split.

    Returns an EvalResults containing a single split metric (by default, "id_test").
    """
    generation_config = generation_config or GenerationConfig()
    if not hasattr(dataset_bundle, "id_test"):
        raise ValueError("Dataset bundle is missing required attribute 'id_test'.")
    split = getattr(dataset_bundle, "id_test")
    metrics = evaluate_split(
        model=model,
        tokenizer=tokenizer,
        examples=split.formatted,
        parser=parser,
        split_name=id_split_name,
        generation_config=generation_config,
        max_length=max_length,
        batch_size=batch_size,
        max_examples=max_examples,
        device=device,
    )
    split_metrics = {id_split_name: metrics}
    gaps = compute_generalization_gaps(split_metrics, id_split_name=id_split_name)
    return EvalResults(split_metrics=split_metrics, generalization_gaps=gaps)


def evaluate_model_on_ood(
    model,
    tokenizer,
    dataset_bundle,
    parser: AnswerParser,
    *,
    generation_config: Optional[GenerationConfig] = None,
    max_length: Optional[int] = None,
    batch_size: int = 16,
    max_examples_per_split: Optional[int] = None,
    splits_to_eval: Optional[Tuple[str, ...]] = None,
    device: Optional[str] = None,
) -> EvalResults:
    """
    Evaluate only OOD splits.

    Returns an EvalResults with metrics for each OOD split (keys prefixed with "ood_").
    Generalization gaps are empty because the ID reference split is not included.
    """
    generation_config = generation_config or GenerationConfig()
    if not hasattr(dataset_bundle, "ood"):
        raise ValueError("Dataset bundle is missing required attribute 'ood'.")
    ood_splits = getattr(dataset_bundle, "ood")
    split_metrics: Dict[str, SplitMetrics] = {}
    for name, split in ood_splits.items():
        split_name = f"ood_{name}"
        if splits_to_eval is not None and split_name not in set(splits_to_eval):
            continue
        split_metrics[split_name] = evaluate_split(
            model=model,
            tokenizer=tokenizer,
            examples=split.formatted,
            parser=parser,
            split_name=split_name,
            generation_config=generation_config,
            max_length=max_length,
            batch_size=batch_size,
            max_examples=max_examples_per_split,
            device=device,
        )
    return EvalResults(split_metrics=split_metrics, generalization_gaps={})


# Backwards-compatible alias for older code/tests.
AnswerPrefixParser = OutputTagParser
