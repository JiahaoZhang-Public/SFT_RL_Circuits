"""
Simple SFT training loop built on Hugging Face Trainer.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Sequence

import inspect
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from ..config.training_config import SFTConfig
from ..tasks.dataset import TaskDatasetBundle
from .evaluation import (
    OutputTagParser,
    evaluate_model_on_id,
    evaluate_model_on_task,
    evaluate_model_on_task_with_outputs,
)
from .output_contract import ensure_output_contract_tokens
from .tokenization import TokenizedExample, collate_tokenized, tokenize_formatted_example


class TokenizedDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[object],
        tokenizer,
        max_length: int,
        mask_prompt_loss: bool,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prompt_loss = mask_prompt_loss

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> TokenizedExample:
        ex = self.examples[idx]
        return tokenize_formatted_example(
            example=ex,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            mask_prompt_loss=self.mask_prompt_loss,
        )


def _ensure_pad_token(tokenizer, model):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def build_datasets_for_sft(
    bundle: TaskDatasetBundle,
    tokenizer,
    cfg: SFTConfig,
):
    train_ds = TokenizedDataset(
        bundle.train.formatted,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        mask_prompt_loss=cfg.mask_prompt_loss,
    )
    val_ds = TokenizedDataset(
        bundle.val.formatted,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        mask_prompt_loss=cfg.mask_prompt_loss,
    )
    return train_ds, val_ds


def _build_training_args(cfg: SFTConfig) -> TrainingArguments:
    kwargs = {
        "output_dir": cfg.output_dir,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "max_steps": cfg.max_steps,
        "logging_steps": cfg.logging_steps,
        "eval_steps": cfg.eval_steps,
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "evaluation_strategy": "steps",
        "save_strategy": "steps",
        "logging_strategy": "steps",
        # Keep W&B logging enabled without exposing extra config knobs here.
        "report_to": ["wandb"],
        "run_name": cfg.run_name,
    }
    supported = set(inspect.signature(TrainingArguments).parameters)
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in supported}
    args = TrainingArguments(**filtered_kwargs)
    # If fields were filtered out, best-effort set attributes when available.
    for name in (
        "evaluation_strategy",
        "save_strategy",
        "logging_strategy",
        "report_to",
        "run_name",
    ):
        if name in kwargs and hasattr(args, name):
            setattr(args, name, kwargs[name])
    return args


def _build_collate_fn(pad_token_id: int):
    def collate(batch: Sequence[TokenizedExample]) -> Dict[str, torch.Tensor]:
        return collate_tokenized(batch, pad_token_id=pad_token_id)

    return collate


def run_sft(
    cfg: SFTConfig,
    bundle: TaskDatasetBundle,
    tokenizer=None,
    model=None,
):
    """
    Run supervised fine-tuning on the provided dataset bundle.
    """
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    model = model or AutoModelForCausalLM.from_pretrained(cfg.model_name_or_path)
    _ensure_pad_token(tokenizer, model)
    ensure_output_contract_tokens(tokenizer, model=model)

    train_ds, val_ds = build_datasets_for_sft(bundle, tokenizer, cfg)
    training_args = _build_training_args(cfg)
    pad_token_id = tokenizer.pad_token_id
    data_collator = _build_collate_fn(pad_token_id)

    parser = OutputTagParser()
    generation_config = cfg.generation_config
    eval_splits = cfg.eval_splits_to_eval
    if eval_splits is None:
        eval_splits = ("id_test",)
    eval_max_examples = cfg.eval_max_examples_per_split
    eval_batch_size = max(1, int(cfg.eval_batch_size))
    eval_save_outputs = bool(cfg.eval_save_outputs)

    def _save_eval_outputs(step: int, outputs_by_split) -> None:
        base_dir = cfg.eval_save_outputs_dir or os.path.join(cfg.output_dir, "eval")
        step_dir = os.path.join(base_dir, f"step_{step:07d}")
        os.makedirs(step_dir, exist_ok=True)
        for split_name, records in outputs_by_split.items():
            path = os.path.join(step_dir, f"{split_name}.jsonl")
            with open(path, "w") as f:
                for record in records:
                    json.dump(record, f, ensure_ascii=False)
                    f.write("\n")

    trainer_ref: Dict[str, object] = {}

    def compute_metrics(_) -> Dict[str, float]:
        trainer_obj = trainer_ref.get("trainer")
        if trainer_obj is not None and hasattr(trainer_obj, "is_world_process_zero"):
            if not bool(trainer_obj.is_world_process_zero()):
                return {}

        if eval_save_outputs:
            results, outputs_by_split = evaluate_model_on_task_with_outputs(
                model=model,
                tokenizer=tokenizer,
                dataset_bundle=bundle,
                parser=parser,
                generation_config=generation_config,
                max_length=cfg.max_length,
                batch_size=eval_batch_size,
                max_examples_per_split=eval_max_examples,
                splits_to_eval=tuple(eval_splits),
            )
            step = 0
            if trainer_obj is not None and hasattr(trainer_obj, "state"):
                step = int(getattr(trainer_obj.state, "global_step", 0))
            should_save = True
            if trainer_obj is not None and hasattr(trainer_obj, "is_world_process_zero"):
                should_save = bool(trainer_obj.is_world_process_zero())
            if should_save:
                _save_eval_outputs(step, outputs_by_split)
        else:
            if cfg.eval_splits_to_eval is None:
                results = evaluate_model_on_id(
                    model=model,
                    tokenizer=tokenizer,
                    dataset_bundle=bundle,
                    parser=parser,
                    generation_config=generation_config,
                    max_length=cfg.max_length,
                    batch_size=eval_batch_size,
                    max_examples=eval_max_examples,
                )
            else:
                results = evaluate_model_on_task(
                    model=model,
                    tokenizer=tokenizer,
                    dataset_bundle=bundle,
                    parser=parser,
                    generation_config=generation_config,
                    max_length=cfg.max_length,
                    batch_size=eval_batch_size,
                    max_examples_per_split=eval_max_examples,
                    splits_to_eval=tuple(eval_splits),
                )

        metrics: Dict[str, float] = {}
        for name, m in results.split_metrics.items():
            metrics[f"{name}_acc"] = m.accuracy
            metrics[f"{name}_valid"] = m.format_validity
        return metrics

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer_ref["trainer"] = trainer

    trainer.train()
    trainer.save_model(cfg.output_dir)
    if hasattr(tokenizer, "save_pretrained") and bool(trainer.is_world_process_zero()):
        tokenizer.save_pretrained(cfg.output_dir)
    return trainer
