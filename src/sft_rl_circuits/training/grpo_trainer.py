"""
Wrapper around TRL's GRPOTrainer for RL fine-tuning on the card-game task.

This module does not re-implement GRPO. It translates our project configs/data
into the interfaces expected by TRL.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from typing import Optional, Sequence

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from ..config.training_config import GRPOConfig as ProjectGRPOConfig
from ..tasks.dataset import TaskDatasetBundle
from .evaluation import (
    EvalConfig,
    OutputTagParser,
    evaluate_model_on_id,
    evaluate_model_on_task,
    evaluate_model_on_task_with_outputs,
)
from .output_contract import ensure_output_contract_tokens
from .rewards import RewardWeights, make_trl_grpo_reward_fn

try:
    from trl import GRPOConfig as TRLGRPOConfig
    from trl import GRPOTrainer
except Exception:  # pragma: no cover - optional dependency / import-time env checks
    TRLGRPOConfig = None  # type: ignore
    GRPOTrainer = None  # type: ignore


def _infer_world_size() -> int:
    for key in ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_NPROCS"):
        value = os.environ.get(key)
        if value:
            try:
                parsed = int(value)
                if parsed > 0:
                    return parsed
            except ValueError:
                continue
    return 1


def _lcm(a: int, b: int) -> int:
    if a <= 0 or b <= 0:
        raise ValueError("lcm expects positive integers.")
    return abs(a * b) // math.gcd(a, b)


def _ensure_pad_token(tokenizer, model) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def build_trl_grpo_args(cfg: ProjectGRPOConfig) -> "TRLGRPOConfig":
    """
    Translate `ProjectGRPOConfig` to TRL's `GRPOConfig`.

    Note: TRL's GRPOConfig performs environment checks in `__post_init__` (e.g. bf16 support),
    so we force `bf16=False`/`fp16=False` by default to keep CPU-only runs viable.
    """
    if TRLGRPOConfig is None:
        raise ImportError("trl is required for GRPO training; install `trl` to use GRPOTrainer.")

    gen = cfg.resolved_generation_config()

    # TRL requires `generation_batch_size` to be divisible by `num_generations`.
    # Its default `generation_batch_size` is: global_train_batch * steps_per_generation.
    # We keep the same baseline (using gradient_accumulation_steps) and round up to the
    # nearest LCM with num_generations so we never create partial prompt groups.
    world_size = _infer_world_size()
    default_generation_batch_size = (
        cfg.per_device_train_batch_size * world_size * max(1, cfg.gradient_accumulation_steps)
    )
    generation_batch_size = _lcm(default_generation_batch_size, cfg.group_size)

    kwargs = {
        "output_dir": cfg.output_dir,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "max_steps": cfg.max_steps,
        "warmup_steps": cfg.warmup_steps,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "report_to": list(cfg.report_to),
        "run_name": cfg.run_name,
        "eval_steps": cfg.eval_steps,
        # Keep eval driven by our own callback; TRL eval is optional.
        "eval_strategy": "no",
        # Avoid dtype/device errors on CPU-only setups.
        "bf16": False,
        "fp16": False,
        # GRPO-specific knobs.
        "num_generations": cfg.group_size,
        "beta": cfg.beta,
        "max_completion_length": gen.max_new_tokens,
        "generation_batch_size": generation_batch_size,
        "temperature": gen.temperature,
        "top_k": gen.top_k,
        "top_p": gen.top_p,
        "do_sample": gen.do_sample,
    }

    import inspect

    supported = set(inspect.signature(TRLGRPOConfig.__init__).parameters)
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in supported}
    return TRLGRPOConfig(**filtered_kwargs)


class IDTaskEvalCallback(TrainerCallback):
    def __init__(self, bundle: TaskDatasetBundle, eval_config: EvalConfig):
        self.bundle = bundle
        self.eval_config = eval_config

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step <= 0:
            return control
        if args.eval_steps is None or args.eval_steps <= 0:
            return control
        if state.global_step % args.eval_steps != 0:
            return control

        trainer = kwargs.get("trainer")
        if trainer is None:
            return control

        # Preserve historical default: if no split list is provided, only evaluate on `id_test`.
        effective_eval = self.eval_config
        if effective_eval.splits_to_eval is None:
            effective_eval = replace(effective_eval, splits_to_eval=("id_test",))
        if getattr(effective_eval, "device", None) == "auto" and hasattr(trainer.model, "device"):
            effective_eval = replace(effective_eval, device=str(trainer.model.device))

        if effective_eval.save_outputs:
            results, outputs_by_split = evaluate_model_on_task_with_outputs(
                model=trainer.model,
                tokenizer=trainer.processing_class,
                dataset_bundle=self.bundle,
                parser=OutputTagParser(),
                eval_config=effective_eval,
            )
            should_save = True
            if hasattr(trainer, "is_world_process_zero"):
                should_save = bool(trainer.is_world_process_zero())
            if should_save:
                base_dir = effective_eval.save_outputs_dir or os.path.join(args.output_dir, "eval")
                step_dir = os.path.join(base_dir, f"step_{state.global_step:07d}")
                os.makedirs(step_dir, exist_ok=True)
                for split_name, records in outputs_by_split.items():
                    path = os.path.join(step_dir, f"{split_name}.jsonl")
                    with open(path, "w") as f:
                        for record in records:
                            json.dump(record, f, ensure_ascii=False)
                            f.write("\n")
        else:
            if self.eval_config.splits_to_eval is None:
                results = evaluate_model_on_id(
                    model=trainer.model,
                    tokenizer=trainer.processing_class,
                    dataset_bundle=self.bundle,
                    parser=OutputTagParser(),
                    eval_config=effective_eval,
                )
            else:
                results = evaluate_model_on_task(
                    model=trainer.model,
                    tokenizer=trainer.processing_class,
                    dataset_bundle=self.bundle,
                    parser=OutputTagParser(),
                    eval_config=effective_eval,
                )

        metrics = {f"{name}_acc": m.accuracy for name, m in results.split_metrics.items()}
        metrics.update(
            {f"{name}_valid": m.format_validity for name, m in results.split_metrics.items()}
        )
        trainer.log(metrics)
        return control


def run_grpo(
    cfg: ProjectGRPOConfig,
    bundle: TaskDatasetBundle,
    *,
    tokenizer=None,
    model=None,
    reward_weights: RewardWeights = RewardWeights(correct=1.0, format_valid=0.0),
    callbacks: Optional[Sequence[TrainerCallback]] = None,
):
    """
    Run GRPO training (ID-only) using TRL's GRPOTrainer.

    Parameters
    ----------
    cfg:
        Project GRPO config (translated into TRL's GRPOConfig).
    bundle:
        Dataset bundle; caller should ensure this is ID-only for RL training.
        Use `TaskConfig(rules.include_ood=False)` when building datasets.
    """
    if GRPOTrainer is None or TRLGRPOConfig is None:
        raise ImportError("trl is required for GRPO training; install `trl` to use GRPOTrainer.")

    if (
        cfg.ref_model_name_or_path is not None
        and cfg.ref_model_name_or_path != cfg.policy_model_name_or_path
    ):
        raise ValueError(
            "TRL GRPOTrainer (trl==0.26) constructs the reference model from the active model config; "
            "using a different `ref_model_name_or_path` is not currently supported by this wrapper."
        )

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.policy_model_name_or_path)
    model = model or AutoModelForCausalLM.from_pretrained(cfg.policy_model_name_or_path)
    _ensure_pad_token(tokenizer, model)
    ensure_output_contract_tokens(tokenizer, model=model)

    train_dataset = bundle.train.to_hf_grpo_dataset()
    args = build_trl_grpo_args(cfg)

    reward_fn = make_trl_grpo_reward_fn(weights=reward_weights, include_prompt_in_output=True)
    reward_funcs = [reward_fn]

    # Evaluation config is separately tunable from training generation.
    # By default we inherit stop tokens from GRPOConfig unless explicitly overridden.
    eval_cfg = cfg.eval_config
    if cfg.stop_tokens and (eval_cfg.generation.stop_tokens is None):
        eval_cfg = replace(
            eval_cfg, generation=replace(eval_cfg.generation, stop_tokens=list(cfg.stop_tokens))
        )
    eval_callback = IDTaskEvalCallback(bundle=bundle, eval_config=eval_cfg)
    callback_list = list(callbacks) if callbacks is not None else []
    callback_list.append(eval_callback)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        callbacks=callback_list,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(cfg.output_dir)
    return trainer


__all__ = ["build_trl_grpo_args", "run_grpo"]
