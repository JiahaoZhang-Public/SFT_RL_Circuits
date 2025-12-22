## RL Training (GRPO) for the Card Game Task (ID)

This repo currently supports:
- Task/data generation: `sft_rl_circuits.tasks.*`
- SFT: `sft_rl_circuits.training.sft_trainer`
- Evaluation (ID/OOD): `sft_rl_circuits.training.evaluation`

The next RL step is to fine-tune an SFT checkpoint on the **in-distribution (ID)** version of the
card-game task using **GRPO (Group Relative Policy Optimization)**.

### What we train on

Each training example is a **prompt** produced by `tasks.formatting.build_prompt(...)`, with
ground-truth stored in metadata (`answer`, `response_type`, optional `classification_labels`).
For RL (ID-only), we sample prompts from the ID training split:
- Use `TaskConfig(rules.include_ood=False)` so dataset construction yields only ID rules/splits.
- Use `bundle.train.formatted` and keep only the `prompt` + metadata fields needed for rewards.

### Model I/O contract

- Policy model generates a response that must follow the same structured format used in SFT:

```
<analysis>
...
</analysis>
<final>
ANSWER
</final>
```

- We parse the model output using the same conventions as evaluation (`OutputTagParser`).
- Reward compares the parsed `<final>` value vs. `metadata["answer"]` with response-type awareness.

### Reward shaping (minimal + safe)

Start simple for stability:
- `reward_correct = 1.0` if parsed `<final>` matches ground truth, else `0.0`
- `reward_format = 1.0` if the output is semantically valid (integer for numeric tasks; label in
  allowed set for classification), else `0.0`

Common first pass: `reward = reward_correct` (and optionally add a small format bonus).

### GRPO core idea (high level)

GRPO avoids a learned value function by using **group-relative baselines** per prompt.
For each prompt `x`, sample a *group* of `K` completions from the current policy:

1. Sample `y_1..y_K ~ π_θ(·|x)` (with a configured generation policy).
2. Compute rewards `r_i = R(x, y_i)` from task correctness/validity.
3. Compute a relative advantage per completion, e.g.:
   - `A_i = r_i - mean_j(r_j)` (optionally normalized by group stddev).
4. Update the policy to increase likelihood of higher-advantage completions, while controlling
   drift from a frozen **reference policy** `π_ref` using a KL penalty.

The loss is “policy-gradient-like” on the generated tokens (not on the prompt tokens), with a KL
term to keep the policy close to the SFT initialization:

- Maximize: `E[ A_i * log π_θ(y_i|x)  -  β * KL(π_θ || π_ref) ]`

In practice we compute token-level logprobs for the generated continuation only, sum them per
sequence, and weight by `A_i`.

### Suggested implementation shape (fits current codebase)

Keep RL code parallel to existing SFT structure:

1. **Reward utilities**
   - New module (suggested): `sft_rl_circuits/training/rewards.py`
   - Reuse the evaluation semantics:
     - parse output (OutputTagParser)
     - validity check (numeric vs classification)
     - correctness vs `metadata["answer"]`

2. **GRPO config**
   - Extend `sft_rl_circuits/config/training_config.py` with a `GRPOConfig` dataclass:
     - model/ref checkpoint paths, output dir
     - `K` (group size), generation params, batch sizes
     - KL coefficient `beta`, optimizer/lr, total steps
     - max prompt/response lengths, stop tokens

3. **Trainer/loop**
   - New module (suggested): `sft_rl_circuits/training/grpo_trainer.py`
   - Responsibilities:
     - load policy + tokenizer (and `π_ref` as a frozen copy)
     - sample ID prompts from `TaskDatasetBundle.train`
     - generate `K` responses per prompt
     - compute rewards + group-relative advantages
     - compute policy gradient loss on response tokens + KL penalty to `π_ref`
     - periodically evaluate on ID using `evaluate_model_on_id`

   If the installed `trl` version includes a GRPO trainer, we can wrap around it; otherwise,
   implement a small custom loop similar in spirit to the current `sft_trainer` (but generation-
   based, not teacher-forced).

4. **Run script**
   - New script (suggested): `scripts/py/run/run_grpo.py`
   - Mirrors `scripts/py/run/run_sft.py`: parse args, build ID dataset config, call `run_grpo(...)`.

5. **Tests**
   - Add unit tests for reward parsing/scoring (no GPU/models required).
   - Add a small “text-only model” stub (like in `tests/unit/test_evaluation_backbone.py`) to test
     the GRPO dataflow pieces that don’t require torch kernels.
