## Training scripts (`scripts/py/run/`)

All training scripts use Hydra configs under `configs/` and are launched via `accelerate launch` for single-node multi-GPU.

### Common conventions
- `*_batch_size` values are **per GPU / per process**.
- Effective global batch per optimizer step is:
  - SFT: `per_device_train_batch_size * world_size * gradient_accumulation_steps`
  - GRPO (prompts): `per_device_train_batch_size * world_size * gradient_accumulation_steps` (and sampled completions per step is `global_prompts * group_size`)
- Length knobs:
  - `*.max_length` caps total tokens (SFT: prompt+target; GRPO/eval: prompt+generated, via prompt truncation to `max_length - max_new_tokens`)
  - `*.generation_config.max_new_tokens` caps generation length

### Generate dataset (default: `data/`)
```bash
python scripts/py/run/generate_dataset.py
```

Override example:
```bash
python scripts/py/run/generate_dataset.py dataset.name=debug task.dataset.train_size=1000
```

### Train SFT (8 GPUs)
Uses defaults from `configs/sft.yaml` unless overridden:
```bash
accelerate launch --num_processes 8 --num_machines 1 --main_process_port 29500 \
  scripts/py/run/run_sft.py \
  dataset.dir=data/card_game_v1 \
  sft.output_dir=outputs/sft_gpt2 \
  sft.model_name_or_path=openai-community/gpt2 \
  wandb.project=sft-rl-circuits \
  wandb.run_name=sft-gpt2
```

### Train GRPO (8 GPUs)
Uses defaults from `configs/gpro.yaml` unless overridden:
```bash
accelerate launch --num_processes 8 --num_machines 1 --main_process_port 29500 \
  scripts/py/run/run_grpo.py \
  dataset.dir=data/card_game_v1 \
  gpro.output_dir=outputs/grpo_gpt2 \
  gpro.model_name_or_path=outputs/sft_gpt2 \
  wandb.project=sft-rl-circuits \
  wandb.run_name=grpo-gpt2
```
