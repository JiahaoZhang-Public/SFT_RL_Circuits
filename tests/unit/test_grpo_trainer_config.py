from sft_rl_circuits.config import GRPOConfig
from sft_rl_circuits.training.grpo_trainer import build_trl_grpo_args


def test_build_trl_grpo_args_maps_key_fields():
    cfg = GRPOConfig(
        output_dir="outputs/test_grpo",
        group_size=5,
        beta=0.2,
        max_prompt_tokens=123,
        max_completion_tokens=7,
        learning_rate=1e-5,
        max_steps=10,
        per_device_train_batch_size=2,
    )
    args = build_trl_grpo_args(cfg)
    assert args.num_generations == 5
    assert args.beta == 0.2
    assert args.max_prompt_length == 123
    assert args.max_completion_length == 7
