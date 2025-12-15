import types

from sft_rl_circuits.config import EnvConfig, RLConfig, TaskConfig
from sft_rl_circuits.envs import TextScoringEnv
from sft_rl_circuits.tasks.formatting import FormattedExample
from sft_rl_circuits.training.evaluation import AnswerPrefixParser
from sft_rl_circuits.training.rl_trainer import run_rl


def test_env_reward_numeric():
    env = TextScoringEnv(parser=AnswerPrefixParser())
    example = env.sample_batch(1)[0]
    example.metadata["response_type"] = "numeric"
    example.metadata["answer"] = 5
    rewards = env.compute_rewards([example], ["Answer: 5"])
    assert rewards == [1.0]
    rewards = env.compute_rewards([example], ["Answer: 4"])
    assert rewards == [0.1]


def test_env_reward_classification():
    env = TextScoringEnv(parser=AnswerPrefixParser())
    example = env.sample_batch(1)[0]
    example.metadata["response_type"] = "classification"
    example.metadata["answer"] = "BIG"
    example.metadata["classification_labels"] = ["BIG", "SMALL"]
    rewards = env.compute_rewards([example], ["Answer: BIG"])
    assert rewards == [1.0]
    rewards = env.compute_rewards([example], ["Answer: SMALL"])
    assert rewards == [0.1]


def test_run_rl_with_dummy_policy(monkeypatch):
    class DummyModel:
        def __init__(self):
            self.text_only_generate = True

        def generate(self, prompts, **_):
            # Echo correct answers to get reward 1
            return [p + " 0" for p in prompts]

        def eval(self):
            return self

        def train(self):
            return self

    class DummyPPOTrainer:
        def __init__(self, model, tokenizer):
            self.model = model
            self.tokenizer = tokenizer
            self.accelerator = types.SimpleNamespace(device="cpu")

        def generate(self, queries, **_):
            # queries are not used; rely on tokenizer.decode to map tokens back
            return self.model.generate([""] * len(queries))

        def step(self, q, r, rewards):
            return {"loss": 0.0, "reward_mean": sum(rewards) / len(rewards)}

        def save_pretrained(self, *_):
            return

    class DummyTokenizer:
        pad_token_id = 0

        def __call__(self, prompts, **_):
            # represent each prompt as length-1 token tensor to keep shapes
            import torch

            return {
                "input_ids": torch.zeros((len(prompts), 1), dtype=torch.long),
                "attention_mask": torch.ones((len(prompts), 1), dtype=torch.long),
            }

        def batch_decode(self, outputs, skip_special_tokens=True):
            return outputs

        def save_pretrained(self, *_):
            return

    def dummy_load_sft_policy(model_name, sft_checkpoint_dir, use_value_head=True):
        return DummyModel(), DummyTokenizer()

    def dummy_build_ppo_trainer(cfg, policy_model, tokenizer):
        return DummyPPOTrainer(policy_model, tokenizer)

    def fake_sample_batch(self, batch_size):
        return [
            FormattedExample(
                prompt="Rule: test\nCards:\nRED 1\n\nAnswer:",
                target="Answer: 0",
                metadata={"response_type": "numeric", "answer": 0, "classification_labels": None},
            )
            for _ in range(batch_size)
        ]

    def fake_compute_rewards(self, examples, outputs):
        return [1.0 for _ in outputs]

    # Patch loaders inside rl_trainer
    monkeypatch.setattr(
        "sft_rl_circuits.training.rl_trainer.load_sft_policy", dummy_load_sft_policy
    )
    monkeypatch.setattr(
        "sft_rl_circuits.training.rl_trainer._build_ppo_trainer", dummy_build_ppo_trainer
    )
    monkeypatch.setattr(
        "sft_rl_circuits.envs.text_game_env.TextScoringEnv.sample_batch", fake_sample_batch
    )
    monkeypatch.setattr(
        "sft_rl_circuits.envs.text_game_env.TextScoringEnv.compute_rewards", fake_compute_rewards
    )

    id_task_cfg = TaskConfig()
    id_task_cfg.rules.include_ood = False
    id_task_cfg.dataset.train_size = 2
    id_task_cfg.dataset.val_size = 1
    id_task_cfg.dataset.id_test_size = 1

    rl_cfg = RLConfig(total_steps=2, rollout_batch_size=2, eval_every=2, report_to=())
    # Use a small env config to keep things minimal
    rl_cfg.env = EnvConfig(max_new_tokens=2)

    trainer = run_rl(cfg=rl_cfg, id_task_config=id_task_cfg)
    assert hasattr(trainer, "model")
