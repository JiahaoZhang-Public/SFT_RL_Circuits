import json
from dataclasses import asdict

from sft_rl_circuits.config import TaskConfig, load_task_config


def test_task_config_json_roundtrip(tmp_path):
    cfg = TaskConfig()
    cfg.dataset.seed = 123
    cfg.dataset.id_card_count_range = (1, 2)
    cfg.rules.include_ood = False
    cfg.rules.id_rule_names = ("sum_red",)

    path = tmp_path / "task_config.json"
    path.write_text(json.dumps(asdict(cfg)))

    loaded = load_task_config(str(path))
    assert loaded.dataset.seed == 123
    assert loaded.dataset.id_card_count_range == (1, 2)
    assert isinstance(loaded.dataset.id_card_count_range, tuple)
    assert loaded.rules.include_ood is False
    assert loaded.rules.id_rule_names == ("sum_red",)
