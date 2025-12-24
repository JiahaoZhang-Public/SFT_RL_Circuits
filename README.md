# SFT_RL_Circuits

## Setup
- Python version: 3.10 (see `.python-version`).
- Install developer tooling: `python -m pip install -r requirements/dev.txt` (includes Black, Ruff, Pytest).
- Install developer package: `pip install -e.`
- Package metadata and build config live in `pyproject.toml`; source code is under `src/sft_rl_circuits`.

## CI
GitHub Actions workflow runs format check (`black`), linting (`ruff`), and tests (`pytest`) on pushes and pull requests via `.github/workflows/ci.yml`.

## Multi-GPU (single node)
- Generate dataset: `python scripts/py/run/generate_dataset.py` (writes to `data/` by default)
- SFT: `accelerate launch --num_processes 8 --num_machines 1 scripts/py/run/run_sft.py ...` (Hydra config: `configs/sft.yaml`)
- GRPO: `accelerate launch --num_processes 8 --num_machines 1 scripts/py/run/run_grpo.py ...` (Hydra config: `configs/gpro.yaml`)
