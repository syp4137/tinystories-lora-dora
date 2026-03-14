# TinyStories LoRA/DoRA Steering (STAT359 Final Project)

This repository contains code to fine-tune a TinyStories-style SLM with patch data
that enforces an ending constraint (e.g., the exact phrase "The End."). It compares
LoRA vs DoRA adapters, runs grid search, and evaluates compliance/repetition metrics.

## Project Goals
- Improve instruction-following: end generation with "The End."
- Control repetition without sacrificing compliance
- Compare adapter methods (LoRA vs DoRA) under identical grids

## Repository Structure
```
student/final_project/
  data/                 # patch datasets
  eval/                 # evaluation code/metrics
  results/              # outputs, plots, tables, checkpoints
  scripts/              # reproduction script(s)
  *.py                  # training/generation/evaluation scripts
```

## Environment Setup
This project uses Poetry. All dependency versions are pinned in `pyproject.toml`
and `poetry.lock` at the repo root.

```bash
poetry install
```

## Quick Reproduction (one command)
```bash
bash student/final_project/scripts/reproduce.sh
```

## Step-by-Step Usage

### 1) Generate baseline outputs
```bash
poetry run python student/final_project/scripts/generate_tinystories_text.py \
  --model_path student/final_project/base_model.pth \
  --tokenizer_path student/final_project/bpe_tokenizer_tinystories.pkl \
  --prompts_path student/final_project/eval/prompts.jsonl \
  --output_path student/final_project/results/baseline_outputs.jsonl
```

### 2) Train grid (LoRA vs DoRA)
```bash
poetry run python student/final_project/scripts/grid_train.py \
  --base_model_path student/final_project/base_model.pth \
  --tokenizer_path student/final_project/bpe_tokenizer_tinystories.pkl \
  --train_data student/final_project/data/patch_dataset.jsonl \
  --output_dir student/final_project/results
```

### 3) Generate text (stage-1/2 seeds)
```bash
poetry run python student/final_project/scripts/grid_generate.py \
  --output_dir student/final_project/results \
  --tokenizer_path student/final_project/bpe_tokenizer_tinystories.pkl \
  --prompts_path student/final_project/eval/prompts.jsonl
```

### 4) Summarize metrics + plots
```bash
poetry run python student/final_project/scripts/grid_summarize.py \
  --output_dir student/final_project/results \
  --baseline_path student/final_project/results/baseline_outputs.jsonl
```

## Outputs and Artifacts
All outputs are written under `student/final_project/results/`:
- `models/` checkpoints
- `generations/` JSONL outputs
- `plots/` figures
- `*.csv` summary tables (compliance, repetition, combined, pareto, etc.)
- `presentation_report.md`

You can regenerate all figures and tables by rerunning:
```bash
poetry run python student/final_project/scripts/grid_train.py \
  --base_model_path student/final_project/base_model.pth \
  --tokenizer_path student/final_project/bpe_tokenizer_tinystories.pkl \
  --train_data student/final_project/data/patch_dataset.jsonl \
  --output_dir student/final_project/results \
  --skip_existing

poetry run python student/final_project/scripts/grid_generate.py \
  --output_dir student/final_project/results \
  --tokenizer_path student/final_project/bpe_tokenizer_tinystories.pkl \
  --prompts_path student/final_project/eval/prompts.jsonl \
  --skip_existing

poetry run python student/final_project/scripts/grid_summarize.py \
  --output_dir student/final_project/results \
  --baseline_path student/final_project/results/baseline_outputs.jsonl
```

## Scripts (argparse with help)
All main scripts include `--help` with usage details:
- `scripts/generate_tinystories_text.py`
- `scripts/finetune_model.py`
- `scripts/grid_train.py`
- `scripts/grid_generate.py`
- `scripts/grid_summarize.py`
- `scripts/train_bpe_tokenizer_hf.py` (tokenizer training)
- `scripts/train_tinystories_model.py` (base model training)
- `scripts/compare_experiments.py`

## Individual Contributions
This project was completed by:
- **Soyeon Park**: data preparation, LoRA/DoRA integration, grid search, evaluation & reporting

## License
MIT License (see `LICENSE`).
