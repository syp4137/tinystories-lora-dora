#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

poetry run python "${ROOT_DIR}/scripts/generate_tinystories_text.py" \
  --model_path "${ROOT_DIR}/base_model.pth" \
  --tokenizer_path "${ROOT_DIR}/bpe_tokenizer_tinystories.pkl" \
  --prompts_path "${ROOT_DIR}/eval/prompts.jsonl" \
  --output_path "${ROOT_DIR}/results/baseline_outputs.jsonl"

poetry run python "${ROOT_DIR}/scripts/grid_train.py" \
  --base_model_path "${ROOT_DIR}/base_model.pth" \
  --tokenizer_path "${ROOT_DIR}/bpe_tokenizer_tinystories.pkl" \
  --train_data "${ROOT_DIR}/data/patch_dataset.jsonl" \
  --output_dir "${ROOT_DIR}/results"

poetry run python "${ROOT_DIR}/scripts/grid_generate.py" \
  --output_dir "${ROOT_DIR}/results" \
  --tokenizer_path "${ROOT_DIR}/bpe_tokenizer_tinystories.pkl" \
  --prompts_path "${ROOT_DIR}/eval/prompts.jsonl"

poetry run python "${ROOT_DIR}/scripts/grid_summarize.py" \
  --output_dir "${ROOT_DIR}/results" \
  --baseline_path "${ROOT_DIR}/results/baseline_outputs.jsonl"
