#!/usr/bin/env python3
"""Train LoRA/DoRA adapters over a grid of hyperparameters."""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path


def parse_list(value, cast):
    """Parse a comma-separated list into a list of casted values."""
    if value is None or value.strip() == "":
        return []
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def run_cmd(cmd, cwd):
    """Run a subprocess command and raise if it fails."""
    return subprocess.run(cmd, cwd=cwd, check=True).returncode


def main():
    parser = argparse.ArgumentParser(description="Grid search training for LoRA/DoRA.")
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default="bpe_tokenizer_tinystories.pkl")
    parser.add_argument("--train_data", type=str, default="data/patch_dataset.jsonl")
    parser.add_argument("--output_dir", type=str, default="results")

    parser.add_argument("--adapters", type=str, default="lora,dora")
    parser.add_argument("--lora_targets", type=str, default="q,v")
    parser.add_argument("--lrs", type=str, default="1e-3,5e-4,3e-4")
    parser.add_argument("--rs", type=str, default="4,8,16")
    parser.add_argument("--alphas", type=str, default="8,16,32")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    output_dir = project_dir / args.output_dir
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
    lrs = parse_list(args.lrs, float)
    rs = parse_list(args.rs, int)
    alphas = parse_list(args.alphas, int)
    grid = list(itertools.product(lrs, rs, alphas))

    for adapter in adapters:
        for lr, r, alpha in grid:
            run_name = f"{adapter}_lr{lr}_r{r}_a{alpha}_d{args.dropout}_e{args.epochs}"
            model_path = models_dir / f"{run_name}.pth"
            if args.skip_existing and model_path.exists():
                print(f"Skipping existing model: {model_path}")
                continue

            cmd = [
                sys.executable,
                str(project_dir / "scripts" / "finetune_model.py"),
                "--base_model_path",
                str(project_dir / args.base_model_path),
                "--tokenizer_path",
                str(project_dir / args.tokenizer_path),
                "--train_data",
                str(project_dir / args.train_data),
                "--output_model_path",
                str(model_path),
                "--epochs",
                str(args.epochs),
                "--batch_size",
                str(args.batch_size),
                "--lr",
                str(lr),
                "--adapter",
                adapter,
                "--lora_r",
                str(r),
                "--lora_alpha",
                str(alpha),
                "--lora_dropout",
                str(args.dropout),
                "--lora_targets",
                args.lora_targets,
            ]
            run_cmd(cmd, cwd=project_dir)


if __name__ == "__main__":
    main()
