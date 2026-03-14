#!/usr/bin/env python3
"""Generate outputs for each trained model and optionally run stage-2 seeds."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from compare_experiments import read_jsonl, compute_row_metrics, summarize_group


def parse_list(value, cast):
    """Parse a comma-separated list into a list of casted values."""
    if value is None or value.strip() == "":
        return []
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def run_cmd(cmd, cwd):
    """Run a subprocess command and raise if it fails."""
    return subprocess.run(cmd, cwd=cwd, check=True).returncode


def main():
    parser = argparse.ArgumentParser(description="Generate outputs for grid models.")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--tokenizer_path", type=str, default="bpe_tokenizer_tinystories.pkl")
    parser.add_argument("--prompts_path", type=str, default="eval/prompts.jsonl")

    parser.add_argument("--max_length", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=0)

    parser.add_argument("--stage1_seeds", type=str, default="42")
    parser.add_argument("--stage2_seeds", type=str, default="42,43,44")
    parser.add_argument("--stage2_top_k", type=int, default=5)
    parser.add_argument("--stage2_by_adapter", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    output_dir = project_dir / args.output_dir
    models_dir = output_dir / "models"
    generations_dir = output_dir / "generations"
    generations_dir.mkdir(parents=True, exist_ok=True)

    stage1_seeds = parse_list(args.stage1_seeds, int)
    stage2_seeds = parse_list(args.stage2_seeds, int)

    model_paths = sorted(models_dir.glob("*.pth"))
    run_names = [p.stem for p in model_paths]

    # Stage 1 generation
    for run_name, model_path in zip(run_names, model_paths):
        for seed in stage1_seeds:
            gen_path = generations_dir / f"{run_name}_seed{seed}.jsonl"
            if args.skip_existing and gen_path.exists():
                continue
            cmd = [
                sys.executable,
                str(project_dir / "scripts" / "generate_tinystories_text.py"),
                "--model_path",
                str(model_path),
                "--tokenizer_path",
                str(project_dir / args.tokenizer_path),
                "--prompts_path",
                str(project_dir / args.prompts_path),
                "--output_path",
                str(gen_path),
                "--max_length",
                str(args.max_length),
                "--temperature",
                str(args.temperature),
                "--top_p",
                str(args.top_p),
                "--top_k",
                str(args.top_k),
                "--seed",
                str(seed),
            ]
            run_cmd(cmd, cwd=project_dir)

    # Stage 1 scoring to select top-k
    def score_run(run_name):
        rows = []
        for seed in stage1_seeds:
            gen_path = generations_dir / f"{run_name}_seed{seed}.jsonl"
            rows.extend(read_jsonl(str(gen_path)))
        rows = [r for r in rows if r.get("category") == "compliance"]
        metrics_rows = [compute_row_metrics(r, model_name=run_name) for r in rows]
        df = pd.DataFrame(metrics_rows)
        if df.empty:
            return 0.0
        return summarize_group(df).iloc[0].to_dict().get("ending_compliance_rate", 0.0)

    scores = []
    for run_name in run_names:
        adapter = run_name.split("_", 1)[0]
        score = score_run(run_name)
        scores.append({"run_name": run_name, "adapter": adapter, "score": score})

    scores_df = pd.DataFrame(scores)
    if args.stage2_by_adapter:
        top_runs = []
        for adapter in sorted(scores_df["adapter"].unique().tolist()):
            sub = scores_df[scores_df["adapter"] == adapter]
            top_runs.extend(sub.sort_values("score", ascending=False).head(args.stage2_top_k)["run_name"].tolist())
    else:
        top_runs = scores_df.sort_values("score", ascending=False).head(args.stage2_top_k)["run_name"].tolist()

    # Stage 2 generation
    for run_name in top_runs:
        model_path = models_dir / f"{run_name}.pth"
        for seed in stage2_seeds:
            gen_path = generations_dir / f"{run_name}_seed{seed}.jsonl"
            if args.skip_existing and gen_path.exists():
                continue
            cmd = [
                sys.executable,
                str(project_dir / "scripts" / "generate_tinystories_text.py"),
                "--model_path",
                str(model_path),
                "--tokenizer_path",
                str(project_dir / args.tokenizer_path),
                "--prompts_path",
                str(project_dir / args.prompts_path),
                "--output_path",
                str(gen_path),
                "--max_length",
                str(args.max_length),
                "--temperature",
                str(args.temperature),
                "--top_p",
                str(args.top_p),
                "--top_k",
                str(args.top_k),
                "--seed",
                str(seed),
            ]
            run_cmd(cmd, cwd=project_dir)

    # Save selection info
    sel_path = output_dir / "stage2_selection.json"
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump({"stage2_top_k": args.stage2_top_k, "by_adapter": args.stage2_by_adapter, "runs": top_runs}, f, indent=2)


if __name__ == "__main__":
    main()
