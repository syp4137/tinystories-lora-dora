#!/usr/bin/env python3
"""Summarize metrics, build plots, and write reports for grid search."""

import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from compare_experiments import read_jsonl, compute_row_metrics, summarize_group


def round_df(df, decimals=4, exclude_cols=None):
    """Round numeric columns, optionally excluding columns."""
    if df is None or df.empty:
        return df
    out = df.copy()
    exclude_cols = set(exclude_cols or [])
    for col in out.columns:
        if col in exclude_cols:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(decimals)
    return out


def main():
    parser = argparse.ArgumentParser(description="Summarize grid search outputs.")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--baseline_path", type=str, default="results/baseline_outputs.jsonl")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    output_dir = project_dir / args.output_dir
    generations_dir = output_dir / "generations"
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Baseline metrics
    baseline_rows_all = list(read_jsonl(str(project_dir / args.baseline_path)))
    baseline_rows_comp = [r for r in baseline_rows_all if r.get("category") == "compliance"]
    baseline_rows_rep = [r for r in baseline_rows_all if r.get("category") == "repetition"]
    baseline_comp = summarize_group(pd.DataFrame([compute_row_metrics(r, "baseline") for r in baseline_rows_comp]))
    baseline_rep = summarize_group(pd.DataFrame([compute_row_metrics(r, "baseline") for r in baseline_rows_rep]))
    baseline_summary_comp = baseline_comp.iloc[0].to_dict() if not baseline_comp.empty else {}
    baseline_summary_rep = baseline_rep.iloc[0].to_dict() if not baseline_rep.empty else {}

    # Collect per-run metrics by averaging across available seeds
    summary_rows_comp = []
    summary_rows_rep = []
    for gen_path in sorted(generations_dir.glob("*_seed*.jsonl")):
        run_name = gen_path.stem.rsplit("_seed", 1)[0]

    run_names = sorted({p.stem.rsplit("_seed", 1)[0] for p in generations_dir.glob("*_seed*.jsonl")})
    for run_name in run_names:
        comp_rows = []
        rep_rows = []
        seed_paths = sorted(generations_dir.glob(f"{run_name}_seed*.jsonl"))
        for p in seed_paths:
            rows = list(read_jsonl(str(p)))
            comp_rows.extend([r for r in rows if r.get("category") == "compliance"])
            rep_rows.extend([r for r in rows if r.get("category") == "repetition"])
        comp_df = pd.DataFrame([compute_row_metrics(r, run_name) for r in comp_rows])
        rep_df = pd.DataFrame([compute_row_metrics(r, run_name) for r in rep_rows])
        comp_summary = summarize_group(comp_df).iloc[0].to_dict() if not comp_df.empty else {}
        rep_summary = summarize_group(rep_df).iloc[0].to_dict() if not rep_df.empty else {}

        parts = run_name.split("_")
        adapter = parts[0]
        lr = float(parts[1].replace("lr", ""))
        r = int(parts[2].replace("r", ""))
        alpha = int(parts[3].replace("a", ""))
        dropout = float(parts[4].replace("d", ""))
        epochs = int(parts[5].replace("e", ""))

        summary_rows_comp.append({
            "run_name": run_name,
            "adapter": adapter,
            "lr": lr,
            "r": r,
            "alpha": alpha,
            "dropout": dropout,
            "epochs": epochs,
            "generations_path": str(generations_dir / f"{run_name}_seed*.jsonl"),
            **comp_summary,
            "baseline_ending_compliance_rate": baseline_summary_comp.get("ending_compliance_rate"),
            "baseline_distinct_2_mean": baseline_summary_comp.get("distinct_2_mean"),
            "baseline_repetition_4gram_rate_mean": baseline_summary_comp.get("repetition_4gram_rate_mean"),
            "baseline_token_repetition_rate_mean": baseline_summary_comp.get("token_repetition_rate_mean"),
            "baseline_average_output_length": baseline_summary_comp.get("average_output_length"),
        })
        summary_rows_rep.append({
            "run_name": run_name,
            "adapter": adapter,
            "lr": lr,
            "r": r,
            "alpha": alpha,
            "dropout": dropout,
            "epochs": epochs,
            "generations_path": str(generations_dir / f"{run_name}_seed*.jsonl"),
            **rep_summary,
            "baseline_distinct_2_mean": baseline_summary_rep.get("distinct_2_mean"),
            "baseline_repetition_4gram_rate_mean": baseline_summary_rep.get("repetition_4gram_rate_mean"),
            "baseline_token_repetition_rate_mean": baseline_summary_rep.get("token_repetition_rate_mean"),
            "baseline_average_output_length": baseline_summary_rep.get("average_output_length"),
        })

    summary_df_comp = pd.DataFrame(summary_rows_comp)
    summary_df_rep = pd.DataFrame(summary_rows_rep)

    summary_df_comp = round_df(summary_df_comp, exclude_cols={"lr", "r", "alpha"})
    summary_df_rep = round_df(summary_df_rep, exclude_cols={"lr", "r", "alpha"})

    summary_df_comp.to_csv(output_dir / "grid_search_summary_compliance.csv", index=False, encoding="utf-8-sig")
    summary_df_comp.to_json(output_dir / "grid_search_summary_compliance.json", orient="records", force_ascii=False, indent=2)
    summary_df_rep.to_csv(output_dir / "grid_search_summary_repetition.csv", index=False, encoding="utf-8-sig")
    summary_df_rep.to_json(output_dir / "grid_search_summary_repetition.json", orient="records", force_ascii=False, indent=2)

    # Basic plots
    def plot_metric(df, metric, title, filename):
        if metric not in df.columns or df.empty:
            return
        plot_df = df.sort_values(metric, ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(plot_df["run_name"], plot_df[metric])
        ax.set_xticks(list(range(len(plot_df))))
        ax.set_xticklabels(plot_df["run_name"], rotation=45, ha="right")
        ax.set_title(title)
        ax.set_ylabel(metric)
        plt.tight_layout()
        plt.savefig(plots_dir / filename, dpi=200)
        plt.close()

    plot_metric(summary_df_comp, "ending_compliance_rate", "Compliance (Top 20)", "compliance_top20.png")
    plot_metric(summary_df_rep, "repetition_4gram_rate_mean", "Repetition 4-gram (Top 20)", "repetition_top20.png")


if __name__ == "__main__":
    main()
