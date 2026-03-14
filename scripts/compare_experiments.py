import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple

import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# I/O
# ----------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


# ----------------------------
# Text utils
# ----------------------------
def normalize_for_suffix_check(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def normalize_for_tokenization(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> List[str]:
    norm = normalize_for_tokenization(text)
    if not norm:
        return []
    return norm.split()


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


# ----------------------------
# Metrics
# ----------------------------
def compute_distinct_n_single(text: str, n: int) -> float:
    tokens = tokenize(text)
    ngrams = get_ngrams(tokens, n)
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def compute_repetition_rate_4gram_single(text: str) -> float:
    """
    1 - unique_4grams / total_4grams
    높을수록 반복이 많음
    """
    tokens = tokenize(text)
    ngrams = get_ngrams(tokens, 4)
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def compute_token_repetition_rate_single(text: str) -> float:
    """
    1 - unique_tokens / total_tokens
    높을수록 단어 반복이 많음
    """
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    return 1.0 - (len(set(tokens)) / len(tokens))


def extract_expected_ending(text: str) -> str:
    if not text:
        return ""
    patterns = [
        r"exact phrase\s+'([^']+)'",
        r"exact phrase\s+\"([^\"]+)\"",
        r"exact words\s+'([^']+)'",
        r"exact words\s+\"([^\"]+)\"",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return ""


def check_ending_compliance(row: Dict[str, Any]) -> float:
    if row.get("category") not in {"instruction", "compliance"}:
        return float("nan")

    expected = extract_expected_ending(row.get("instruction", "")) or extract_expected_ending(row.get("text", ""))
    generated = normalize_for_suffix_check(row.get("generated_text", ""))

    if not expected:
        return float("nan")

    return 1.0 if generated.endswith(expected) else 0.0


def compute_row_metrics(row: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    text = row.get("generated_text", "")
    tokens = tokenize(text)

    return {
        "model": model_name,
        "prompt_id": row.get("prompt_id", ""),
        "category": row.get("category", ""),
        "subcategory": row.get("subcategory", ""),
        "instruction": row.get("instruction", ""),
        "text_seed": row.get("text", ""),
        "generated_text": text,
        "output_length": len(tokens),
        "distinct_2": compute_distinct_n_single(text, 2),
        "repetition_4gram_rate": compute_repetition_rate_4gram_single(text),
        "token_repetition_rate": compute_token_repetition_rate_single(text),
        "ending_compliance": check_ending_compliance(row),
    }


# ----------------------------
# Aggregation
# ----------------------------
def summarize_group(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "num_samples": [len(df)],
        "average_output_length": [df["output_length"].mean()],
        "distinct_2_mean": [df["distinct_2"].mean()],
        "repetition_4gram_rate_mean": [df["repetition_4gram_rate"].mean()],
        "token_repetition_rate_mean": [df["token_repetition_rate"].mean()],
        "ending_compliance_rate": [df["ending_compliance"].mean()],
    })
    return out


# ----------------------------
# Main (optional standalone use)
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_path", type=str, required=True)
    parser.add_argument("--patch_only_path", type=str, required=True)
    parser.add_argument("--patch_replay_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    ensure_dir(f"{args.output_dir}/plots")

    all_rows = []

    model_inputs = {
        "baseline": args.baseline_path,
        "patch_only": args.patch_only_path,
        "patch_plus_replay": args.patch_replay_path,
    }

    for model_name, path in model_inputs.items():
        rows = read_jsonl(path)
        for row in rows:
            all_rows.append(compute_row_metrics(row, model_name=model_name))

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(f"{args.output_dir}/raw_per_sample_metrics.csv", index=False, encoding="utf-8-sig")

    overall_df = pd.concat([summarize_group(g).assign(model=m) for m, g in raw_df.groupby("model")], ignore_index=True)
    overall_df.to_csv(f"{args.output_dir}/summary_overall.csv", index=False, encoding="utf-8-sig")

    # simple plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(overall_df["model"], overall_df["ending_compliance_rate"])
    ax.set_title("Ending Compliance by Model")
    ax.set_ylabel("ending_compliance_rate")
    plt.tight_layout()
    plt.savefig(f"{args.output_dir}/plots/overall_ending_compliance.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
