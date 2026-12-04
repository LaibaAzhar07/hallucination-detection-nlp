"""
data_loader.py
==============
Phase 1: Dataset acquisition, preprocessing, and splitting for the
Hallucination Detection project.

Dataset: HaluEval (pminervini/HaluEval) from HuggingFace Hub
  - qa_samples  : Question-Answer hallucination pairs
  - dialogue_samples : Dialogue hallucination pairs
  - summarization_samples : Summarization hallucination pairs

Output:
  - data/processed/train.csv
  - data/processed/val.csv
  - data/processed/test.csv
  - data/processed/dataset_stats.json
"""

import os
import json
import random
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from collections import Counter

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DIR       = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ── 1. Download HaluEval ──────────────────────────────────────────────────────
def download_halueval(subset: str = "qa_samples") -> pd.DataFrame:
    """
    Download one HaluEval subset from HuggingFace Hub.

    Parameters
    ----------
    subset : str
        One of 'qa_samples', 'dialogue_samples', 'summarization_samples'.

    Returns
    -------
    pd.DataFrame with columns: context, response, label (0=faithful, 1=hallucinated)
    """
    print(f"[INFO] Downloading HaluEval subset: {subset} ...")
    ds = load_dataset("pminervini/HaluEval", subset, trust_remote_code=True)

    rows = []
    split_name = "data" if "data" in ds else list(ds.keys())[0]
    for item in ds[split_name]:
        if subset == "qa_samples":
            context  = f"Question: {item.get('question', '')} | Knowledge: {item.get('knowledge', '')}"
            faithful = item.get("right_answer", "")
            halluc   = item.get("hallucinated_answer", "")
        elif subset == "dialogue_samples":
            context  = item.get("dialogue_history", "")
            faithful = item.get("right_response", "")
            halluc   = item.get("hallucinated_response", "")
        elif subset == "summarization_samples":
            context  = item.get("document", "")[:1024]   # truncate long docs
            faithful = item.get("right_summary", "")
            halluc   = item.get("hallucinated_summary", "")
        else:
            continue

        rows.append({"context": context, "response": faithful, "label": 0})
        rows.append({"context": context, "response": halluc,   "label": 1})

    df = pd.DataFrame(rows)
    raw_path = os.path.join(RAW_DIR, f"{subset}.csv")
    df.to_csv(raw_path, index=False)
    print(f"[INFO] Saved {len(df):,} rows to {raw_path}")
    return df


# ── 2. Preprocess ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text, truncate extreme lengths, drop nulls.
    """
    df = df.dropna(subset=["context", "response"]).copy()
    df["context"]  = df["context"].str.strip().str[:1024]
    df["response"] = df["response"].str.strip().str[:512]
    # Remove rows where both context and response are empty strings
    df = df[(df["context"].str.len() > 5) & (df["response"].str.len() > 5)]
    return df.reset_index(drop=True)


# ── 3. Balance classes ────────────────────────────────────────────────────────
def balance_classes(df: pd.DataFrame, strategy: str = "oversample") -> pd.DataFrame:
    """
    Balance hallucinated vs faithful label counts.
    strategy: 'oversample' (minority) | 'undersample' (majority)
    """
    counts = Counter(df["label"])
    print(f"[INFO] Class distribution before balancing: {dict(counts)}")

    if strategy == "oversample":
        majority_n = max(counts.values())
        parts = []
        for label_val, count in counts.items():
            subset = df[df["label"] == label_val]
            if count < majority_n:
                extra = subset.sample(majority_n - count, replace=True, random_state=SEED)
                subset = pd.concat([subset, extra])
            parts.append(subset)
        df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    elif strategy == "undersample":
        minority_n = min(counts.values())
        df = df.groupby("label").apply(
            lambda x: x.sample(minority_n, random_state=SEED)
        ).reset_index(drop=True)

    print(f"[INFO] Class distribution after balancing: {dict(Counter(df['label']))}")
    return df


# ── 4. Split ──────────────────────────────────────────────────────────────────
def split_dataset(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15):
    """
    Stratified train/val/test split.
    Returns (train_df, val_df, test_df).
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=SEED, stratify=df["label"]
    )
    relative_val = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_df, test_size=relative_val, random_state=SEED, stratify=train_df["label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ── 5. Stats ──────────────────────────────────────────────────────────────────
def compute_stats(train_df, val_df, test_df) -> dict:
    stats = {}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        stats[name] = {
            "total": len(df),
            "faithful": int((df["label"] == 0).sum()),
            "hallucinated": int((df["label"] == 1).sum()),
            "avg_context_len": round(df["context"].str.len().mean(), 1),
            "avg_response_len": round(df["response"].str.len().mean(), 1),
        }
    return stats


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Download all three subsets
    dfs = []
    for subset in ["qa_samples", "dialogue_samples", "summarization_samples"]:
        try:
            df = download_halueval(subset)
            df["task"] = subset.replace("_samples", "")
            dfs.append(df)
        except Exception as e:
            print(f"[WARN] Could not load {subset}: {e}")

    if not dfs:
        raise RuntimeError("No HaluEval subsets could be downloaded.")

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"\n[INFO] Combined dataset: {len(full_df):,} rows")

    # Preprocess
    full_df = preprocess(full_df)
    print(f"[INFO] After preprocessing: {len(full_df):,} rows")

    # Balance
    full_df = balance_classes(full_df, strategy="oversample")

    # Split
    train_df, val_df, test_df = split_dataset(full_df)
    print(f"\n[INFO] Split sizes — Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # Save
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR,   "val.csv"),   index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR,  "test.csv"),  index=False)

    # Stats
    stats = compute_stats(train_df, val_df, test_df)
    stats_path = os.path.join(PROCESSED_DIR, "dataset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[INFO] Dataset statistics saved to {stats_path}")
    print(json.dumps(stats, indent=2))
    print("\n[DONE] Data pipeline complete.")


if __name__ == "__main__":
    main()
