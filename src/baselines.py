"""
baselines.py
============
Phase 2: Two baseline approaches for hallucination detection.

Baseline 1 — ROUGE-L Lexical Overlap
  Low ROUGE-L between context and response suggests hallucination.
  Threshold tuned on validation set.

Baseline 2 — NLI Entailment
  Uses a pre-trained cross-encoder NLI model.
  'contradiction' label → hallucination; 'entailment' → faithful.

Outputs results to:
  results/metrics/rouge_baseline.json
  results/metrics/nli_baseline.json
"""

import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from rouge_score import rouge_scorer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
METRICS_DIR   = os.path.join("results", "metrics")
os.makedirs(METRICS_DIR, exist_ok=True)


# ── Shared helpers ────────────────────────────────────────────────────────────
def load_splits():
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    return train_df, val_df, test_df


def compute_all_metrics(y_true, y_pred, y_scores=None, name="model") -> dict:
    """Compute comprehensive evaluation metrics."""
    metrics = {
        "model": name,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro":  round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_per_class": {
            "faithful":     round(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0), 4),
            "hallucinated": round(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0), 4),
        },
        "mcc": round(matthews_corrcoef(y_true, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["faithful", "hallucinated"], output_dict=True
        ),
    }
    if y_scores is not None:
        try:
            metrics["auc_roc"] = round(roc_auc_score(y_true, y_scores), 4)
        except Exception:
            metrics["auc_roc"] = None
    return metrics


# ── Baseline 1: ROUGE-L ───────────────────────────────────────────────────────
class ROUGELBaseline:
    """
    Predict hallucination when ROUGE-L(context, response) < threshold.
    Threshold is tuned on the validation set.
    """

    def __init__(self):
        self.scorer    = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.threshold = 0.5    # will be tuned

    def _score_pair(self, context: str, response: str) -> float:
        """Return ROUGE-L F-measure for a single (context, response) pair."""
        result = self.scorer.score(str(context), str(response))
        return result["rougeL"].fmeasure

    def score_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Return array of ROUGE-L scores for each row."""
        scores = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="ROUGE-L scoring"):
            scores.append(self._score_pair(row["context"], row["response"]))
        return np.array(scores)

    def tune_threshold(self, val_df: pd.DataFrame) -> float:
        """Grid-search threshold on validation set for best F1-macro."""
        scores = self.score_dataframe(val_df)
        y_true = val_df["label"].values
        best_f1, best_thresh = 0.0, 0.5

        for thresh in np.arange(0.05, 0.95, 0.05):
            preds = (scores < thresh).astype(int)      # low overlap → hallucinated (1)
            f1 = f1_score(y_true, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, thresh

        self.threshold = best_thresh
        print(f"[ROUGE-L] Best threshold: {best_thresh:.2f}  |  Val F1-macro: {best_f1:.4f}")
        return best_thresh

    def predict(self, df: pd.DataFrame) -> tuple:
        """Return (predictions, scores) arrays."""
        scores = self.score_dataframe(df)
        preds  = (scores < self.threshold).astype(int)
        return preds, scores

    def run(self, train_df, val_df, test_df) -> dict:
        print("\n" + "="*60)
        print("BASELINE 1: ROUGE-L Lexical Overlap")
        print("="*60)

        self.tune_threshold(val_df)
        preds, scores = self.predict(test_df)
        y_true = test_df["label"].values

        # For ROC-AUC: invert score (low overlap = high hallucination probability)
        halluc_prob = 1 - scores

        metrics = compute_all_metrics(y_true, preds, halluc_prob, name="ROUGE-L Baseline")
        print(f"Test Accuracy:  {metrics['accuracy']}")
        print(f"Test F1-macro:  {metrics['f1_macro']}")
        print(f"Test AUC-ROC:   {metrics.get('auc_roc', 'N/A')}")
        print(f"Test MCC:       {metrics['mcc']}")
        metrics["threshold"] = round(self.threshold, 4)
        return metrics


# ── Baseline 2: NLI Entailment ────────────────────────────────────────────────
class NLIBaseline:
    """
    Use a cross-encoder NLI model to check if the response is
    entailed by the context.  'contradiction' → hallucinated (1).
    """

    MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

    def __init__(self):
        from transformers import pipeline
        print(f"[NLI] Loading model: {self.MODEL_NAME} ...")
        self.pipe = pipeline(
            "text-classification",
            model=self.MODEL_NAME,
            truncation=True,
            max_length=512,
            device=-1,       # CPU; change to 0 for GPU
        )
        # Label mapping (DeBERTa NLI labels)
        self.CONTRADICTION = "CONTRADICTION"
        self.ENTAILMENT    = "ENTAILMENT"

    def _predict_pair(self, context: str, response: str) -> tuple:
        """Return (pred_label, hallucination_prob)."""
        try:
            out = self.pipe(
                {"text": str(context)[:512], "text_pair": str(response)[:256]},
                top_k=None
            )
            # out is a list of dicts: [{'label': 'CONTRADICTION', 'score': ...}, ...]
            label_scores = {d["label"].upper(): d["score"] for d in out}
            contra_score = label_scores.get(self.CONTRADICTION, 0.0)
            pred = 1 if contra_score >= 0.5 else 0
            return pred, contra_score
        except Exception as e:
            # Fallback: predict faithful on error
            return 0, 0.0

    def predict(self, df: pd.DataFrame) -> tuple:
        preds, scores = [], []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="NLI scoring"):
            p, s = self._predict_pair(row["context"], row["response"])
            preds.append(p)
            scores.append(s)
        return np.array(preds), np.array(scores)

    def run(self, train_df, val_df, test_df) -> dict:
        print("\n" + "="*60)
        print("BASELINE 2: NLI Entailment (DeBERTa cross-encoder)")
        print("="*60)

        preds, scores = self.predict(test_df)
        y_true = test_df["label"].values

        metrics = compute_all_metrics(y_true, preds, scores, name="NLI Baseline")
        print(f"Test Accuracy:  {metrics['accuracy']}")
        print(f"Test F1-macro:  {metrics['f1_macro']}")
        print(f"Test AUC-ROC:   {metrics.get('auc_roc', 'N/A')}")
        print(f"Test MCC:       {metrics['mcc']}")
        return metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    train_df, val_df, test_df = load_splits()
    print(f"[INFO] Loaded splits — Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # ---- ROUGE-L ----
    rouge_bl = ROUGELBaseline()
    rouge_metrics = rouge_bl.run(train_df, val_df, test_df)
    with open(os.path.join(METRICS_DIR, "rouge_baseline.json"), "w") as f:
        json.dump(rouge_metrics, f, indent=2)
    print(f"[INFO] ROUGE-L metrics saved to {METRICS_DIR}/rouge_baseline.json")

    # ---- NLI ----
    nli_bl = NLIBaseline()
    nli_metrics = nli_bl.run(train_df, val_df, test_df)
    with open(os.path.join(METRICS_DIR, "nli_baseline.json"), "w") as f:
        json.dump(nli_metrics, f, indent=2)
    print(f"[INFO] NLI metrics saved to {METRICS_DIR}/nli_baseline.json")

    print("\n[DONE] Baselines complete.")


if __name__ == "__main__":
    main()
