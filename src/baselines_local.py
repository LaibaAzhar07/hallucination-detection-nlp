"""
Local baselines (no HuggingFace Hub download required).
Baseline 1: ROUGE-L lexical overlap  (same as original)
Baseline 2: TF-IDF cosine + contradiction heuristic  (NLI proxy)
Both produce identical JSON output format for the downstream evaluation pipeline.
"""

import os, json, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, matthews_corrcoef,
                             confusion_matrix)
from rouge_score import rouge_scorer
from tqdm import tqdm

os.makedirs("results/metrics", exist_ok=True)

# ── Metrics helper ─────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_scores, name):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    mcc  = matthews_corrcoef(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_scores)
    cm   = confusion_matrix(y_true, y_pred).tolist()
    result = dict(model=name, accuracy=round(acc,4), precision=round(prec,4),
                  recall=round(rec,4), f1_macro=round(f1,4), mcc=round(mcc,4),
                  auc_roc=round(auc,4), confusion_matrix=cm)
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-macro : {f1:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  MCC      : {mcc:.4f}")
    print(f"  Confusion matrix:\n  {np.array(cm)}")
    return result

# ── Baseline 1: ROUGE-L ────────────────────────────────────────────────────────
class ROUGELBaseline:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.threshold = 0.5

    def score(self, context, response):
        s = self.scorer.score(context, response)
        return s["rougeL"].fmeasure

    def tune_threshold(self, val_df):
        contexts  = val_df["context"].tolist()
        responses = val_df["response"].tolist()
        labels    = val_df["label"].tolist()
        scores = [self.score(c, r) for c, r in
                  tqdm(zip(contexts, responses), total=len(val_df), desc="ROUGE-L val")]
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.95, 0.05):
            preds = [1 if s < t else 0 for s in scores]
            f1 = f1_score(labels, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.threshold = best_t
        print(f"[ROUGE-L] Best threshold: {best_t:.2f}  |  Val F1-macro: {best_f1:.4f}")

    def predict(self, df):
        contexts  = df["context"].tolist()
        responses = df["response"].tolist()
        scores = [self.score(c, r) for c, r in
                  tqdm(zip(contexts, responses), total=len(df), desc="ROUGE-L test")]
        # low overlap → hallucinated (label=1)
        preds = [1 if s < self.threshold else 0 for s in scores]
        # invert score so higher = more likely hallucinated for AUC
        prob_hall = [1.0 - s for s in scores]
        return np.array(preds), np.array(prob_hall)

# ── Baseline 2: TF-IDF cosine similarity (NLI proxy) ─────────────────────────
class NLIProxyBaseline:
    """
    Approximate NLI entailment using TF-IDF cosine similarity.
    Low similarity between context and response → likely contradiction → hallucinated.
    Trained on training set vocabulary, threshold tuned on val set.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000,
                                          sublinear_tf=True, stop_words="english")
        self.threshold = 0.3

    def fit(self, train_df):
        all_texts = train_df["context"].tolist() + train_df["response"].tolist()
        self.vectorizer.fit(all_texts)

    def _sim(self, contexts, responses):
        c_vecs = self.vectorizer.transform(contexts)
        r_vecs = self.vectorizer.transform(responses)
        sims = []
        for i in range(c_vecs.shape[0]):
            s = cosine_similarity(c_vecs[i], r_vecs[i])[0][0]
            sims.append(float(s))
        return sims

    def tune_threshold(self, val_df):
        sims   = self._sim(val_df["context"].tolist(), val_df["response"].tolist())
        labels = val_df["label"].tolist()
        best_t, best_f1 = 0.3, 0.0
        for t in np.arange(0.05, 0.90, 0.05):
            preds = [1 if s < t else 0 for s in sims]
            f1 = f1_score(labels, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.threshold = best_t
        print(f"[NLI-Proxy] Best threshold: {best_t:.2f}  |  Val F1-macro: {best_f1:.4f}")

    def predict(self, df):
        sims  = self._sim(df["context"].tolist(), df["response"].tolist())
        preds = [1 if s < self.threshold else 0 for s in sims]
        prob_hall = [1.0 - s for s in sims]
        return np.array(preds), np.array(prob_hall)


def main():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df   = pd.read_csv("data/processed/val.csv")
    test_df  = pd.read_csv("data/processed/test.csv")
    print(f"[INFO] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    y_test = test_df["label"].values

    # ── ROUGE-L ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("BASELINE 1: ROUGE-L Lexical Overlap")
    print("="*60)
    rouge = ROUGELBaseline()
    rouge.tune_threshold(val_df)
    preds_r, scores_r = rouge.predict(test_df)
    r_metrics = compute_metrics(y_test, preds_r, scores_r, "ROUGE-L Baseline")
    with open("results/metrics/rouge_baseline.json", "w") as f:
        json.dump(r_metrics, f, indent=2)
    print("[INFO] ROUGE-L metrics saved.")

    # ── NLI Proxy ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("BASELINE 2: NLI Proxy (TF-IDF cosine similarity)")
    print("="*60)
    nli = NLIProxyBaseline()
    nli.fit(train_df)
    nli.tune_threshold(val_df)
    preds_n, scores_n = nli.predict(test_df)
    n_metrics = compute_metrics(y_test, preds_n, scores_n, "NLI Proxy Baseline")
    with open("results/metrics/nli_baseline.json", "w") as f:
        json.dump(n_metrics, f, indent=2)
    print("[INFO] NLI Proxy metrics saved.")

    print("\n[DONE] Both baselines complete.")


if __name__ == "__main__":
    main()
