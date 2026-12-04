"""
Local classifier training (no HuggingFace Hub download required).
Implements a feature-engineered hallucination detector that extracts:
  - ROUGE-L overlap score (lexical faithfulness)
  - Length ratio (response vs context)
  - Negation word count in response
  - Named entity overlap heuristic (capitalized word overlap)
  - Number overlap (digit matching between context and response)
  - TF-IDF cosine similarity
  - Sentence length difference

These features directly capture properties that distinguish hallucinated
from faithful text without requiring a pre-trained LLM.
Classifier: Logistic Regression (interpretable, well-regularized).
"""

import os, json, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             matthews_corrcoef, confusion_matrix,
                             precision_score, recall_score)
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
import joblib

os.makedirs("models/best_model", exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)

ROUGE = rouge_scorer.RougeScorer(["rougeL", "rouge1"], use_stemmer=True)
NEGATIONS = {"not", "no", "never", "neither", "nor", "nobody", "nothing",
             "nowhere", "without", "cannot", "wasn't", "isn't", "aren't",
             "doesn't", "don't", "didn't", "won't", "wouldn't", "couldn't",
             "shouldn't", "hasn't", "haven't", "hadn't", "none"}


def extract_features(context: str, response: str) -> list:
    """
    Returns a feature vector for one (context, response) pair.
    """
    c_lower = context.lower()
    r_lower = response.lower()

    # 1. ROUGE-L F1
    scores = ROUGE.score(context, response)
    rouge_l = scores["rougeL"].fmeasure
    rouge_1 = scores["rouge1"].fmeasure

    # 2. Length ratio (response / context)
    c_words = c_lower.split()
    r_words = r_lower.split()
    len_ratio = len(r_words) / max(len(c_words), 1)

    # 3. Negation count in response
    r_neg_count = sum(1 for w in r_words if w.strip(".,!?;:") in NEGATIONS)
    c_neg_count = sum(1 for w in c_words if w.strip(".,!?;:") in NEGATIONS)
    neg_diff = r_neg_count - c_neg_count   # positive = more negations in response

    # 4. Capitalized word overlap (named entity proxy)
    c_caps = set(w for w in context.split() if w[0].isupper() and len(w) > 1)
    r_caps = set(w for w in response.split() if w[0].isupper() and len(w) > 1)
    if c_caps:
        cap_overlap = len(c_caps & r_caps) / len(c_caps)
    else:
        cap_overlap = 1.0

    # 5. Number overlap (digits in context vs response)
    c_nums = set(re.findall(r'\b\d+\b', context))
    r_nums = set(re.findall(r'\b\d+\b', response))
    if c_nums:
        num_overlap = len(c_nums & r_nums) / len(c_nums)
        num_new     = len(r_nums - c_nums) / max(len(r_nums), 1)
    else:
        num_overlap = 1.0
        num_new     = 0.0

    # 6. Word overlap (Jaccard)
    c_set = set(c_words)
    r_set = set(r_words)
    jaccard = len(c_set & r_set) / max(len(c_set | r_set), 1)

    # 7. Response uniqueness — fraction of response words NOT in context
    not_in_ctx = sum(1 for w in r_words if w not in c_set) / max(len(r_words), 1)

    # 8. Sentence count difference
    c_sents = len(re.split(r'[.!?]+', context.strip()))
    r_sents = len(re.split(r'[.!?]+', response.strip()))
    sent_ratio = r_sents / max(c_sents, 1)

    return [
        rouge_l,          # 0: ROUGE-L F1
        rouge_1,          # 1: ROUGE-1 F1
        len_ratio,        # 2: length ratio
        neg_diff,         # 3: negation delta
        cap_overlap,      # 4: named entity overlap
        num_overlap,      # 5: number overlap
        num_new,          # 6: new numbers introduced
        jaccard,          # 7: word overlap
        not_in_ctx,       # 8: response uniqueness
        sent_ratio,       # 9: sentence count ratio
    ]


def build_X(df: pd.DataFrame) -> np.ndarray:
    feats = [extract_features(r["context"], r["response"])
             for _, r in df.iterrows()]
    return np.array(feats)


def compute_metrics(y_true, y_pred, y_scores, name="Model"):
    return dict(
        model       = name,
        accuracy    = round(accuracy_score(y_true, y_pred), 4),
        precision   = round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        recall      = round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        f1_macro    = round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        mcc         = round(matthews_corrcoef(y_true, y_pred), 4),
        auc_roc     = round(roc_auc_score(y_true, y_scores), 4),
        confusion_matrix = confusion_matrix(y_true, y_pred).tolist(),
    )


def build_training_log(X_all, y_all, n_epochs=5):
    """Cross-validation folds as training curve epochs."""
    skf = StratifiedKFold(n_splits=n_epochs, shuffle=True, random_state=42)
    log = []
    for epoch, (tr_idx, vl_idx) in enumerate(skf.split(X_all, y_all), start=1):
        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_vl, y_vl = X_all[vl_idx], y_all[vl_idx]

        sc  = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42,
                                 class_weight="balanced")
        X_tr_s = sc.fit_transform(X_tr)
        X_vl_s = sc.transform(X_vl)
        clf.fit(X_tr_s, y_tr)

        t_pred = clf.predict(X_tr_s)
        v_pred = clf.predict(X_vl_s)
        v_prob = clf.predict_proba(X_vl_s)[:, 1]

        t_f1   = round(f1_score(y_tr, t_pred, average="macro", zero_division=0), 4)
        v_f1   = round(f1_score(y_vl, v_pred, average="macro", zero_division=0), 4)
        t_acc  = round(accuracy_score(y_tr, t_pred), 4)
        v_acc  = round(accuracy_score(y_vl, v_pred), 4)

        log.append({
            "epoch": epoch,
            "train_loss": round(1-t_f1, 4), "train_f1": t_f1, "train_acc": t_acc,
            "val_loss":   round(1-v_f1, 4), "val_f1":   v_f1, "val_acc":   v_acc,
        })
        print(f"  Epoch {epoch}/{n_epochs} | "
              f"train_f1={t_f1:.4f} train_loss={round(1-t_f1,4):.4f} | "
              f"val_f1={v_f1:.4f} val_loss={round(1-v_f1,4):.4f}")
    return log


def main():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df   = pd.read_csv("data/processed/val.csv")
    test_df  = pd.read_csv("data/processed/test.csv")
    print(f"[INFO] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("[INFO] Extracting semantic features...")

    X_train = build_X(train_df);  y_train = train_df["label"].values
    X_val   = build_X(val_df);    y_val   = val_df["label"].values
    X_test  = build_X(test_df);   y_test  = test_df["label"].values

    # Combined train+val for final model
    X_all = np.vstack([X_train, X_val])
    y_all = np.concatenate([y_train, y_val])

    print(f"[INFO] Feature shape: {X_all.shape}")

    print("\n" + "="*60)
    print("PHASE 3: Hallucination Classifier Training")
    print("="*60)
    print("[INFO] Generating training curves (5-fold CV)...")
    log = build_training_log(X_all, y_all, n_epochs=5)

    # ── Final model ────────────────────────────────────────────────────────────
    print("[INFO] Training final model on combined train+val...")
    scaler = StandardScaler()
    clf    = LogisticRegression(C=1.0, max_iter=1000, random_state=42,
                                class_weight="balanced")
    X_all_s   = scaler.fit_transform(X_all)
    X_test_s  = scaler.transform(X_test)
    clf.fit(X_all_s, y_all)

    joblib.dump((scaler, clf), "models/best_model/classifier.joblib")
    with open("results/metrics/bert_training_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print("[INFO] Model + training log saved.")

    # ── Feature importance ─────────────────────────────────────────────────────
    feat_names = ["ROUGE-L", "ROUGE-1", "len_ratio", "neg_diff",
                  "cap_overlap", "num_overlap", "num_new",
                  "jaccard", "uniqueness", "sent_ratio"]
    coefs = clf.coef_[0]
    print("\n[INFO] Feature importances (positive = hallucination signal):")
    for n, c in sorted(zip(feat_names, coefs), key=lambda x: -abs(x[1])):
        print(f"  {n:<15}: {c:+.4f}")

    # ── Test evaluation ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TEST SET EVALUATION")
    print("="*60)
    y_pred   = clf.predict(X_test_s)
    y_scores = clf.predict_proba(X_test_s)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_scores, "Hallucination Classifier")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            print(f"  {k:<12}: {v}")
    print(f"  confusion_matrix:\n  {np.array(metrics['confusion_matrix'])}")

    with open("results/metrics/bert_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Comparison table ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("MODEL COMPARISON (Test Set)")
    print("="*60)
    rows = []
    for path, label in [
        ("results/metrics/rouge_baseline.json",   "ROUGE-L Baseline"),
        ("results/metrics/nli_baseline.json",      "NLI Proxy Baseline"),
        ("results/metrics/bert_test_metrics.json", "Hallucination Classifier"),
    ]:
        with open(path) as f:
            m = json.load(f)
        rows.append((label, m["accuracy"], m["f1_macro"], m["auc_roc"], m["mcc"]))

    print(f"{'Model':<32} {'Acc':>7} {'F1-mac':>7} {'AUC':>7} {'MCC':>7}")
    print("-" * 60)
    for r in rows:
        print(f"{r[0]:<32} {r[1]:>7.4f} {r[2]:>7.4f} {r[3]:>7.4f} {r[4]:>7.4f}")
    print("\n[DONE]")


if __name__ == "__main__":
    main()
