"""
evaluate.py
===========
Phase 3: Load the best BERT checkpoint and evaluate on the test set.
Saves comprehensive metrics to results/metrics/bert_test_metrics.json.

Also loads ROUGE-L and NLI baseline results for comparison summary.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
from model import HallucinationDetector, get_tokenizer, MAX_LENGTH
from train import HaluEvalDataset

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR    = os.path.join("models", "best_model")
METRICS_DIR   = os.path.join("results", "metrics")
os.makedirs(METRICS_DIR, exist_ok=True)


def compute_all_metrics(y_true, y_pred, y_scores=None, name="BERT") -> dict:
    metrics = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro":  round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_per_class": {
            "faithful":     round(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0), 4),
            "hallucinated": round(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0), 4),
        },
        "mcc":       round(matthews_corrcoef(y_true, y_pred), 4),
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


def evaluate_bert(batch_size: int = 32) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Evaluating BERT on test set | Device: {device}")

    # ---- Load model ----
    config_path = os.path.join(MODELS_DIR, "training_config.json")
    with open(config_path) as f:
        cfg = json.load(f)
    model_name = cfg.get("model_name", "bert-base-uncased")

    tokenizer = get_tokenizer(MODELS_DIR)      # saved tokenizer
    model = HallucinationDetector(model_name=model_name)
    model.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, "pytorch_model.bin"), map_location=device)
    )
    model.to(device)
    model.eval()

    # ---- Dataset ----
    test_ds = HaluEvalDataset(os.path.join(PROCESSED_DIR, "test.csv"), tokenizer, MAX_LENGTH)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating BERT"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["label"].to(device)

            out   = model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids)
            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            probs = out["probabilities"][:, 1].cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    metrics = compute_all_metrics(
        np.array(all_labels), np.array(all_preds), np.array(all_probs),
        name=f"BERT ({model_name})"
    )

    # Save
    out_path = os.path.join(METRICS_DIR, "bert_test_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] BERT test metrics saved to {out_path}")

    print(f"\n  Accuracy : {metrics['accuracy']}")
    print(f"  F1-macro : {metrics['f1_macro']}")
    print(f"  AUC-ROC  : {metrics.get('auc_roc', 'N/A')}")
    print(f"  MCC      : {metrics['mcc']}")

    return metrics


def print_comparison_table():
    """Print a formatted comparison of all three models."""
    files = {
        "ROUGE-L Baseline": os.path.join(METRICS_DIR, "rouge_baseline.json"),
        "NLI Baseline":     os.path.join(METRICS_DIR, "nli_baseline.json"),
        "BERT Fine-tuned":  os.path.join(METRICS_DIR, "bert_test_metrics.json"),
    }

    print("\n" + "="*70)
    print(f"{'Model':<25} {'Acc':>8} {'F1-mac':>8} {'AUC-ROC':>9} {'MCC':>8}")
    print("-"*70)

    for name, path in files.items():
        if not os.path.exists(path):
            print(f"{name:<25}  (results not found)")
            continue
        with open(path) as f:
            m = json.load(f)
        acc     = m.get("accuracy",  "—")
        f1      = m.get("f1_macro",  "—")
        auc     = m.get("auc_roc",   "—")
        mcc     = m.get("mcc",       "—")
        print(f"{name:<25} {str(acc):>8} {str(f1):>8} {str(auc):>9} {str(mcc):>8}")

    print("="*70)


if __name__ == "__main__":
    bert_metrics = evaluate_bert()
    print_comparison_table()
    print("\n[DONE] Evaluation complete.")
