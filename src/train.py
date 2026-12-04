"""
train.py
========
Phase 3: Fine-tune BERT/RoBERTa for hallucination detection.

Usage:
  python src/train.py                      # defaults: bert-base-uncased, 3 epochs
  python src/train.py --model roberta-base --epochs 5 --batch_size 16

Saves:
  models/best_model/   — best checkpoint by val F1
  results/metrics/bert_training_log.json
"""

import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from model import HallucinationDetector, get_tokenizer, tokenize_batch, MAX_LENGTH

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR    = os.path.join("models")
METRICS_DIR   = os.path.join("results", "metrics")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Dataset ───────────────────────────────────────────────────────────────────
class HaluEvalDataset(Dataset):
    """
    PyTorch Dataset wrapping the processed CSV splits.
    """

    def __init__(self, csv_path: str, tokenizer, max_length: int = MAX_LENGTH):
        self.df        = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row     = self.df.iloc[idx]
        context = str(row["context"])
        response = str(row["response"])
        label   = int(row["label"])

        enc = self.tokenizer(
            context,
            response,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc.get("token_type_ids", torch.zeros(self.max_length, dtype=torch.long)).squeeze(0) if "token_type_ids" in enc else torch.zeros(self.max_length, dtype=torch.long),
            "label":          torch.tensor(label, dtype=torch.long),
        }


# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    for batch in tqdm(loader, desc=f"Epoch {epoch} [train]"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                    token_type_ids=token_type_ids, labels=labels)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = out["logits"].argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1


def evaluate(model, loader, device, desc="val"):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"[{desc}]"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["label"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, labels=labels)

            total_loss += out["loss"].item()
            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            probs = out["probabilities"][:, 1].cpu().numpy()   # hallucinated prob
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    avg_loss = total_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1, all_preds, all_labels, all_probs


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Model: {args.model_name} | Epochs: {args.epochs} | Batch: {args.batch_size}")

    # ---- Tokenizer + Datasets ----
    tokenizer = get_tokenizer(args.model_name)

    train_ds = HaluEvalDataset(os.path.join(PROCESSED_DIR, "train.csv"), tokenizer, args.max_length)
    val_ds   = HaluEvalDataset(os.path.join(PROCESSED_DIR, "val.csv"),   tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # ---- Model ----
    model = HallucinationDetector(model_name=args.model_name, dropout=args.dropout)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Trainable parameters: {total_params:,}")

    # ---- Optimizer + Scheduler ----
    no_decay = ["bias", "LayerNorm.weight"]
    grouped_params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ---- Training loop ----
    best_val_f1 = 0.0
    training_log = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        val_loss, val_f1, _, _, _ = evaluate(model, val_loader, device, desc="val")

        log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_f1":   round(train_f1,   4),
            "val_loss":   round(val_loss,   4),
            "val_f1":     round(val_f1,     4),
        }
        training_log.append(log)
        print(f"Epoch {epoch}/{args.epochs}  |  Train Loss: {train_loss:.4f}  F1: {train_f1:.4f}  |  Val Loss: {val_loss:.4f}  F1: {val_f1:.4f}")

        # Save best checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_dir = os.path.join(MODELS_DIR, "best_model")
            os.makedirs(best_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(best_dir, "pytorch_model.bin"))
            tokenizer.save_pretrained(best_dir)
            # Save config info
            with open(os.path.join(best_dir, "training_config.json"), "w") as f:
                json.dump(vars(args), f, indent=2)
            print(f"  [CHECKPOINT] Saved best model (val F1: {best_val_f1:.4f})")

    # ---- Save training log ----
    log_path = os.path.join(METRICS_DIR, "bert_training_log.json")
    with open(log_path, "w") as f:
        json.dump({"best_val_f1": round(best_val_f1, 4), "log": training_log}, f, indent=2)
    print(f"\n[INFO] Training log saved to {log_path}")
    print(f"[DONE] Best val F1: {best_val_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BERT hallucination detector")
    parser.add_argument("--model_name",   type=str,   default="bert-base-uncased")
    parser.add_argument("--epochs",       type=int,   default=3)
    parser.add_argument("--batch_size",   type=int,   default=16)
    parser.add_argument("--lr",           type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout",      type=float, default=0.3)
    parser.add_argument("--max_length",   type=int,   default=MAX_LENGTH)
    args = parser.parse_args()
    main(args)
