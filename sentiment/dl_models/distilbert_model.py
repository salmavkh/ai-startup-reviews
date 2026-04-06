#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DistilBERT fine-tuning (Colab-ready, prefers CUDA)

Install (Colab GPU):
  pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
  pip install transformers scikit-learn pandas numpy

Install (local CPU/macOS):
  pip install transformers scikit-learn pandas numpy torch

Run (CPU):
  python distilbert_colab.py --db reviews.sqlite --epochs 3 --batch-size 32 --save models/distilbert_colab

Run (GPU, e.g., Google Colab):
  python distilbert_colab.py --db reviews.sqlite --epochs 3 --batch-size 32 --save models/distilbert_colab

Others:
- Labels:
  • Use ONLY 1★ vs 5★ by default (see the block labeled "Mode: binary (1★ vs 5★)").
  • Or switch to 1–2★ vs 4–5★ (commented block labeled "Alternative 1–2★ vs 4–5★").
  • To include neutral (3★), run with: --include-neutral yes  (the code path prints "Mode: 3-class (neg/neu/pos)").
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse, json, math, random
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

# Project helpers
from helper import load_reviews, split_per_startup, label_stats

RANDOM_STATE = 42

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class ReviewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray, tokenizer, max_len: int):
        self.texts, self.labels, self.tok, self.max_len = texts, labels, tokenizer, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx: int):
        enc = self.tok(
            self.texts[idx],
            truncation=True, max_length=self.max_len, add_special_tokens=True,
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

@torch.no_grad()
def evaluate(model, loader, device, label_names):
    model.eval()
    all_preds, all_true, total_loss, n = [], [], 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        loss, logits = out.loss, out.logits
        bs = batch["input_ids"].size(0)
        total_loss += loss.item() * bs; n += bs
        preds = torch.argmax(logits, dim=-1)
        all_preds.append(preds.cpu().numpy()); all_true.append(batch["labels"].cpu().numpy())
    y_true, y_pred = np.concatenate(all_true), np.concatenate(all_preds)
    return {
        "loss": total_loss / max(1, n),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "report": classification_report(y_true, y_pred, target_names=label_names, digits=3, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred),
    }

def save_bundle(save_dir: str, model, tokenizer, label_encoder: LabelEncoder, meta: dict):
    import pickle
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(os.path.join(save_dir, "model"))
    tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
    with open(os.path.join(save_dir, "label_encoder.pkl"), "wb") as f: pickle.dump(label_encoder, f)
    with open(os.path.join(save_dir, "meta.json"), "w") as f: json.dump(meta, f, indent=2)
    print(f"[saved] bundle → {save_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="no", choices=["yes","no"])
    ap.add_argument("--save", default="models/distilbert_colab")
    ap.add_argument("--model-name", default="distilbert-base-uncased")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--test-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    set_seed(args.seed)

    df = load_reviews(args.db, language=args.lang)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")

    include_neutral = (args.include_neutral == "yes")
    if include_neutral:
        label_col = "label"; print("Mode: 3-class (neg/neu/pos)")
    else:
        # --------- Mode: binary (1★ vs 5★) ----------
        before = len(df)
        df = df[df["rating_15"].isin([1, 5])].copy()
        kept = len(df)
        print(f"Mode: binary (1★ vs 5★). Kept: {kept} of {before} reviews.")
        df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r == 1 else "positive")
        label_col = "label_bin"

        # ----- Alternative 1–2★ vs 4–5★ (commented) -----
        # before = len(df)
        # df = df[df["rating_15"].isin([1, 2, 4, 5])].copy()
        # kept = len(df)
        # print(f"Mode: binary (1–2★ vs 4–5★). Kept: {kept} of {before} reviews.")
        # df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r in (1,2) else "positive")
        # label_col = "label_bin"
        # -----------------------------------------------

    if df[label_col].nunique() < 2:
        print("ERROR: need at least 2 classes."); return
    label_stats("ALL", df[label_col])

    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=args.seed)
    if 0 < args.train_frac < 1.0:
        train_df = train_df.sample(frac=args.train_frac, random_state=args.seed, stratify=train_df[label_col])
    if 0 < args.test_frac < 1.0:
        test_df = test_df.sample(frac=args.test_frac, random_state=args.seed, stratify=test_df[label_col])
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col]); label_stats("TEST", test_df[label_col])

    le = LabelEncoder()
    ytr = le.fit_transform(train_df[label_col].values)
    yte = le.transform(test_df[label_col].values)
    label_names = list(le.classes_); num_labels = len(label_names)
    print(f"Classes: {label_names} (num_labels={num_labels})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = ReviewsDataset(train_df["content"].astype(str).tolist(), ytr, tokenizer, args.max_len)
    test_ds  = ReviewsDataset(test_df["content"].astype(str).tolist(),  yte, tokenizer, args.max_len)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=(8 if device.type=="cuda" else None))

    num_workers = 2 if device.type == "cuda" else 0
    pin_memory = True if device.type == "cuda" else False
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collator)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels).to(device)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(train_loader) / max(1, args.grad_accum)) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"Steps: total={total_steps} warmup={warmup_steps}")

    best_macro_f1, patience_left, best_state = -1.0, args.patience, None
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, step_in_epoch = 0.0, 0
        optimizer.zero_grad()
        for batch in train_loader:
            step_in_epoch += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += loss.item()
            if (step_in_epoch % args.grad_accum) == 0:
                if use_amp:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                scheduler.step(); optimizer.zero_grad()

        eval_res = evaluate(model, test_loader, device, label_names)
        print(f"\nEpoch {epoch}/{args.epochs} | train_loss={running_loss/max(1,len(train_loader)):.4f} | "
              f"val_loss={eval_res['loss']:.4f} | acc={eval_res['accuracy']:.4f} | macroF1={eval_res['macro_f1']:.4f}")
        print("Validation classification report:")
        print(eval_res["report"])
        print("Confusion matrix [rows=true, cols=pred]:")
        print(pd.DataFrame(
            eval_res["cm"],
            index=[f"true_{c}" for c in label_names],
            columns=[f"pred_{c}" for c in label_names]
        ))

        if eval_res["macro_f1"] > best_macro_f1 + 1e-5:
            best_macro_f1, patience_left = eval_res["macro_f1"], args.patience
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[best] New best macro-F1: {best_macro_f1:.4f}")
        else:
            patience_left -= 1; print(f"[early-stop] No improvement. Patience left: {patience_left}")
            if patience_left <= 0: print("Stopping early."); break

    if best_state is not None: model.load_state_dict(best_state)

    save_bundle(
        args.save, model, tokenizer, le,
        meta={
            "model_name": args.model_name,
            "num_labels": num_labels,
            "label_names": label_names,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "best_val_macro_f1": float(best_macro_f1),
            "include_neutral": include_neutral
        }
    )
    print("Done.")

if __name__ == "__main__":
    main()
