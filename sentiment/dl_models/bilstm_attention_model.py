#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BiLSTM + Attention (Colab-ready, prefers CUDA if available)

Install (Colab GPU):
  pip install torch scikit-learn pandas numpy

Install (local CPU/macOS):
  pip install torch scikit-learn pandas numpy

Run (CPU):
  python bilstm_attention_colab.py --db reviews.sqlite --epochs 6 --batch-size 128 --max-len 256 --save models/bilstm_attn_colab

Run (GPU, e.g., Google Colab):
  python bilstm_attention_colab.py --db reviews.sqlite --epochs 6 --batch-size 128 --max-len 256 --save models/bilstm_attn_colab

Others:
- Labels:
  • Use ONLY 1★ vs 5★ by default (see the block labeled "Mode: binary (1★ vs 5★)").
  • Or switch to 1–2★ vs 4–5★ (commented block labeled "Alternative 1–2★ vs 4–5★").
  • To include neutral (3★), run with: --include-neutral yes  (the code path prints "Mode: 3-class (neg/neu/pos)").

Notes:
- If you use pretrained embeddings (optional), add:
    --emb-path glove.6B.200d.txt --emb-dim 200
- Adjust speed with:
    --max-len, --batch-size, --min-freq, --max-vocab
"""

import argparse, json, math, os, random, re
from pathlib import Path
from collections import Counter
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# project helpers
from helper import load_reviews, split_per_startup, label_stats

RANDOM_STATE = 42
PAD, UNK = "<pad>", "<unk>"

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)
    # keep common punctuation; place '-' first to avoid range parsing
    text = re.sub(r"[^-a-z0-9'!?., ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def build_vocab(texts: List[str], min_freq: int = 2, max_size: int = 200000) -> Tuple[Dict[str,int], Dict[int,str]]:
    cnt = Counter()
    for t in texts:
        cnt.update(simple_tokenize(t))
    most = [(w, c) for w, c in cnt.items() if c >= min_freq]
    most.sort(key=lambda x: (-x[1], x[0]))
    if max_size: most = most[:max_size]
    stoi = {PAD:0, UNK:1}
    for w,_ in most:
        if w not in stoi: stoi[w] = len(stoi)
    itos = {i:w for w,i in stoi.items()}
    return stoi, itos

def encode_text(text: str, stoi: Dict[str,int]) -> List[int]:
    return [stoi.get(t, stoi[UNK]) for t in simple_tokenize(text)]

class ReviewsSeqDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray, stoi: Dict[str,int]):
        self.ids = [encode_text(t, stoi) for t in texts]
        self.labels = labels
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx: int):
        return self.ids[idx], int(self.labels[idx])

def collate_pad(batch, pad_idx=0, max_len=None):
    seqs, ys = zip(*batch)
    if max_len is not None:
        seqs = [s[:max_len] for s in seqs]
    lengths = [len(s) for s in seqs]
    maxL = max(lengths) if lengths else 1
    x = torch.full((len(seqs), maxL), pad_idx, dtype=torch.long)
    for i, s in enumerate(seqs):
        if len(s) > 0: x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    mask = (x != pad_idx).float()
    return x, y, mask

class AttnPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
    def forward(self, H, mask):
        scores = self.v(torch.tanh(self.proj(H))).squeeze(-1)   # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        alpha = torch.softmax(scores, dim=1)                    # [B,T]
        ctx = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)       # [B,H]
        return ctx, alpha

class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, num_labels: int,
                 pad_idx: int, emb_matrix: np.ndarray | None = None, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        if emb_matrix is not None:
            with torch.no_grad(): self.embedding.weight[:] = torch.tensor(emb_matrix)
        self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = AttnPool(hidden*2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden*2, num_labels)
    def forward(self, x, mask):
        E = self.embedding(x)      # [B,T,emb]
        H, _ = self.lstm(E)        # [B,T,2H]
        ctx, alpha = self.attn(H, mask)  # [B,2H], [B,T]
        out = self.fc(self.dropout(ctx))
        return out, alpha

def load_txt_embeddings(path: str, stoi: Dict[str,int], emb_dim: int) -> np.ndarray:
    print(f"[emb] loading {path} (dim={emb_dim}) …")
    mat = np.random.normal(0, 0.1, size=(len(stoi), emb_dim)).astype("float32")
    found = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) <= emb_dim: continue
            w = parts[0]
            if w in stoi:
                vec = np.asarray(parts[1:1+emb_dim], dtype="float32")
                if vec.shape[0] == emb_dim:
                    mat[stoi[w]] = vec; found += 1
    print(f"[emb] matched {found}/{len(stoi)} tokens")
    return mat

@torch.no_grad()
def evaluate(model, loader, device, label_names):
    model.eval()
    all_preds, all_true, total_loss, n = [], [], 0.0, 0
    loss_fn = nn.CrossEntropyLoss()
    for xb, yb, mask in loader:
        xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)
        logits, _ = model(xb, mask)
        loss = loss_fn(logits, yb)
        bs = yb.size(0); total_loss += loss.item() * bs; n += bs
        preds = torch.argmax(logits, dim=-1)
        all_preds.append(preds.cpu().numpy()); all_true.append(yb.cpu().numpy())
    y_true, y_pred = np.concatenate(all_true), np.concatenate(all_preds)
    return {
        "loss": total_loss / max(1,n),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "report": classification_report(y_true, y_pred, target_names=label_names, digits=3, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred)
    }

def save_bundle(save_dir: str, model_state: dict, stoi: Dict[str,int], itos: Dict[int,str], le: LabelEncoder, meta: dict):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model_state, os.path.join(save_dir, "model_state.pt"))
    with open(os.path.join(save_dir, "vocab.json"), "w") as f: json.dump({"stoi": stoi, "itos": itos}, f)
    with open(os.path.join(save_dir, "label_encoder.json"), "w") as f: json.dump({"classes_": list(le.classes_)}, f)
    with open(os.path.join(save_dir, "meta.json"), "w") as f: json.dump(meta, f, indent=2)
    print(f"[saved] bundle → {save_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="no", choices=["yes","no"])
    ap.add_argument("--save", default="models/bilstm_attn_colab")
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-vocab", type=int, default=200000)
    ap.add_argument("--emb-dim", type=int, default=200)
    ap.add_argument("--emb-path", type=str, default=None, help="Optional .txt embeddings (glove/word2vec)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256, help="Cap sequence length in collate")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--test-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    set_seed(args.seed)

    # Load data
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

    # Split per-startup (prevents leakage)
    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=args.seed)

    # Optional sub-sampling for speed
    if 0 < args.train_frac < 1.0:
        train_df = train_df.sample(frac=args.train_frac, random_state=args.seed, stratify=train_df[label_col])
    if 0 < args.test_frac < 1.0:
        test_df = test_df.sample(frac=args.test_frac, random_state=args.seed, stratify=test_df[label_col])

    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col]); label_stats("TEST", test_df[label_col])

    # Encode labels
    le = LabelEncoder()
    ytr = le.fit_transform(train_df[label_col].values)
    yte = le.transform(test_df[label_col].values)
    label_names = list(le.classes_); num_labels = len(label_names)
    print(f"Classes: {label_names} (num_labels={num_labels})")

    # Vocab
    stoi, itos = build_vocab(train_df["content"].astype(str).tolist(), min_freq=args.min_freq, max_size=args.max_vocab)
    pad_idx = stoi[PAD]

    # Optional embeddings
    emb_matrix = None
    if args.emb_path:
        emb_matrix = load_txt_embeddings(args.emb_path, stoi, args.emb_dim)

    # Datasets / loaders
    train_ds = ReviewsSeqDataset(train_df["content"].astype(str).tolist(), ytr, stoi)
    test_ds  = ReviewsSeqDataset(test_df["content"].astype(str).tolist(),  yte, stoi)
    collate = lambda batch: collate_pad(batch, pad_idx=pad_idx, max_len=args.max_len)

    num_workers = 2 if device.type == "cuda" else 0
    pin_memory = True if device.type == "cuda" else False
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate)

    # Model / optim
    model = BiLSTMAttn(
        vocab_size=len(stoi),
        emb_dim=args.emb_dim,
        hidden=args.hidden,
        num_labels=num_labels,
        pad_idx=pad_idx,
        emb_matrix=emb_matrix,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    # Train loop + early stopping
    best_f1, patience_left, best_state = -1.0, args.patience, None
    approx_steps = math.ceil(len(train_loader) * args.epochs)
    print(f"Steps (approx): {approx_steps}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb, mask in train_loader:
            xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb, mask)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item()

        evalr = evaluate(model, test_loader, device, label_names)
        print(f"\nEpoch {epoch}/{args.epochs} | train_loss={running/max(1,len(train_loader)):.4f} | "
              f"val_loss={evalr['loss']:.4f} | acc={evalr['accuracy']:.4f} | macroF1={evalr['macro_f1']:.4f}")
        print("Validation classification report:")
        print(evalr["report"])
        print("Confusion matrix [rows=true, cols=pred]:")
        print(pd.DataFrame(evalr["cm"],
                           index=[f"true_{c}" for c in label_names],
                           columns=[f"pred_{c}" for c in label_names]))

        if evalr["macro_f1"] > best_f1 + 1e-5:
            best_f1, patience_left = evalr["macro_f1"], args.patience
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[best] New best macro-F1: {best_f1:.4f}")
        else:
            patience_left -= 1; print(f"[early-stop] No improvement. Patience left: {patience_left}")
            if patience_left <= 0: print("Stopping early."); break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save bundle
    save_bundle(
        args.save,
        model_state=model.state_dict(),
        stoi=stoi, itos=itos, le=le,
        meta={
            "num_labels": num_labels,
            "label_names": label_names,
            "emb_dim": args.emb_dim,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "min_freq": args.min_freq,
            "max_vocab": args.max_vocab,
            "max_len": args.max_len,
            "best_val_macro_f1": float(best_f1),
            "emb_path": args.emb_path,
            "include_neutral": include_neutral
        }
    )
    print("Done.")

if __name__ == "__main__":
    main()
