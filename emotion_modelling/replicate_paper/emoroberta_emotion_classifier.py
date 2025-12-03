#!/usr/bin/env python3
"""
Fine-tune EmoRoBERTa on your TA4-tagged emotion dataset.

- Base model: arpanghoshal/EmoRoBERTa (TF checkpoint, loaded into PyTorch)
- Labels: emotions_distilbert_ta4.top1_label
- Filter: only keep rows with top1_conf >= min_conf (default: 0.7)
- Split: 80/20 per startup (same as classical ML scripts)
- Saves: fine-tuned model + tokenizer to output_dir
"""

import argparse
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

from datasets import Dataset

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from helper import (
    split_per_startup,   # 80/20 per startup
    label_stats,         # quick label counts
)

RANDOM_STATE = 42


# ------------------------ DB LOADING ------------------------ #

def load_emotion_labels_from_db(
    db_path: str,
    min_conf: float = 0.7,
    min_text_chars: int = 5,
) -> pd.DataFrame:
    """
    Load reviews + TA4 emotion tags from SQLite.

    - Joins reviews with emotions_distilbert_ta4
    - Keeps only rows where:
        * top1_conf >= min_conf
        * content is non-empty and at least min_text_chars

    Returns a DataFrame with columns:
        review_pk, startup_id, content, label (top1 emotion)
    """
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"ERROR: DB not found at {db_path}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    sql = """
    SELECT
        r.review_pk,
        r.startup_id,
        r.content,
        e.top1_label AS label,
        e.top1_conf
    FROM emotions_distilbert_ta4 e
    JOIN reviews r ON e.review_pk = r.review_pk
    WHERE
        e.top1_conf >= :min_conf
        AND r.content IS NOT NULL
        AND TRIM(r.content) <> ''
        AND length(r.content) >= :min_chars;
    """

    df = pd.read_sql_query(
        sql,
        conn,
        params={"min_conf": float(min_conf), "min_chars": int(min_text_chars)},
    )
    conn.close()

    df = df.dropna(subset=["content", "label"]).reset_index(drop=True)
    return df


# ------------------------ METRICS ------------------------ #

def compute_metrics_builder(id2label):
    """Return a compute_metrics function for Trainer using accuracy + macro/weighted F1."""

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro")
        f1_weighted = f1_score(labels, preds, average="weighted")

        return {
            "accuracy": acc,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
        }

    return compute_metrics


# ------------------------ MAIN ------------------------ #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--db",
        default="./reviews.sqlite",
        help="Path to SQLite DB (default: ./reviews.sqlite)",
    )
    ap.add_argument(
        "--min-conf",
        type=float,
        default=0.7,
        help="Minimum top1_conf to accept TA4 label as ground truth (default: 0.7)",
    )
    ap.add_argument(
        "--min-text-chars",
        type=int,
        default=5,
        help="Ignore reviews with content shorter than this many characters",
    )
    ap.add_argument(
        "--model-name",
        default="arpanghoshal/EmoRoBERTa",
        help="HF model name (default: arpanghoshal/EmoRoBERTa)",
    )
    ap.add_argument(
        "--output-dir",
        default="./emoroberta_emotion_ta4",
        help="Where to save fine-tuned model",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args()

    # 1) Load TA4-tagged data from DB
    df = load_emotion_labels_from_db(
        args.db,
        min_conf=args.min_conf,
        min_text_chars=args.min_text_chars,
    )
    if df.empty:
        print(
            "ERROR: No rows found after filtering. "
            "Check that emotions_distilbert_ta4 is populated and min_conf isn't too high.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"Loaded {len(df)} tagged reviews from "
        f"{df['startup_id'].nunique()} startups (min_conf={args.min_conf})."
    )

    label_col = "label"
    uniq = sorted(df[label_col].unique().tolist())
    if len(uniq) < 2:
        print(
            f"ERROR: Need at least 2 emotion classes for training, found: {uniq}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Emotion classes:", uniq)
    label_stats("ALL", df[label_col])

    # Map labels to ints
    label2id = {lab: i for i, lab in enumerate(uniq)}
    id2label = {i: lab for lab, i in label2id.items()}
    df["label_id"] = df[label_col].map(label2id)

    # 2) 80/20 split per startup
    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col])
    label_stats("TEST", test_df[label_col])

    # 3) HuggingFace Datasets
    train_ds = Dataset.from_pandas(
        train_df[["content", "label_id"]].rename(columns={"content": "text"})
    )
    test_ds = Dataset.from_pandas(
        test_df[["content", "label_id"]].rename(columns={"content": "text"})
    )

    # 4) Tokenizer & model (load EmoRoBERTa, then replace head)
    print(f"Loading base model from TF checkpoint: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Load EmoRoBERTa exactly as trained (original num_labels, TF checkpoint)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        from_tf=True,
    )

    # Patch the classification head to match our label space
    num_labels = len(uniq)
    hidden_size = base_model.config.hidden_size

    # Update config and model attributes to reflect new labels
    base_model.config.num_labels = num_labels
    base_model.config.id2label = id2label
    base_model.config.label2id = label2id
    base_model.num_labels = num_labels  # <<< important for loss reshaping

    # EmoRoBERTa is roberta-based, so classifier has out_proj
    if hasattr(base_model, "classifier") and hasattr(base_model.classifier, "out_proj"):
        base_model.classifier.out_proj = torch.nn.Linear(hidden_size, num_labels)
    else:
        # Generic fallback: replace classifier entirely
        base_model.classifier = torch.nn.Linear(hidden_size, num_labels)

    model = base_model

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
        )

    train_ds_tok = train_ds.map(preprocess, batched=True)
    test_ds_tok = test_ds.map(preprocess, batched=True)

    # HF Datasets keep original columns; tell Trainer which are labels
    train_ds_tok = train_ds_tok.remove_columns(["text"])
    test_ds_tok = test_ds_tok.remove_columns(["text"])
    train_ds_tok = train_ds_tok.rename_column("label_id", "labels")
    test_ds_tok = test_ds_tok.rename_column("label_id", "labels")
    train_ds_tok.set_format("torch")
    test_ds_tok.set_format("torch")

    # 5) TrainingArguments & Trainer
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        logging_steps=50,
        logging_dir=f"{args.output_dir}/logs",
        save_total_limit=2,
        seed=RANDOM_STATE,
        report_to="none",  # avoid wandb/other integrations by default
    )

    compute_metrics = compute_metrics_builder(id2label)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds_tok,
        eval_dataset=test_ds_tok,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 6) Train
    print(
        f"Fine-tuning {args.model_name} (EmoRoBERTa encoder + new {len(uniq)}-label head) "
        "on TA4-tagged reviews …"
    )
    trainer.train()

    # 7) Final evaluation
    print("\n=== Evaluation on test split (EmoRoBERTa student) ===")
    eval_results = trainer.evaluate()
    for k, v in eval_results.items():
        print(f"{k}: {v}")

    # Optional: detailed per-class report
    preds = trainer.predict(test_ds_tok)
    y_true = preds.label_ids
    y_pred = np.argmax(preds.predictions, axis=-1)
    print("\nPer-class classification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[id2label[i] for i in range(len(id2label))],
            digits=3,
        )
    )

    # 8) Save model + tokenizer
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nSaved fine-tuned EmoRoBERTa student to: {args.output_dir}")


if __name__ == "__main__":
    main()