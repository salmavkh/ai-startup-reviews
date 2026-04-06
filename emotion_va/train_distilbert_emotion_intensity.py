#!/usr/bin/env python3
"""
Train DistilBERT as a multi-output regressor for taxonomy emotion intensities.

Ground truth used here is weakly supervised:
- Targets come from `emotion_intensity_rbf`.
- Those targets are produced by `build_emotion_labels_rbf.py` from review-level VA.
- Reviews flagged as low confidence in `review_vad_dominant_polarity` are excluded.

Default taxonomy is `emotweet-28`.
"""

import json
import sqlite3
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# Resolve paths from this file so the script works from any cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DB_PATH = PROJECT_ROOT / "db" / "reviews.sqlite"

TAXONOMY = "emotweet-28"
LABELS_TABLE = "emotion_intensity_rbf"

MODEL_NAME = "distilbert-base-uncased"
SEED = 42
MAX_LENGTH = 256
TEST_SIZE = 0.20
VAL_SIZE = 0.10

EPOCHS = 2
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

CHECKPOINT_DIR = SCRIPT_DIR / "train_distilbert_emotion_intensity_checkpoints"
FINAL_MODEL_DIR = SCRIPT_DIR / "train_distilbert_emotion_intensity_model"
METRICS_CSV_PATH = SCRIPT_DIR / "train_distilbert_emotion_intensity_metrics.csv"
SUMMARY_JSON_PATH = SCRIPT_DIR / "train_distilbert_emotion_intensity_summary.json"


class EmotionDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_emotion_targets(
    db_path: Path,
    taxonomy: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Returns:
      X_text: np.array[str]
      Y: np.ndarray[float32], shape (n_reviews, n_emotions)
      emotions: ordered emotion label list used as output dimension order
    """
    conn = sqlite3.connect(str(db_path))

    emotions = pd.read_sql_query(
        f"""
        SELECT DISTINCT emotion
        FROM {LABELS_TABLE}
        WHERE taxonomy = ?
        ORDER BY emotion;
        """,
        conn,
        params=(taxonomy,),
    )["emotion"].tolist()

    if not emotions:
        conn.close()
        raise ValueError(
            f"No labels found in table `{LABELS_TABLE}` for taxonomy={taxonomy!r}."
        )

    df = pd.read_sql_query(
        f"""
        SELECT
            r.review_pk,
            r.content,
            lbl.emotion,
            lbl.intensity
        FROM reviews AS r
        JOIN {LABELS_TABLE} AS lbl
          ON lbl.review_pk = r.review_pk
        JOIN review_vad_dominant_polarity AS vdp
          ON vdp.review_pk = r.review_pk
        WHERE lbl.taxonomy = ?
          AND vdp.low_confidence = 0
          AND r.content IS NOT NULL
          AND TRIM(r.content) <> '';
        """,
        conn,
        params=(taxonomy,),
    )

    conn.close()

    if df.empty:
        raise ValueError(
            "No rows after filtering by taxonomy, low_confidence=0, and non-empty text."
        )

    y_wide = (
        df.pivot_table(index="review_pk", columns="emotion", values="intensity", aggfunc="max")
        .reindex(columns=emotions)
        .fillna(0.0)
        .astype(np.float32)
    )

    x_text = (
        df.drop_duplicates("review_pk")
        .set_index("review_pk")["content"]
    )

    common_idx = x_text.index.intersection(y_wide.index)
    x_text = x_text.loc[common_idx]
    y_wide = y_wide.loc[common_idx]

    return x_text.to_numpy(dtype=object), y_wide.to_numpy(dtype=np.float32), emotions


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.asarray(preds, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)

    return {
        "mae_macro": float(mean_absolute_error(labels, preds, multioutput="uniform_average")),
        "mse_macro": float(mean_squared_error(labels, preds, multioutput="uniform_average")),
        "r2_macro": float(r2_score(labels, preds, multioutput="uniform_average")),
    }


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"DB not found: {DB_PATH}")

    print("Loading weak labels for emotion training...")
    X, Y, emotions = load_emotion_targets(DB_PATH, TAXONOMY)

    n_samples = len(X)
    print(f"Loaded {n_samples} reviews")
    print(f"Taxonomy: {TAXONOMY} ({len(emotions)} emotions)")

    if n_samples < 50:
        raise ValueError("Too few samples for stable train/val/test split.")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        Y,
        test_size=TEST_SIZE,
        random_state=SEED,
        shuffle=True,
    )

    val_fraction_in_train = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_in_train,
        random_state=SEED,
        shuffle=True,
    )

    print(
        f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_encodings = tokenizer(
        list(X_train),
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    val_encodings = tokenizer(
        list(X_val),
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    test_encodings = tokenizer(
        list(X_test),
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )

    train_dataset = EmotionDataset(train_encodings, y_train)
    val_dataset = EmotionDataset(val_encodings, y_val)
    test_dataset = EmotionDataset(test_encodings, y_test)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(emotions),
        problem_type="regression",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        overwrite_output_dir=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_r2_macro",
        greater_is_better=True,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("Training emotion regressor...")
    trainer.train()

    print("Evaluating on test split...")
    pred_out = trainer.predict(test_dataset)
    preds = np.asarray(pred_out.predictions, dtype=np.float32)
    labels = np.asarray(pred_out.label_ids, dtype=np.float32)

    mae_macro = float(mean_absolute_error(labels, preds, multioutput="uniform_average"))
    mse_macro = float(mean_squared_error(labels, preds, multioutput="uniform_average"))
    r2_macro = float(r2_score(labels, preds, multioutput="uniform_average"))

    print("\n=== Overall (macro over emotions) ===")
    print(f"MAE: {mae_macro:.6f}")
    print(f"MSE: {mse_macro:.6f}")
    print(f"R2 : {r2_macro:.6f}")

    rows = []
    for idx, emotion in enumerate(emotions):
        y_true = labels[:, idx]
        y_pred = preds[:, idx]
        rows.append(
            {
                "emotion": emotion,
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "mse": float(mean_squared_error(y_true, y_pred)),
                "r2": float(r2_score(y_true, y_pred)),
                "true_mean": float(np.mean(y_true)),
                "pred_mean": float(np.mean(y_pred)),
                "true_nonzero_pct": float(np.mean(y_true > 0) * 100.0),
            }
        )

    per_emotion_df = pd.DataFrame(rows).sort_values("r2", ascending=False)
    per_emotion_df.to_csv(METRICS_CSV_PATH, index=False)
    print(f"Saved per-emotion metrics: {METRICS_CSV_PATH}")

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(FINAL_MODEL_DIR))
    tokenizer.save_pretrained(str(FINAL_MODEL_DIR))
    with (FINAL_MODEL_DIR / "emotions.json").open("w", encoding="utf-8") as f:
        json.dump(emotions, f, indent=2)
    print(f"Saved model to: {FINAL_MODEL_DIR}")

    summary = {
        "taxonomy": TAXONOMY,
        "label_table": LABELS_TABLE,
        "label_type": "weak_label",
        "n_samples": int(n_samples),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "mae_macro": mae_macro,
        "mse_macro": mse_macro,
        "r2_macro": r2_macro,
    }
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()
