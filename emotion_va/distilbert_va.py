#!/usr/bin/env python3
"""
pip install transformers torch scikit-learn matplotlib numpy

DistilBERT regression for valence & arousal.

- Loads review text + [valence, arousal] from SQLite.
- Fine-tunes distilbert-base-uncased with a regression head.
- Uses 80/20 train–test split.
- Reports R², MAE, RMSE for valence and arousal.
- Saves true vs predicted scatter plots to ./plots.
"""

import sqlite3
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

DB_PATH = Path("../db/reviews.sqlite")
OUT_DIR = Path("./plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"
SEED = 42
MAX_LENGTH = 256  # you can bump to 512 if needed


def load_data(db_path: Path):
    """
    Load (text, [valence, arousal]) pairs from the database.
    Only keeps rows with non-null valence/arousal and non-empty content.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT r.content, rv.valence, rv.arousal
        FROM reviews AS r
        JOIN review_vad_dominant_polarity AS rv
            ON r.review_pk = rv.review_pk
        WHERE rv.valence IS NOT NULL
          AND rv.arousal IS NOT NULL
          AND rv.low_confidence = 0
        """
    )

    texts = []
    targets = []

    for content, valence, arousal in cur.fetchall():
        if content is None or content.strip() == "":
            continue
        texts.append(content)
        targets.append([float(valence), float(arousal)])

    conn.close()

    X = np.array(texts, dtype=object)
    y = np.array(targets, dtype=float)  # (n_samples, 2)
    return X, y


class ReviewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings  # dict of tensors
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def plot_true_vs_pred(y_true, y_pred, label, filename):
    """
    Scatter plot of true vs predicted values for one dimension.
    Saves to OUT_DIR / filename and also shows the plot.
    """
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, s=10, alpha=0.3)

    # 45-degree line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1)

    plt.xlabel(f"True {label}")
    plt.ylabel(f"Predicted {label}")
    plt.title(f"True vs Predicted {label} (DistilBERT)")
    plt.tight_layout()

    save_path = OUT_DIR / filename
    plt.savefig(save_path, dpi=300)
    print(f"Saved {label} plot to: {save_path}")

    plt.show()


def main():
    # Reproducibility
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("Loading data...")
    X, y = load_data(DB_PATH)
    n_samples = len(X)
    print(f"Loaded {n_samples} reviews with V/A labels.")

    if n_samples < 10:
        print("Too few samples for a meaningful split. Check your data.")
        return

    # 80/20 train–test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        shuffle=True,
    )

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Tokenize
    train_encodings = tokenizer(
        list(X_train),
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

    train_dataset = ReviewsDataset(train_encodings, y_train)
    test_dataset = ReviewsDataset(test_encodings, y_test)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="regression",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./distilbert_va_checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_r2_overall",
        greater_is_better=True,
        seed=SEED,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # logits shape: (batch, 2), labels shape: (batch, 2)
        y_pred = logits
        y_true = labels

        metrics = {}
        # Overall variance-weighted R²
        metrics["r2_overall"] = r2_score(y_true, y_pred, multioutput="variance_weighted")

        # Per-dimension
        dims = ["valence", "arousal"]
        for i, name in enumerate(dims):
            y_true_i = y_true[:, i]
            y_pred_i = y_pred[:, i]

            r2 = r2_score(y_true_i, y_pred_i)
            mae = mean_absolute_error(y_true_i, y_pred_i)
            mse = mean_squared_error(y_true_i, y_pred_i)
            rmse = mse ** 0.5

            metrics[f"r2_{name}"] = r2
            metrics[f"mae_{name}"] = mae
            metrics[f"rmse_{name}"] = rmse

        return metrics

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,  # using test as eval for logging
        compute_metrics=compute_metrics,
    )

    print("Training DistilBERT regressor...")
    trainer.train()

    print("Evaluating on test set...")
    preds = trainer.predict(test_dataset)
    y_pred = preds.predictions  # (n_test, 2)
    y_true = preds.label_ids    # (n_test, 2)

    # Final metrics
    r2_overall = r2_score(y_true, y_pred, multioutput="variance_weighted")
    dims = ["valence", "arousal"]
    metrics = {}

    for i, name in enumerate(dims):
        y_true_i = y_true[:, i]
        y_pred_i = y_pred[:, i]

        r2 = r2_score(y_true_i, y_pred_i)
        mae = mean_absolute_error(y_true_i, y_pred_i)
        mse = mean_squared_error(y_true_i, y_pred_i)
        rmse = mse ** 0.5

        metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}

        plot_true_vs_pred(
            y_true_i,
            y_pred_i,
            label=name.capitalize(),
            filename=f"distilbert_{name}_true_vs_pred.png",
        )

    print("\n=== DistilBERT Regression Test Metrics ===")
    print(f"Overall R² (variance-weighted): {r2_overall:.4f}")
    for name, m in metrics.items():
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")


if __name__ == "__main__":
    main()
