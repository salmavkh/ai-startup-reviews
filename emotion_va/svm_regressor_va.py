#!/usr/bin/env python3
"""
pip install scikit-learn matplotlib numpy

Train an SVM regressor to predict review-level valence and arousal
from review text using the labels stored in reviews.sqlite.

Adds:
- Saves regression plots (true vs predicted) for valence + arousal
- Saves residual plots for valence + arousal
- Writes a small metrics.txt in the plots folder

Assumes:
- Database at ../db/reviews.sqlite
- Table `reviews` with column `content`
- Table `review_vad_dominant_polarity` with columns: review_pk, valence, arousal
"""

import sqlite3
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

DB_PATH = Path("../db/reviews.sqlite")
OUT_DIR = Path("./plots")


def load_data(db_path: Path):
    """Load (text, [valence, arousal]) pairs from the database."""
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
        """
    )

    texts = []
    targets = []

    for content, valence, arousal in cur.fetchall():
        if content is None:
            continue
        texts.append(content)
        targets.append([float(valence), float(arousal)])

    conn.close()

    X = np.array(texts, dtype=object)
    y = np.array(targets, dtype=float)  # shape (n_samples, 2)
    return X, y


def save_true_vs_pred_plot(y_true, y_pred, name: str, out_dir: Path):
    """
    Scatter: true vs predicted + y=x reference line.
    """
    out_path = out_dir / f"{name}_true_vs_pred.png"

    # axis limits based on both arrays
    lo = float(np.min([y_true.min(), y_pred.min()]))
    hi = float(np.max([y_true.max(), y_pred.max()]))

    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.35)
    plt.plot([lo, hi], [lo, hi])  # y=x reference line
    plt.xlabel(f"True {name}")
    plt.ylabel(f"Predicted {name}")
    plt.title(f"{name.capitalize()}: True vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def save_residual_plot(y_true, y_pred, name: str, out_dir: Path):
    """
    Residual plot: predicted vs residuals (y_true - y_pred).
    """
    out_path = out_dir / f"{name}_residuals.png"
    residuals = y_true - y_pred

    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.35)
    plt.axhline(0)
    plt.xlabel(f"Predicted {name}")
    plt.ylabel("Residual (true - pred)")
    plt.title(f"{name.capitalize()}: Residuals vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    X, y = load_data(DB_PATH)
    print(f"Loaded {len(X)} reviews.")

    # 80/20 train–test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    # Pipeline: TF-IDF -> SVM (multi-output regression for [valence, arousal])
    model = make_pipeline(
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),   # unigrams + bigrams
        ),
        MultiOutputRegressor(
            SVR(kernel="rbf", C=1.0, epsilon=0.1)
        ),
    )

    print("Training SVM regressor...")
    model.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = model.predict(X_test)

    # Overall (variance-weighted) R^2 across both outputs
    r2_overall = r2_score(y_test, y_pred, multioutput="variance_weighted")

    # Per-dimension metrics + plots
    metrics = {}
    dims = ["valence", "arousal"]

    plot_paths = []
    for i, name in enumerate(dims):
        y_true_i = y_test[:, i]
        y_pred_i = y_pred[:, i]

        r2 = r2_score(y_true_i, y_pred_i)
        mae = mean_absolute_error(y_true_i, y_pred_i)
        rmse = mean_squared_error(y_true_i, y_pred_i) ** 0.5

        metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}

        plot_paths.append(save_true_vs_pred_plot(y_true_i, y_pred_i, name, OUT_DIR))
        plot_paths.append(save_residual_plot(y_true_i, y_pred_i, name, OUT_DIR))

    print("\n=== Test Metrics ===")
    print(f"Overall R² (variance-weighted): {r2_overall:.4f}")
    for name, m in metrics.items():
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")

    # Save metrics to a text file too (handy in Colab / logging)
    metrics_path = OUT_DIR / "metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== Test Metrics ===\n")
        f.write(f"Overall R² (variance-weighted): {r2_overall:.6f}\n\n")
        for name in dims:
            m = metrics[name]
            f.write(f"{name}:\n")
            f.write(f"  R²   : {m['R2']:.6f}\n")
            f.write(f"  MAE  : {m['MAE']:.6f}\n")
            f.write(f"  RMSE : {m['RMSE']:.6f}\n\n")

    print("\nSaved plots:")
    for p in plot_paths:
        print(f"  - {p}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
