#!/usr/bin/env python3
"""
Train a Random Forest regression model to predict review-level valence and arousal
from review text (weak labels from NRC VAD), and visualize predictions.

Assumes:
- Database at ../db/reviews.sqlite
- Table `reviews` with column `content`
- Table `review_vad_dominant_polarity` with columns: review_pk, valence, arousal

Outputs:
- Metrics (R², MAE, RMSE) for valence and arousal
- True vs predicted scatter plots saved in ./plots
"""

import sqlite3
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

DB_PATH = Path("../db/reviews.sqlite")
OUT_DIR = Path("./plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    y = np.array(targets, dtype=float)  # shape (n_samples, 2)
    return X, y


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
    plt.title(f"True vs Predicted {label} (Random Forest)")
    plt.tight_layout()

    save_path = OUT_DIR / filename
    plt.savefig(save_path, dpi=300)
    print(f"Saved {label} plot to: {save_path}")

    plt.show()


def main():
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
        random_state=42,
        shuffle=True,
    )

    # Pipeline: TF-IDF -> Multi-output Random Forest regression
    model = make_pipeline(
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
        ),
        MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                n_jobs=-1,
                random_state=42,
            )
        ),
    )

    print("Training Random Forest regressor...")
    model.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = model.predict(X_test)

    # Overall variance-weighted R² across both outputs
    r2_overall = r2_score(y_test, y_pred, multioutput="variance_weighted")

    dims = ["valence", "arousal"]
    metrics = {}

    for i, name in enumerate(dims):
        y_true_i = y_test[:, i]
        y_pred_i = y_pred[:, i]

        r2 = r2_score(y_true_i, y_pred_i)
        mae = mean_absolute_error(y_true_i, y_pred_i)
        mse = mean_squared_error(y_true_i, y_pred_i)
        rmse = mse ** 0.5  # RMSE

        metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}

        # Plot true vs predicted for this dimension
        plot_true_vs_pred(
            y_true_i,
            y_pred_i,
            label=name.capitalize(),
            filename=f"rf_{name}_true_vs_pred.png",
        )

    print("\n=== Random Forest Regression Test Metrics ===")
    print(f"Overall R² (variance-weighted): {r2_overall:.4f}")
    for name, m in metrics.items():
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")


if __name__ == "__main__":
    main()
