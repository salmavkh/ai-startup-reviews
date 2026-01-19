#!/usr/bin/env python3
"""
pip install scikit-learn matplotlib numpy

Train separate Ridge regressors to predict review-level valence and arousal
from review text using labels in reviews.sqlite.

Changes vs SVR:
- Uses word + character TF-IDF (captures arousal style cues like !!!, caps, elongation)
- Uses TWO separate models (valence != arousal)
- Clips predictions to [-1, 1]
- Saves plots: true vs pred + residuals for both dims
- Saves metrics.txt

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
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DB_PATH = Path("../db/reviews.sqlite")
OUT_DIR = Path("./plots")


def load_data(db_path: Path):
    """Load (text, valence, arousal) from SQLite."""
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
          AND r.content IS NOT NULL
        """
    )
    rows = cur.fetchall()
    conn.close()

    X = np.array([r[0] for r in rows], dtype=object)
    y_val = np.array([float(r[1]) for r in rows], dtype=float)
    y_aro = np.array([float(r[2]) for r in rows], dtype=float)
    return X, y_val, y_aro


def build_text_features():
    """
    Word TF-IDF captures semantics (valence),
    Char TF-IDF captures style/intensity (arousal cues like !!!, elongated words).
    """
    word = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=20000,
        lowercase=True,
        min_df=2,
    )
    return FeatureUnion([("word", word), ("char", char)])


def save_true_vs_pred_plot(y_true, y_pred, name: str, out_dir: Path):
    out_path = out_dir / f"{name}_true_vs_pred.png"
    lo = float(np.min([y_true.min(), y_pred.min()]))
    hi = float(np.max([y_true.max(), y_pred.max()]))

    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.25)
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel(f"True {name}")
    plt.ylabel(f"Predicted {name}")
    plt.title(f"{name.capitalize()}: True vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def save_residual_plot(y_true, y_pred, name: str, out_dir: Path):
    out_path = out_dir / f"{name}_residuals.png"
    residuals = y_true - y_pred

    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.25)
    plt.axhline(0)
    plt.xlabel(f"Predicted {name}")
    plt.ylabel("Residual (true - pred)")
    plt.title(f"{name.capitalize()}: Residuals vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def evaluate_and_plot(y_true, y_pred, name: str, out_dir: Path):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5

    paths = [
        save_true_vs_pred_plot(y_true, y_pred, name, out_dir),
        save_residual_plot(y_true, y_pred, name, out_dir),
    ]
    return {"R2": r2, "MAE": mae, "RMSE": rmse}, paths


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    X, y_val, y_aro = load_data(DB_PATH)
    print(f"Loaded {len(X)} reviews.")

    # same split for both targets
    X_train, X_test, yv_train, yv_test, ya_train, ya_test = train_test_split(
        X, y_val, y_aro, test_size=0.2, random_state=42, shuffle=True
    )

    features = build_text_features()

    # Two separate models (lets each target regularize differently if you want later)
    valence_model = Pipeline(
        [("feats", features), ("ridge", Ridge(alpha=5.0, random_state=42))]
    )
    arousal_model = Pipeline(
        [("feats", features), ("ridge", Ridge(alpha=5.0, random_state=42))]
    )

    print("Training Ridge model for valence...")
    valence_model.fit(X_train, yv_train)

    print("Training Ridge model for arousal...")
    arousal_model.fit(X_train, ya_train)

    print("Predicting...")
    yv_pred = valence_model.predict(X_test)
    ya_pred = arousal_model.predict(X_test)

    # Constrain outputs to your VA range
    yv_pred = np.clip(yv_pred, -1.0, 1.0)
    ya_pred = np.clip(ya_pred, -1.0, 1.0)

    print("Evaluating + saving plots...")
    metrics = {}
    plot_paths = []

    m_val, p_val = evaluate_and_plot(yv_test, yv_pred, "valence", OUT_DIR)
    m_aro, p_aro = evaluate_and_plot(ya_test, ya_pred, "arousal", OUT_DIR)

    metrics["valence"] = m_val
    metrics["arousal"] = m_aro
    plot_paths.extend(p_val + p_aro)

    # Optional: a simple overall score (average of both)
    r2_overall = (m_val["R2"] + m_aro["R2"]) / 2.0
    mae_overall = (m_val["MAE"] + m_aro["MAE"]) / 2.0
    rmse_overall = (m_val["RMSE"] + m_aro["RMSE"]) / 2.0

    print("\n=== Test Metrics ===")
    print(f"Overall (mean of targets): R²={r2_overall:.4f}  MAE={mae_overall:.4f}  RMSE={rmse_overall:.4f}")

    for name in ["valence", "arousal"]:
        m = metrics[name]
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")

    metrics_path = OUT_DIR / "metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== Test Metrics ===\n")
        f.write(f"Overall (mean of targets): R²={r2_overall:.6f}  MAE={mae_overall:.6f}  RMSE={rmse_overall:.6f}\n\n")
        for name in ["valence", "arousal"]:
            m = metrics[name]
            f.write(f"{name}:\n")
            f.write(f"  R²   : {m['R2']:.6f}\n")
            f.write(f"  MAE  : {m['MAE']:.6f}\n")
            f.write(f"  RMSE : {m['RMSE']:.6f}\n\n")

    print("\nSaved plots:")
    for p in plot_paths:
        print(f"  - {p}")
    print(f"Saved metrics: {metrics_path}")

    # Tip: if you want to tune alpha quickly:
    # try alpha in [1, 2, 5, 10, 20] and pick the best MAE on a val split.


if __name__ == "__main__":
    main()
