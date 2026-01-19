#!/usr/bin/env python3
"""
pip install scikit-learn xgboost

Train an XGBoost regressor to predict review-level valence and arousal
from review text using labels stored in reviews.sqlite.

Assumes:
- Database at ../db/reviews.sqlite
- Table `reviews` with column `content`
- Table `review_vad_dominant_polarity` with columns: review_pk, valence, arousal

Trains:
- One MultiOutputRegressor(XGBRegressor) that predicts [valence, arousal]
  jointly from TF-IDF features.

Uses an 80/20 train–test split and prints R², MAE, RMSE for each target
and an overall variance-weighted R².
"""

import sqlite3
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

DB_PATH = Path("../db/reviews.sqlite")


def load_data(db_path: Path):
    """Load (text, [valence, arousal]) from the database."""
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
        if content is None:
            continue
        texts.append(content)
        targets.append([float(valence), float(arousal)])

    conn.close()

    X = np.array(texts, dtype=object)
    y = np.array(targets, dtype=float)  # shape (n_samples, 2)
    return X, y


def main():
    print("Loading data...")
    X, y = load_data(DB_PATH)
    print(f"Loaded {len(X)} labeled reviews.")

    # 80/20 train–test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    # Pipeline: TF-IDF -> XGBoost (multi-output)
    model = make_pipeline(
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
        ),
        MultiOutputRegressor(
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                n_jobs=-1,
                tree_method="hist",  # fast default; drop if your xgboost is old
            )
        ),
    )

    print("Training XGBoost regressor...")
    model.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = model.predict(X_test)

    # Overall variance-weighted R²
    r2_overall = r2_score(y_test, y_pred, multioutput="variance_weighted")

    dims = ["valence", "arousal"]
    metrics = {}

    for i, name in enumerate(dims):
        y_true_i = y_test[:, i]
        y_pred_i = y_pred[:, i]

        r2 = r2_score(y_true_i, y_pred_i)
        mae = mean_absolute_error(y_true_i, y_pred_i)
        mse = mean_squared_error(y_true_i, y_pred_i)
        rmse = mse ** 0.5

        metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}

    print("\n=== Test Metrics ===")
    print(f"Overall R² (variance-weighted): {r2_overall:.4f}")
    for name, m in metrics.items():
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")


if __name__ == "__main__":
    main()
