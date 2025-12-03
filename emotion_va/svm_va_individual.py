#!/usr/bin/env python3
"""
Train separate SVM regressors to predict valence and arousal
from review text using labels stored in reviews.sqlite.

Assumes:
- Database at ../db/reviews.sqlite
- Table `reviews` with column `content`
- Table `review_vad` with columns: review_pk, valence, arousal

Trains:
- One SVR model for valence
- One SVR model for arousal

Uses an 80/20 train–test split and prints R², MAE, RMSE for each target.
"""

import sqlite3
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DB_PATH = Path("../db/reviews.sqlite")


def load_data(db_path: Path):
    """Load (text, valence, arousal) from the database."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT r.content, rv.valence, rv.arousal
        FROM reviews AS r
        JOIN review_vad AS rv
            ON r.review_pk = rv.review_pk
        WHERE rv.valence IS NOT NULL
          AND rv.arousal IS NOT NULL
        """
    )

    texts = []
    vals = []
    aros = []

    for content, valence, arousal in cur.fetchall():
        if content is None:
            continue
        texts.append(content)
        vals.append(float(valence))
        aros.append(float(arousal))

    conn.close()

    X = np.array(texts, dtype=object)
    y_val = np.array(vals, dtype=float)
    y_aro = np.array(aros, dtype=float)

    return X, y_val, y_aro


def print_regression_metrics(name: str, y_true, y_pred):
    """Print R², MAE, RMSE for a single target."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = mse ** 0.5

    print(f"\n=== {name} Metrics (Test Set) ===")
    print(f"R²   : {r2:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")


def main():
    print("Loading data...")
    X, y_val, y_aro = load_data(DB_PATH)
    print(f"Loaded {len(X)} labeled reviews.")

    # 80/20 split, same split used for both valence and arousal
    X_train, X_test, y_val_train, y_val_test, y_aro_train, y_aro_test = train_test_split(
        X,
        y_val,
        y_aro,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    # Shared TF-IDF representation for both tasks
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
    )

    print("Fitting TF-IDF vectorizer on training data...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # -------- Valence model --------
    print("\nTraining SVR for valence...")
    svr_val = SVR(kernel="rbf", C=1.0, epsilon=0.1)
    svr_val.fit(X_train_vec, y_val_train)

    print("Evaluating valence model...")
    y_val_pred = svr_val.predict(X_test_vec)
    print_regression_metrics("Valence", y_val_test, y_val_pred)

    # -------- Arousal model --------
    print("\nTraining SVR for arousal...")
    svr_aro = SVR(kernel="rbf", C=1.0, epsilon=0.1)
    svr_aro.fit(X_train_vec, y_aro_train)

    print("Evaluating arousal model...")
    y_aro_pred = svr_aro.predict(X_test_vec)
    print_regression_metrics("Arousal", y_aro_test, y_aro_pred)


if __name__ == "__main__":
    main()
