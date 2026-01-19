#!/usr/bin/env python3
"""
pip install scikit-learn matplotlib numpy optuna

Ridge regression for valence & arousal with Optuna hyperparameter tuning.

- Uses TF-IDF text features + MultiOutput Ridge.
- Tunes alpha, max_features, and ngram range via Optuna.
- 80/20 train–test split, 3-fold CV on the train split for tuning.
- Evaluates on test set and visualizes true vs predicted for both V and A.

Assumes:
- Database at ../db/reviews.sqlite
- Table `reviews` with column `content`
- Table `review_vad_dominant_polarity` with columns: review_pk, valence, arousal
"""

import sqlite3
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import optuna
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    make_scorer,
)
from sklearn.pipeline import make_pipeline

DB_PATH = Path("../db/reviews.sqlite")
OUT_DIR = Path("./plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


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
    plt.title(f"True vs Predicted {label} (Ridge + Optuna)")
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
        random_state=SEED,
        shuffle=True,
    )

    # Scorer: variance-weighted R² across both outputs
    scorer = make_scorer(r2_score, multioutput="variance_weighted")

    def objective(trial: optuna.Trial) -> float:
        # Hyperparameters to tune
        alpha = trial.suggest_float("alpha", 1e-3, 10.0, log=True)
        max_features = trial.suggest_int("max_features", 3000, 20000, step=1000)
        ngram_max = trial.suggest_int("ngram_max", 1, 2)

        model = make_pipeline(
            TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, ngram_max),
            ),
            MultiOutputRegressor(
                Ridge(alpha=alpha, random_state=SEED)
            ),
        )

        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scorer, n_jobs=-1)

        # We want to maximize R², but Optuna minimizes objective → return negative
        mean_score = scores.mean()
        return -mean_score

    print("Starting Optuna study for Ridge hyperparameters...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=60, show_progress_bar=False)

    print("\nBest trial:")
    print(f"  Value (negative R²): {study.best_value:.4f}")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    # Train final model on full training set using best params
    best_alpha = study.best_trial.params["alpha"]
    best_max_features = study.best_trial.params["max_features"]
    best_ngram_max = study.best_trial.params["ngram_max"]

    final_model = make_pipeline(
        TfidfVectorizer(
            max_features=best_max_features,
            ngram_range=(1, best_ngram_max),
        ),
        MultiOutputRegressor(
            Ridge(alpha=best_alpha, random_state=SEED)
        ),
    )

    print("\nTraining final Ridge model with best hyperparameters...")
    final_model.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = final_model.predict(X_test)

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
        rmse = mse ** 0.5

        metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}

        # Plot true vs predicted for this dimension
        plot_true_vs_pred(
            y_true_i,
            y_pred_i,
            label=name.capitalize(),
            filename=f"ridge_opt_{name}_true_vs_pred.png",
        )

    print("\n=== Ridge + Optuna Test Metrics ===")
    print(f"Overall R² (variance-weighted): {r2_overall:.4f}")
    for name, m in metrics.items():
        print(f"\n{name.capitalize()}:")
        print(f"  R²   : {m['R2']:.4f}")
        print(f"  MAE  : {m['MAE']:.4f}")
        print(f"  RMSE : {m['RMSE']:.4f}")


if __name__ == "__main__":
    main()
