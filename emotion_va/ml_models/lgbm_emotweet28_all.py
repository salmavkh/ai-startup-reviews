#!/usr/bin/env python3
"""
LightGBM baseline for predicting ALL EmoTweet-28 emotion intensities from review text.

Why this setup:
- LightGBM can take sparse matrices, but TF-IDF can be very high-dimensional.
- We compress TF-IDF using TruncatedSVD (LSA) to a dense embedding (e.g., 256 dims),
  then train LightGBM regressors (one per emotion via MultiOutputRegressor).

DB:
  ../../db/reviews.sqlite

Filtering:
  - ONLY include reviews where review_vad_dominant_polarity.low_confidence = 0

Targets:
  - ALL 28 emotions (no top-K filtering)

Metrics:
  - MAE, MSE, R^2 (macro)
  - Per-emotion table

Install:
  pip install lightgbm scikit-learn pandas numpy scipy
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from lightgbm import LGBMRegressor


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "../../db/reviews.sqlite"


def load_emotions(conn: sqlite3.Connection, taxonomy: str) -> List[str]:
    q = """
    SELECT DISTINCT emotion
    FROM review_emotion_applicability
    WHERE taxonomy = ?
    ORDER BY emotion;
    """
    rows = conn.execute(q, (taxonomy,)).fetchall()
    emotions = [r[0] for r in rows]
    if not emotions:
        raise ValueError(f"No emotions found for taxonomy={taxonomy!r}")
    return emotions


def load_dataset(
    conn: sqlite3.Connection,
    taxonomy: str,
) -> Tuple[pd.Series, pd.DataFrame, List[str]]:
    emotions = load_emotions(conn, taxonomy)

    q = """
    SELECT
      r.review_pk,
      COALESCE(r.content, '') AS content,
      rea.emotion,
      rea.intensity
    FROM reviews r
    JOIN review_emotion_applicability rea
      ON rea.review_pk = r.review_pk
    JOIN review_vad_dominant_polarity vdp
      ON vdp.review_pk = r.review_pk
    WHERE rea.taxonomy = ?
      AND vdp.low_confidence = 0
      AND r.content IS NOT NULL
      AND TRIM(r.content) <> '';
    """
    df = pd.read_sql_query(q, conn, params=(taxonomy,))
    if df.empty:
        raise ValueError("No rows returned after filtering.")

    # Pivot ALL emotions into wide format
    y_wide = (
        df.pivot_table(index="review_pk", columns="emotion", values="intensity", aggfunc="max")
        .reindex(columns=emotions)
        .fillna(0.0)  # safety if any missing
        .astype(np.float32)
    )

    x_text = df.drop_duplicates("review_pk").set_index("review_pk")["content"]

    common_idx = x_text.index.intersection(y_wide.index)
    x_text = x_text.loc[common_idx]
    y_wide = y_wide.loc[common_idx]

    return x_text, y_wide, emotions


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, emotion_names: List[str]) -> None:
    mae_macro = mean_absolute_error(y_true, y_pred, multioutput="uniform_average")
    mse_macro = mean_squared_error(y_true, y_pred, multioutput="uniform_average")
    r2_macro = r2_score(y_true, y_pred, multioutput="uniform_average")

    print("\n=== Overall (macro over emotions) ===")
    print(f"MAE: {mae_macro:.6f}")
    print(f"MSE: {mse_macro:.6f}")
    print(f"R^2: {r2_macro:.6f}")

    rows = []
    for j, emo in enumerate(emotion_names):
        yt = y_true[:, j]
        yp = y_pred[:, j]
        rows.append(
            {
                "emotion": emo,
                "mae": mean_absolute_error(yt, yp),
                "mse": mean_squared_error(yt, yp),
                "r2": r2_score(yt, yp),
                "true_mean": float(np.mean(yt)),
                "pred_mean": float(np.mean(yp)),
            }
        )

    per_df = pd.DataFrame(rows).sort_values("r2", ascending=False)
    print("\n=== Per-emotion metrics (sorted by R^2 desc) ===")
    with pd.option_context("display.max_rows", None, "display.width", 140):
        print(per_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    ap.add_argument("--taxonomy", type=str, default="emotweet-28")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="If >0, limit to N reviews (quick test)")

    # TF-IDF + SVD (dense embedding for LightGBM)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--ngram-max", type=int, default=2)
    ap.add_argument("--svd-dim", type=int, default=256, help="Dimensionality after TruncatedSVD")

    # LightGBM hyperparams (sane defaults)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--max-depth", type=int, default=-1)
    ap.add_argument("--min-child-samples", type=int, default=20)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.8)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--reg-lambda", type=float, default=0.0)

    # MultiOutput parallelism (threads are inside LightGBM; keep this at 1 usually)
    ap.add_argument("--n-jobs", type=int, default=1, help="MultiOutputRegressor n_jobs (default 1)")

    args = ap.parse_args()

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    print(f"DB: {db_path}")
    print(f"Taxonomy: {args.taxonomy}")
    print("Filter: review_vad_dominant_polarity.low_confidence = 0")
    print(f"TF-IDF: max_features={args.max_features}, min_df={args.min_df}, ngram_max={args.ngram_max}")
    print(f"SVD dim: {args.svd_dim}")
    print(f"LGBM: n_estimators={args.n_estimators}, lr={args.learning_rate}, num_leaves={args.num_leaves}\n")

    conn = sqlite3.connect(str(db_path))
    try:
        X_text, Y_df, emotions = load_dataset(conn, args.taxonomy)
    finally:
        conn.close()

    if args.limit and len(X_text) > args.limit:
        X_text = X_text.iloc[: args.limit]
        Y_df = Y_df.iloc[: args.limit]
        print(f"LIMIT applied: {args.limit} reviews")

    X_train, X_test, y_train, y_test = train_test_split(
        X_text.values,
        Y_df.values,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True,
    )

    lgbm = LGBMRegressor(
        objective="regression",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        n_jobs=-1,          # LightGBM uses CPU threads here
        random_state=args.seed,
        verbosity=-1,
    )

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                max_features=args.max_features,
                min_df=args.min_df,
                ngram_range=(1, args.ngram_max),
            )),
            ("svd", TruncatedSVD(n_components=args.svd_dim, random_state=args.seed)),
            ("reg", MultiOutputRegressor(lgbm, n_jobs=args.n_jobs)),
        ]
    )

    print(f"Loaded {len(X_text)} reviews | targets={Y_df.shape[1]}")
    print("\nTraining...")
    model.fit(X_train, y_train)

    print("Predicting...")
    y_pred = model.predict(X_test)

    evaluate(y_test, y_pred, emotions)
    print("Done.")


if __name__ == "__main__":
    main()
