#!/usr/bin/env python3
"""
Train a multi-output LinearSVR model (TF-IDF + LinearSVR) to predict ALL EmoTweet-28
emotion intensities from review text.

DB:
  ../../db/reviews.sqlite

Filtering:
  - ONLY include reviews where review_vad_dominant_polarity.low_confidence = 0

Inputs:
  - X: reviews.content
  - Y: review_emotion_applicability.intensity for taxonomy='emotweet-28'
       (ALL emotions, no top-K filtering)

Model:
  - TF-IDF -> EnsureWritableCSR -> MultiOutputRegressor(LinearSVR)

Why EnsureWritableCSR:
  - Prevents rare sparse-matrix mutability issues and keeps indices sorted.

Metrics:
  - MAE, MSE, R^2 (macro over 28 emotions)
  - Per-emotion metrics table (sorted by R^2)
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "../../db/reviews.sqlite"


class EnsureWritableCSR(BaseEstimator, TransformerMixin):
    """Ensure sparse matrices are CSR with sorted indices and writable data."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if sp.issparse(X):
            X = X.tocsr()
            X.sort_indices()
            X = X.copy()
            try:
                X.data.flags.writeable = True
            except Exception:
                pass
            return X
        return np.asarray(X).copy()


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

    # Pivot ALL emotions to wide
    y_wide = (
        df.pivot_table(
            index="review_pk",
            columns="emotion",
            values="intensity",
            aggfunc="max",
        )
        .reindex(columns=emotions)
        .fillna(0.0)
        .astype(np.float32)
    )

    # One text per review
    x_text = df.drop_duplicates("review_pk").set_index("review_pk")["content"]

    # Align
    common_idx = x_text.index.intersection(y_wide.index)
    x_text = x_text.loc[common_idx]
    y_wide = y_wide.loc[common_idx]

    return x_text, y_wide, emotions


def build_model(
    max_features: int,
    min_df: int,
    ngram_max: int,
    C: float,
    epsilon: float,
    max_iter: int,
    n_jobs: int,
) -> Pipeline:
    tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1, ngram_max),
    )

    # LinearSVR uses regularization strength via C (higher C = less regularization)
    base = LinearSVR(
        C=C,
        epsilon=epsilon,
        random_state=42,
        max_iter=max_iter,
    )

    # Default n_jobs=1: predictable + avoids process overhead
    reg = MultiOutputRegressor(base, n_jobs=n_jobs)

    return Pipeline(
        steps=[
            ("tfidf", tfidf),
            ("writable_csr", EnsureWritableCSR()),
            ("reg", reg),
        ]
    )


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

    # TF-IDF
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--ngram-max", type=int, default=2)

    # LinearSVR
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--epsilon", type=float, default=0.0)
    ap.add_argument("--max-iter", type=int, default=5000)

    # Jobs
    ap.add_argument("--n-jobs", type=int, default=1)

    # Optional quick test
    ap.add_argument("--limit", type=int, default=0)

    args = ap.parse_args()

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    print(f"DB: {db_path}")
    print(f"Taxonomy: {args.taxonomy}")
    print("Filter: review_vad_dominant_polarity.low_confidence = 0")
    print("Target: ALL 28 emotions")
    print(f"TF-IDF: max_features={args.max_features}, min_df={args.min_df}, ngram_max={args.ngram_max}")
    print(f"LinearSVR: C={args.C}, epsilon={args.epsilon}, max_iter={args.max_iter}, n_jobs={args.n_jobs}\n")

    conn = sqlite3.connect(str(db_path))
    try:
        X_text, Y_df, emotions = load_dataset(conn, args.taxonomy)
    finally:
        conn.close()

    if args.limit and len(X_text) > args.limit:
        X_text = X_text.iloc[: args.limit]
        Y_df = Y_df.iloc[: args.limit]
        print(f"LIMIT applied: {args.limit} reviews")

    print(f"Loaded {len(X_text)} reviews")

    X_train, X_test, y_train, y_test = train_test_split(
        X_text.values,
        Y_df.values,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True,
    )

    model = build_model(
        max_features=args.max_features,
        min_df=args.min_df,
        ngram_max=args.ngram_max,
        C=args.C,
        epsilon=args.epsilon,
        max_iter=args.max_iter,
        n_jobs=args.n_jobs,
    )

    print("\nTraining...")
    model.fit(X_train, y_train)

    print("Predicting...")
    y_pred = model.predict(X_test)

    evaluate(y_test, y_pred, emotions)

    print("Done.")


if __name__ == "__main__":
    main()
