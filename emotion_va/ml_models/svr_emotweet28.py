#!/usr/bin/env python3
"""
Train an SVM regressor to predict EmoTweet-28 emotion intensities from review text.

DB:
  ../../db/reviews.sqlite

Filtering:
  - ONLY include reviews whose review_pk appears in review_vad_dominant_polarity
    with low_confidence = 0

Inputs:
  - X: reviews.content
  - Y: review_emotion_applicability.intensity for taxonomy='emotweet-28'
Target construction:
  - For each review, keep TOP_K emotions by intensity; others set to 0
  - Do NOT renormalize

Model:
  - TF-IDF -> EnsureWritableCSR -> MultiOutputRegressor(SVR)

Fix:
  - Avoid ValueError: WRITEBACKIFCOPY base is read-only by forcing writable CSR
  - Default MultiOutputRegressor n_jobs=1 (safe)

Metrics:
  - MAE, MSE, R^2 (macro and per-emotion)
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
from sklearn.svm import SVR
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
    top_k: int,
) -> Tuple[pd.Series, pd.DataFrame, List[str]]:
    """
    Returns:
      X_text: pd.Series (index=review_pk)
      Y: pd.DataFrame shape (n_reviews, n_emotions) with 0 for non-top_k
      emotions: list of emotion column names (sorted)
    """
    emotions = load_emotions(conn, taxonomy)

    # IMPORTANT: join with review_vad_dominant_polarity and filter low_confidence=0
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
        raise ValueError(
            f"No rows returned for taxonomy={taxonomy!r} with low_confidence=0. "
            "Check data availability."
        )

    # Deterministic top-k per review
    df = df.sort_values(["review_pk", "intensity", "emotion"], ascending=[True, False, True])
    top = df.groupby("review_pk", as_index=False).head(top_k).copy()

    # Pivot top_k into wide (review_pk x emotion), fill missing with 0.
    y_wide = (
        top.pivot_table(index="review_pk", columns="emotion", values="intensity", aggfunc="max")
        .reindex(columns=emotions)
        .fillna(0.0)
        .astype(np.float32)
    )

    # One text per review_pk (content same across joined rows)
    x_text = df.drop_duplicates("review_pk").set_index("review_pk")["content"]

    # Align X and Y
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
    kernel: str,
    n_jobs: int,
) -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1, ngram_max),
    )

    svr = SVR(kernel=kernel, C=C, epsilon=epsilon)

    # Default n_jobs=1 to avoid loky read-only sparse issues.
    reg = MultiOutputRegressor(svr, n_jobs=n_jobs)

    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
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
                "true_nonzero_pct": float(np.mean(yt > 0) * 100.0),
            }
        )

    per_df = pd.DataFrame(rows).sort_values("r2", ascending=False)
    print("\n=== Per-emotion metrics (sorted by R^2 desc) ===")
    with pd.option_context("display.max_rows", None, "display.width", 140):
        print(per_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to reviews.sqlite")
    ap.add_argument("--taxonomy", type=str, default="emotweet-28", help="Emotion taxonomy name")
    ap.add_argument("--top-k", type=int, default=10, help="Keep top K emotions per review; others set to 0")
    ap.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")

    # TF-IDF
    ap.add_argument("--max-features", type=int, default=20000, help="TF-IDF max features")
    ap.add_argument("--min-df", type=int, default=5, help="TF-IDF min_df")
    ap.add_argument("--ngram-max", type=int, default=2, help="TF-IDF ngram max (1=unigram,2=bi-gram)")

    # SVR
    ap.add_argument("--C", type=float, default=10.0, help="SVR C")
    ap.add_argument("--epsilon", type=float, default=0.05, help="SVR epsilon")
    ap.add_argument(
        "--kernel",
        type=str,
        default="rbf",
        choices=["linear", "rbf", "poly", "sigmoid"],
        help="SVR kernel",
    )

    # IMPORTANT: default 1 (safe). You can try >1 later.
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="MultiOutputRegressor parallel jobs (default 1 to avoid read-only sparse issue)",
    )

    args = ap.parse_args()

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    print(f"DB: {db_path}")
    print(f"Taxonomy: {args.taxonomy}")
    print("Filter: review_vad_dominant_polarity.low_confidence = 0")
    print(f"Top-K: {args.top_k}")
    print(f"MultiOutput n_jobs: {args.n_jobs}")
    print("Targets are NOT renormalized; non-top-K are set to 0.\n")

    conn = sqlite3.connect(str(db_path))
    try:
        X_text, Y_df, emotions = load_dataset(conn, args.taxonomy, args.top_k)

        # Optional: show how many review_pks survive the low_confidence filter
        n_all = conn.execute(
            "SELECT COUNT(*) FROM review_vad_dominant_polarity WHERE low_confidence = 0"
        ).fetchone()[0]
        print(f"Low-confidence filter keeps {n_all} reviews (per VAD table).")
    finally:
        conn.close()

    print(f"Loaded {len(X_text)} reviews with text + emotion rows (after filter).")
    print(f"Emotion targets: {len(emotions)}")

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
        kernel=args.kernel,
        n_jobs=args.n_jobs,
    )

    print("\nTraining...")
    model.fit(X_train, y_train)

    print("Predicting...")
    y_pred = model.predict(X_test)

    evaluate(y_test, y_pred, emotions)

    nonzero_pct = float(np.mean(Y_df.values > 0) * 100.0)
    print("\n=== Target sparsity ===")
    print(f"Overall non-zero entries in Y: {nonzero_pct:.2f}%")
    print("Done.")


if __name__ == "__main__":
    main()
