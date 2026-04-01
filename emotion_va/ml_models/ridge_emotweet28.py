#!/usr/bin/env python3
"""
Train a FAST multi-output text regression baseline (TF-IDF + Ridge) to predict
EmoTweet-28 emotion intensities from review text.

DB:
  ../../db/reviews.sqlite

Filtering:
  - ONLY include reviews where review_vad_dominant_polarity.low_confidence = 0

Inputs:
  - X: reviews.content
  - Y: review_emotion_applicability.intensity for taxonomy='emotweet-28'

Target construction:
  - For each review, keep TOP_K emotions by intensity; others set to 0
  - Do NOT renormalize

Model:
  - TF-IDF -> Ridge (multi-output via MultiOutputRegressor)

Metrics printed:
  - MAE, MSE, R^2 (macro over 28 emotions)
  - Per-emotion MAE/MSE/R^2 table (sorted by R^2)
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
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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
    top_k: int,
) -> Tuple[pd.Series, pd.DataFrame, List[str]]:
    """
    Returns:
      X_text: pd.Series (index=review_pk)
      Y: pd.DataFrame shape (n_reviews, 28) with 0 for non-top_k emotions
      emotions: list[str] column order
    """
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
        raise ValueError(
            f"No rows returned for taxonomy={taxonomy!r} with low_confidence=0. "
            "Check DB contents."
        )

    # Deterministic top-k per review
    df = df.sort_values(["review_pk", "intensity", "emotion"], ascending=[True, False, True])
    top = df.groupby("review_pk", as_index=False).head(top_k).copy()

    # Pivot top_k into wide (review_pk x emotion); non-top-k filled with 0
    y_wide = (
        top.pivot_table(index="review_pk", columns="emotion", values="intensity", aggfunc="max")
        .reindex(columns=emotions)
        .fillna(0.0)
        .astype(np.float32)
    )

    # One text per review_pk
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
    alpha: float,
) -> Pipeline:
    tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1, ngram_max),
    )

    # Ridge is fast and stable for sparse TF-IDF.
    base = Ridge(alpha=alpha, random_state=42)

    # MultiOutputRegressor makes it consistent with the rest of your pipeline.
    # (Ridge can do multi-target directly too, but this keeps the pattern.)
    reg = MultiOutputRegressor(base, n_jobs=1)

    return Pipeline(
        steps=[
            ("tfidf", tfidf),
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
    ap.add_argument("--max-features", type=int, default=30000, help="TF-IDF max features")
    ap.add_argument("--min-df", type=int, default=5, help="TF-IDF min_df")
    ap.add_argument("--ngram-max", type=int, default=2, help="TF-IDF ngram max (1=unigram,2=bi-gram)")

    # Ridge
    ap.add_argument("--alpha", type=float, default=1.0, help="Ridge regularization strength")

    # Optional: limit rows for quick runs
    ap.add_argument("--limit", type=int, default=0, help="If >0, limit to N reviews after filtering (for quick tests)")

    args = ap.parse_args()

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    print(f"DB: {db_path}")
    print(f"Taxonomy: {args.taxonomy}")
    print("Filter: review_vad_dominant_polarity.low_confidence = 0")
    print(f"Top-K: {args.top_k}")
    print(f"TF-IDF: max_features={args.max_features}, min_df={args.min_df}, ngram_max={args.ngram_max}")
    print(f"Ridge: alpha={args.alpha}\n")

    conn = sqlite3.connect(str(db_path))
    try:
        X_text, Y_df, emotions = load_dataset(conn, args.taxonomy, args.top_k)

        n_lowconf = conn.execute(
            "SELECT COUNT(*) FROM review_vad_dominant_polarity WHERE low_confidence = 0"
        ).fetchone()[0]
        print(f"Low-confidence filter keeps {n_lowconf} reviews (per VAD table).")
    finally:
        conn.close()

    # Optional limiting (after filter + alignment)
    if args.limit and args.limit > 0 and len(X_text) > args.limit:
        X_text = X_text.iloc[: args.limit]
        Y_df = Y_df.iloc[: args.limit]
        print(f"LIMIT applied: using first {args.limit} reviews for a quick run.")

    print(f"Loaded {len(X_text)} reviews with text + emotion targets (after filter).")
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
        alpha=args.alpha,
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
