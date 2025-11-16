#!/usr/bin/env python3
"""
Train an XGBoost emotion classifier using TA4 DistilBERT tags as labels.

- Uses emotions_distilbert_ta4.top1_label as the target emotion
- Filters to rows where top1_conf >= min_conf (default: 0.7)
- 80/20 split per startup
- TF-IDF (uni/bi) + XGBClassifier (multi-class)
- Saves (tfidf, label_encoder, xgb_model) via save_bundle()
"""

import argparse
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from xgboost import XGBClassifier

from helper import (
    split_per_startup,   # 80/20 per startup
    build_tfidf,         # TF-IDF (uni/bi)
    label_stats,         # quick label counts
    save_bundle,         # save (tfidf, label_encoder, model)
)

RANDOM_STATE = 42


def load_emotion_labels_from_db(
    db_path: str,
    min_conf: float = 0.7,
    min_text_chars: int = 5,
) -> pd.DataFrame:
    """
    Load reviews + TA4 emotion tags from SQLite.

    - Joins reviews with emotions_distilbert_ta4
    - Keeps only rows where:
        * top1_conf >= min_conf
        * content is non-empty and at least min_text_chars
    Returns a DataFrame with columns:
        review_pk, startup_id, platform_id, cluster, content, label
    """
    if not Path(db_path).exists():
        print(f"ERROR: DB not found at {db_path}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    sql = f"""
    SELECT
        r.review_pk,
        r.startup_id,
        e.platform_id,
        e.cluster,
        r.content,
        e.top1_label AS label,
        e.top1_conf
    FROM emotions_distilbert_ta4 e
    JOIN reviews r ON e.review_pk = r.review_pk
    WHERE
        e.top1_conf >= :min_conf
        AND r.content IS NOT NULL
        AND TRIM(r.content) <> ''
        AND length(r.content) >= :min_chars;
    """

    df = pd.read_sql_query(
        sql,
        conn,
        params={"min_conf": float(min_conf), "min_chars": int(min_text_chars)},
    )
    conn.close()

    df = df.dropna(subset=["content", "label"]).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite",
                    help="Path to SQLite DB (default: ../../db/reviews.sqlite)")
    ap.add_argument("--min-conf", type=float, default=0.7,
                    help="Minimum top1_conf to accept TA4 label as ground truth (default: 0.7)")
    ap.add_argument("--min-text-chars", type=int, default=5,
                    help="Ignore reviews with content shorter than this many characters")
    ap.add_argument("--max-features", type=int, default=None,
                    help="Cap TF-IDF vocab size (e.g., 200000).")
    ap.add_argument("--save", default="models/xgb_emotion_ta4.joblib",
                    help="Where to save (tfidf, label_encoder, xgb_model) bundle.")
    args = ap.parse_args()

    # 1) Load TA4-tagged data
    df = load_emotion_labels_from_db(
        args.db,
        min_conf=args.min_conf,
        min_text_chars=args.min_text_chars,
    )
    if df.empty:
        print("ERROR: No rows found after filtering. "
              "Check that emotions_distilbert_ta4 is populated and min_conf isn't too high.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df)} tagged reviews from {df['startup_id'].nunique()} startups "
          f"(min_conf={args.min_conf}).")

    # 2) Basic label sanity
    label_col = "label"
    uniq = df[label_col].unique().tolist()
    if len(uniq) < 2:
        print(f"ERROR: Need at least 2 emotion classes for training, found: {uniq}", file=sys.stderr)
        sys.exit(1)

    print("Emotion classes:", uniq)
    label_stats("ALL", df[label_col])

    # 3) 80/20 split per startup
    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col])
    label_stats("TEST",  test_df[label_col])

    # 4) Features & labels
    Xtr, ytr = train_df["content"].values, train_df[label_col].values
    Xte, yte = test_df["content"].values, test_df[label_col].values

    le = LabelEncoder()
    ytr_enc = le.fit_transform(ytr)
    yte_enc = le.transform(yte)

    num_classes = len(le.classes_)

    # 5) Pipeline: TF-IDF → XGBoost
    # Note: XGBoost will see sparse TF-IDF features.
    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        tree_method="hist",  # good default on CPU
    )

    from sklearn.pipeline import Pipeline
    pipe = Pipeline([
        ("tfidf", build_tfidf(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=args.max_features,
        )),
        ("xgb", xgb),
    ])

    print("Training XGBoost on TA4 emotion labels …")
    pipe.fit(Xtr, ytr_enc)

    # 6) Evaluate
    ypred = pipe.predict(Xte)
    acc = accuracy_score(yte_enc, ypred)
    f1_macro = f1_score(yte_enc, ypred, average="macro")
    f1_weighted = f1_score(yte_enc, ypred, average="weighted")
    f1_micro = f1_score(yte_enc, ypred, average="micro")

    print(f"\nAccuracy:      {acc:.3f}")
    print(f"Macro-F1:      {f1_macro:.3f}")
    print(f"Weighted-F1:   {f1_weighted:.3f}")
    print(f"Micro-F1:      {f1_micro:.3f}\n")

    print("Classification report:")
    print(classification_report(yte_enc, ypred, target_names=list(le.classes_), digits=3))

    print("Confusion matrix [rows=true, cols=pred]:")
    cm = confusion_matrix(yte_enc, ypred, labels=np.arange(len(le.classes_)))
    print(pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in le.classes_],
        columns=[f"pred_{c}" for c in le.classes_],
    ))

    # 7) Save bundle (TF-IDF, LabelEncoder, XGBoost)
    save_bundle(args.save, pipe.named_steps["tfidf"], le, pipe.named_steps["xgb"])
    print(f"\nSaved XGBoost emotion model bundle to: {args.save}")


if __name__ == "__main__":
    main()
