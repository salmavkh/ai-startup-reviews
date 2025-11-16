#!/usr/bin/env python3
"""
Train an XGBoost emotion classifier using TA4 DistilBERT tags as labels,
with hyperparameter tuning via Optuna.

- Uses emotions_distilbert_ta4.top1_label as the target emotion
- Filters to rows where top1_conf >= min_conf (default: 0.7)
- 80/20 split per startup -> train/test
- Inner 80/20 split on train -> train/validation for Optuna
- TF-IDF (uni/bi) + XGBClassifier (multi-class)
- Optuna optimizes weighted F1 on validation set
- Retrain best XGBoost on full train (train + val), then evaluate on test
- Saves (tfidf, label_encoder, best_xgb_model) via save_bundle()
"""

import argparse
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from xgboost import XGBClassifier
import optuna

from helper import (
    split_per_startup,   # 80/20 per startup
    build_tfidf,         # TF-IDF (uni/bi)
    label_stats,         # quick label counts
    save_bundle,         # save (tfidf, label_encoder, model)
)

RANDOM_STATE = 42


# -----------------------------------------------------------
# DB loading
# -----------------------------------------------------------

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

    sql = """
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


# -----------------------------------------------------------
# Main
# -----------------------------------------------------------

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
    ap.add_argument("--save", default="models/xgb_emotion_ta4_optuna.joblib",
                    help="Where to save (tfidf, label_encoder, best_xgb_model) bundle.")
    ap.add_argument("--n-trials", type=int, default=15,
                    help="Number of Optuna trials for hyperparameter tuning (default: 30).")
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

    # 3) Outer 80/20 split per startup: train vs test
    full_train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train+Val: {len(full_train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN+VAL", full_train_df[label_col])
    label_stats("TEST",      test_df[label_col])

    # 4) Inner 80/20 split on full_train_df per startup: train vs validation
    train_df, val_df = split_per_startup(full_train_df, test_frac=0.20, seed=RANDOM_STATE + 1)
    print(f"Inner Train: {len(train_df)} | Inner Val: {len(val_df)}")
    label_stats("INNER_TRAIN", train_df[label_col])
    label_stats("INNER_VAL",   val_df[label_col])

    # 5) Features & labels for each split
    Xtr, ytr = train_df["content"].values,  train_df[label_col].values
    Xval, yval = val_df["content"].values,  val_df[label_col].values
    Xte, yte = test_df["content"].values,   test_df[label_col].values

    # Label encoding
    le = LabelEncoder()
    ytr_enc = le.fit_transform(ytr)
    yval_enc = le.transform(yval)
    yte_enc = le.transform(yte)
    num_classes = len(le.classes_)

    # 6) Fit TF-IDF on inner train only, transform val and test
    tfidf = build_tfidf(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.995,
        max_features=args.max_features,
    )
    Xtr_tfidf = tfidf.fit_transform(Xtr)
    Xval_tfidf = tfidf.transform(Xval)
    Xte_tfidf = tfidf.transform(Xte)

    # -------------------------------------------------------
    # Optuna objective: maximize weighted F1 on validation
    # -------------------------------------------------------
    def objective(trial: optuna.Trial) -> float:
        # Hyperparameter search space
        params = {
            "objective": "multi:softprob",
            "num_class": num_classes,
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "tree_method": "hist",  # good default on CPU
        }

        model = XGBClassifier(**params)
        model.fit(Xtr_tfidf, ytr_enc)

        yval_pred = model.predict(Xval_tfidf)
        f1_weighted = f1_score(yval_enc, yval_pred, average="weighted")

        return f1_weighted

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="xgb_emotion_ta4",
    )
    print(f"\nStarting Optuna optimization with {args.n_trials} trials …")
    study.optimize(objective, n_trials=args.n_trials)

    print("\nBest trial:")
    print(f"  Value (weighted F1): {study.best_value:.4f}")
    print("  Params:")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")

    # -------------------------------------------------------
    # Retrain best model on full_train_df (train + val)
    # -------------------------------------------------------
    Xfull_tr, yfull_tr = full_train_df["content"].values, full_train_df[label_col].values
    yfull_tr_enc = le.transform(yfull_tr)

    Xfull_tr_tfidf = tfidf.fit_transform(Xfull_tr)  # refit TF-IDF on all train+val
    Xte_tfidf = tfidf.transform(Xte)                # re-transform test with this TF-IDF

    best_params = study.best_params.copy()
    best_params.update({
        "objective": "multi:softprob",
        "num_class": num_classes,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "tree_method": "hist",
    })

    best_xgb = XGBClassifier(**best_params)
    print("\nTraining best XGBoost on full train+val …")
    best_xgb.fit(Xfull_tr_tfidf, yfull_tr_enc)

    # -------------------------------------------------------
    # Final evaluation on held-out test set
    # -------------------------------------------------------
    ypred = best_xgb.predict(Xte_tfidf)
    acc = accuracy_score(yte_enc, ypred)
    f1_macro = f1_score(yte_enc, ypred, average="macro")
    f1_weighted = f1_score(yte_enc, ypred, average="weighted")
    f1_micro = f1_score(yte_enc, ypred, average="micro")

    print("\n=== Final evaluation on held-out test set (best XGBoost) ===")
    print(f"Accuracy:      {acc:.3f}")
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

    # 7) Save bundle (TF-IDF, LabelEncoder, best XGBoost)
    save_bundle(args.save, tfidf, le, best_xgb)
    print(f"\nSaved XGBoost (Optuna-tuned) emotion model bundle to: {args.save}")


if __name__ == "__main__":
    main()
