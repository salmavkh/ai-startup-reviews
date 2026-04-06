#!/usr/bin/env python3
import argparse, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import xgboost as xgb

from helper import (
    load_reviews, split_per_startup, build_tfidf, label_stats,
    compute_sample_weights_int, save_bundle
)

RANDOM_STATE = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="no", choices=["yes", "no"])
    ap.add_argument("--save", default="models/xgb_tfidf.joblib")
    ap.add_argument("--max-features", type=int, default=None)
    ap.add_argument("--tree-method", default="hist", choices=["hist", "gpu_hist"])
    args = ap.parse_args()

    include_neutral = (args.include_neutral == "yes")

    # 1) Load
    df = load_reviews(args.db, language=args.lang)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")

    # 2) Labels
    if include_neutral:
        label_col = "label"  # negative / neutral / positive
        print("Mode: 3-class (neg/neu/pos)")
    else:
        # # Drop neutral
        # before = len(df)
        # df = df[df["rating_15"] != 3].copy()
        # print(f"Dropped neutral (3★): {before - len(df)} | Remaining: {len(df)}")
        # df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r in (1,2) else "positive")
        # label_col = "label_bin"
        # print("Mode: binary (neg/pos)")

        # Keep ONLY 1★ and 5★; map 1→negative, 5→positive
        before = len(df)
        df = df[df["rating_15"].isin([1, 5])].copy()
        kept = len(df)
        print(f"Mode: binary (1★ vs 5★ only). Kept: {kept} of {before} reviews.")

        df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r == 1 else "positive")
        label_col = "label_bin"

    if df[label_col].nunique() < 2:
        print("ERROR: need at least 2 classes.", file=sys.stderr); sys.exit(1)
    label_stats("ALL", df[label_col])

    # 3) Split
    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col]); label_stats("TEST", test_df[label_col])

    # 4) Vectorize
    tfidf = build_tfidf(ngram_range=(1,2), min_df=2, max_df=0.995, max_features=args.max_features)
    Xtr = tfidf.fit_transform(train_df["content"].values)
    Xte = tfidf.transform(test_df["content"].values)
    assert sparse.isspmatrix_csr(Xtr)

    # 5) Labels → int
    le = LabelEncoder()
    ytr = le.fit_transform(train_df[label_col].values)
    yte = le.transform(test_df[label_col].values)
    num_classes = len(le.classes_)

    # 6) Weights + DMatrix
    sw = compute_sample_weights_int(ytr, classes=np.arange(num_classes))
    dtrain = xgb.DMatrix(Xtr, label=ytr, weight=sw)
    dtest  = xgb.DMatrix(Xte, label=yte)

    # 7) Train (simple, no Optuna)
    params = dict(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric=["mlogloss", "merror"],
        eta=0.08,
        max_depth=8,
        min_child_weight=1.0,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        tree_method=args.tree_method,
        seed=RANDOM_STATE,
    )
    print("Training XGBoost …")
    booster = xgb.train(params=params, dtrain=dtrain, num_boost_round=700)

    # 8) Evaluate
    yprob = booster.predict(dtest)
    ypred = np.argmax(yprob, axis=1)
    print(f"Accuracy: {accuracy_score(yte, ypred):.3f}")

    # f1
    f1_macro = f1_score(yte, ypred, average="macro")
    f1_weighted = f1_score(yte, ypred, average="weighted")
    f1_micro = f1_score(yte, ypred, average="micro")

    print(f"Macro-F1:   {f1_macro:.3f}")
    print(f"Weighted-F1:{f1_weighted:.3f}")
    print(f"Micro-F1:   {f1_micro:.3f}")

    print(classification_report(yte, ypred, target_names=list(le.classes_), digits=3))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(confusion_matrix(yte, ypred),
                       index=[f"true_{c}" for c in le.classes_],
                       columns=[f"pred_{c}" for c in le.classes_]))

    # 9) Save
    save_bundle(args.save, tfidf, le, booster)

if __name__ == "__main__":
    main()
