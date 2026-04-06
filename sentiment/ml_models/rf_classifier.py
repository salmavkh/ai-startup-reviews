#!/usr/bin/env python3
import argparse, sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier

from helper import (
    load_reviews, split_per_startup, build_tfidf, label_stats, save_bundle
)

# See arguments if you wanna include neutral or not, or include 2 and 4 ratings (or only 1 and 5 ratings)

RANDOM_STATE = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="no", choices=["yes", "no"])
    ap.add_argument("--save", default="models/rf_tfidf.joblib")
    ap.add_argument("--max-features", type=int, default=200000, help="Cap TF-IDF vocab (RF benefits).")
    args = ap.parse_args()

    include_neutral = (args.include_neutral == "yes")

    df = load_reviews(args.db, language=args.lang)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")

    if include_neutral:
        label_col = "label"
        print("Mode: 3-class (neg/neu/pos)")
    else:
        # # drop neutral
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

    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col]); label_stats("TEST", test_df[label_col])

    # TF-IDF (RF benefits from a feature cap for speed/variance)
    tfidf = build_tfidf(ngram_range=(1,2), min_df=3, max_df=0.995, max_features=args.max_features)
    Xtr = tfidf.fit_transform(train_df["content"].values)
    Xte = tfidf.transform(test_df["content"].values)

    le = LabelEncoder()
    ytr = le.fit_transform(train_df[label_col].values)
    yte = le.transform(test_df[label_col].values)

    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        max_features="sqrt",
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE
    )
    print("Training RandomForest …")
    rf.fit(Xtr, ytr)

    ypred = rf.predict(Xte)
    print(f"Accuracy: {accuracy_score(yte, ypred):.3f}")
    print(f"Macro F1: {f1_score(yte, ypred, average='macro'):.3f}")
    print(classification_report(yte, ypred, target_names=list(le.classes_), digits=3))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(confusion_matrix(yte, ypred),
                    index=[f"true_{c}" for c in le.classes_],
                    columns=[f"pred_{c}" for c in le.classes_]))

    save_bundle(args.save, tfidf, le, rf)

if __name__ == "__main__":
    main()
