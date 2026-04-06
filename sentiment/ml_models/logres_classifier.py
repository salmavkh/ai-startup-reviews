#!/usr/bin/env python3
import argparse, sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from helper import (
    load_reviews, split_per_startup, build_tfidf, label_stats, save_bundle
)

RANDOM_STATE = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="yes", choices=["yes", "no"])
    ap.add_argument("--save", default="models/logreg_tfidf.joblib")
    ap.add_argument("--max-features", type=int, default=None)
    args = ap.parse_args()

    include_neutral = (args.include_neutral == "yes")

    df = load_reviews(args.db, language=args.lang)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")

    if include_neutral:
        label_col = "label"
        print("Mode: 3-class (neg/neu/pos)")
    else:
        # # Drop neutral
        before = len(df)
        df = df[df["rating_15"] != 3].copy()
        print(f"Dropped neutral (3★): {before - len(df)} | Remaining: {len(df)}")
        df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r in (1,2) else "positive")
        label_col = "label_bin"
        print("Mode: binary (neg/pos)")

        # Keep ONLY 1★ and 5★; map 1→negative, 5→positive
        # before = len(df)
        # df = df[df["rating_15"].isin([1, 5])].copy()
        # kept = len(df)
        # print(f"Mode: binary (1★ vs 5★ only). Kept: {kept} of {before} reviews.")

        # df["label_bin"] = df["rating_15"].apply(lambda r: "negative" if r == 1 else "positive")
        # label_col = "label_bin"

    if df[label_col].nunique() < 2:
        print("ERROR: need at least 2 classes.", file=sys.stderr); sys.exit(1)
    label_stats("ALL", df[label_col])

    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col]); label_stats("TEST", test_df[label_col])

    Xtr, ytr = train_df["content"].values, train_df[label_col].values
    Xte, yte = test_df["content"].values, test_df[label_col].values

    le = LabelEncoder()
    ytr_enc = le.fit_transform(ytr)
    yte_enc = le.transform(yte)

    # OvR Logistic Regression (robust on sparse text)
    logreg = LogisticRegression(
        multi_class="ovr",
        solver="liblinear",         # solid default; try 'saga' for larger data
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None
    )

    pipe = Pipeline([
        ("tfidf", build_tfidf(ngram_range=(1,2), min_df=2, max_df=0.995, max_features=args.max_features)),
        ("clf", logreg),
    ])

    print("Training Logistic Regression (OvR) …")
    pipe.fit(Xtr, ytr_enc)

    ypred = pipe.predict(Xte)
    print(f"Accuracy: {accuracy_score(yte_enc, ypred):.3f}")

    # f1
    f1_macro = f1_score(yte_enc, ypred, average="macro")
    f1_weighted = f1_score(yte_enc, ypred, average="weighted")
    f1_micro = f1_score(yte_enc, ypred, average="micro")
    print(f"Macro-F1:   {f1_macro:.3f}")
    print(f"Weighted-F1:{f1_weighted:.3f}")
    print(f"Micro-F1:   {f1_micro:.3f}")

    print(classification_report(yte_enc, ypred, target_names=list(le.classes_), digits=3))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(confusion_matrix(yte_enc, ypred),
                       index=[f"true_{c}" for c in le.classes_],
                       columns=[f"pred_{c}" for c in le.classes_]))

    save_bundle(args.save, pipe.named_steps["tfidf"], le, pipe.named_steps["clf"])

if __name__ == "__main__":
    main()
