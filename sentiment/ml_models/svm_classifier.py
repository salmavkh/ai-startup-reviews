#!/usr/bin/env python3
import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from helper import (
    load_reviews,            # loads + computes rating_15 and 3-class label
    split_per_startup,       # 80/20 split per startup
    build_tfidf,             # TF-IDF (uni/bi)
    label_stats,             # quick label counts
    save_bundle,             # save (tfidf, label_encoder, model)
)

RANDOM_STATE = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--include-neutral", default="no", choices=["yes", "no"],
                    help="Include 3★ as a 'neutral' class (yes) or drop it for binary (no).")
    ap.add_argument("--save", default="models/svm_tfidf.joblib")
    # optional simple knobs
    ap.add_argument("--max-features", type=int, default=None, help="Cap TF-IDF vocab size (e.g., 200000).")
    args = ap.parse_args()

    include_neutral = (args.include_neutral.lower() == "yes")

    # 1) Load raw (helper also filters startups with <=10 reviews)
    df = load_reviews(args.db, language=args.lang)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")

    # 2) Build labels depending on the flag
    if include_neutral:
        # keep helper's 3-class label as-is
        df = df[df["rating_15"].between(1, 5)].copy()
        label_col = "label"
        print("Mode: 3-class (negative / neutral / positive)")
    else:
        # # UNCOMMENT IF YOU WANT TO: drop neutral (3★) and remap to binary labels
        # before = len(df)
        # df = df[df["rating_15"] != 3].copy()
        # dropped = before - len(df)
        # print(f"Mode: binary (drop neutral). Dropped neutral reviews: {dropped}. Remaining: {len(df)}")
        # def to_bin(r):
        #     return "negative" if r in (1, 2) else "positive"
        # df["label_bin"] = df["rating_15"].apply(to_bin)
        # label_col = "label_bin"

        # UNCOMMENT IF YOU WANT TO: keep ONLY 1★ and 5★; map 1→negative, 5→positive
        before = len(df)
        df = df[df["rating_15"].isin([1, 5])].copy()
        kept = len(df)
        print(f"Mode: binary (1★ vs 5★ only). Kept: {kept} of {before} reviews.")

        def to_bin(r: int) -> str:
            return "negative" if r == 1 else "positive"  # r can only be 1 or 5 here

        df["label_bin"] = df["rating_15"].apply(to_bin)
        label_col = "label_bin"

    # sanity: ensure we have at least 2 classes present
    uniq = df[label_col].unique().tolist()
    if len(uniq) < 2:
        print(f"ERROR: Need at least 2 classes for training, found: {uniq}", file=sys.stderr)
        sys.exit(1)

    label_stats("ALL", df[label_col])

    # 3) 80/20 split per startup
    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df[label_col])
    label_stats("TEST",  test_df[label_col])

    # 4) Features & labels
    Xtr, ytr = train_df["content"].values, train_df[label_col].values
    Xte, yte = test_df["content"].values,  test_df[label_col].values

    le = LabelEncoder()
    ytr_enc = le.fit_transform(ytr)
    yte_enc = le.transform(yte)

    # 5) Pipeline: TF-IDF → LinearSVC
    pipe = Pipeline([
        ("tfidf", build_tfidf(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=args.max_features
        )),
        ("svm", LinearSVC(
            C=1.0,
            loss="squared_hinge",
            penalty="l2",
            dual=True,                  # strong default for high-dim sparse
            class_weight="balanced",    # helps if skewed
            random_state=RANDOM_STATE
        )),
    ])

    print("Training LinearSVC …")
    pipe.fit(Xtr, ytr_enc)

    # 6) Evaluate
    ypred = pipe.predict(Xte)
    acc = accuracy_score(yte_enc, ypred)
    print(f"\nAccuracy: {acc:.3f}")

    # f1
    f1_macro = f1_score(yte_enc, ypred, average="macro")
    f1_weighted = f1_score(yte_enc, ypred, average="weighted")
    f1_micro = f1_score(yte_enc, ypred, average="micro")
    print(f"Macro-F1:   {f1_macro:.3f}")
    print(f"Weighted-F1:{f1_weighted:.3f}")
    print(f"Micro-F1:   {f1_micro:.3f}")


    print(classification_report(yte_enc, ypred, target_names=list(le.classes_), digits=3))

    print("Confusion matrix [rows=true, cols=pred]:")
    cm = confusion_matrix(yte_enc, ypred, labels=np.arange(len(le.classes_)))
    print(pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in le.classes_],
        columns=[f"pred_{c}" for c in le.classes_]
    ))

    # 7) Save bundle (TF-IDF, LabelEncoder, SVM)
    save_bundle(args.save, pipe.named_steps["tfidf"], le, pipe.named_steps["svm"])

if __name__ == "__main__":
    main()
