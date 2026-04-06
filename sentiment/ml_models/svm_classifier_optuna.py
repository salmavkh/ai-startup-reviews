#!/usr/bin/env python3
"""
TF-IDF (uni/bi, tunable) → LinearSVC with Optuna hyperparameter search.

- Reads reviews from SQLite (no views), maps ratings to {negative, neutral, positive}
- Excludes startups with <=10 reviews (handled in helper.load_reviews)
- 80/20 split per startup for test set (fixed)
- From TRAIN, holds out a small stratified VALID set for Optuna tuning
- Objective maximizes macro-F1 on VALID; we also track VALID accuracy
- If VALID accuracy >= target (default 0.90), we stop the study early
- Retrains best pipeline on full TRAIN (train fold only) and evaluates on TEST
- Saves bundle: TF-IDF, LabelEncoder, LinearSVC

Usage:
    python train_svm_optuna.py --db reviews.sqlite --lang en \
        --n-trials 50 --val-size 0.12 --target-acc 0.90 \
        --save models/svm_optuna_tfidf.joblib
"""

import argparse
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
import optuna

from helper import (
    load_reviews,
    split_per_startup,
    build_tfidf,
    label_stats,
    save_bundle,
    RANDOM_STATE,
)

@dataclass
class Config:
    db_path: str = "../../db/reviews.sqlite"
    language: Optional[str] = None
    n_trials: int = 50
    timeout: Optional[int] = None
    val_size: float = 0.12
    target_acc: float = 0.90
    save_path: str = "models/svm_optuna_tfidf.joblib"

def make_pipeline(trial: optuna.Trial) -> Pipeline:
    # --- TF-IDF space ---
    use_bigrams = trial.suggest_categorical("use_bigrams", [True, False])
    ngram_hi = 2 if use_bigrams else 1
    min_df = trial.suggest_int("min_df", 1, 5)
    max_df = trial.suggest_float("max_df", 0.90, 0.999)
    max_features = trial.suggest_categorical("max_features", [None, 100_000, 200_000, 300_000])

    tfidf = build_tfidf(
        ngram_range=(1, ngram_hi),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )

    # --- LinearSVC space with compatibility constraints ---
    C = trial.suggest_float("C", 1e-2, 10.0, log=True)
    loss = trial.suggest_categorical("loss", ["squared_hinge", "hinge"])
    # constraint: loss='hinge' ⇒ dual=True; dual=False only valid for squared_hinge
    if loss == "hinge":
        dual = True
        trial.set_user_attr("dual_forced", True)
    else:
        dual = trial.suggest_categorical("dual", [True, False])

    svm = LinearSVC(
        C=C,
        loss=loss,
        penalty="l2",
        dual=dual,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    return Pipeline([("tfidf", tfidf), ("svm", svm)])

def stratified_valid_split(X_text, y_enc, val_size: float, seed: int):
    return train_test_split(
        X_text, y_enc, test_size=val_size, random_state=seed, stratify=y_enc, shuffle=True
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--val-size", type=float, default=0.12)
    ap.add_argument("--target-acc", type=float, default=0.90)
    ap.add_argument("--save", default="models/svm_optuna_tfidf.joblib")
    args = ap.parse_args()

    cfg = Config(
        db_path=args.db, language=args.lang, n_trials=args.n_trials, timeout=args.timeout,
        val_size=args.val_size, target_acc=args.target_acc, save_path=args.save
    )

    # Load & split
    df = load_reviews(cfg.db_path, language=cfg.language)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")
    label_stats("ALL", df["label"])

    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df["label"]); label_stats("TEST", test_df["label"])

    le = LabelEncoder()
    y_train_enc = le.fit_transform(train_df["label"].values)
    y_test_enc  = le.transform(test_df["label"].values)
    classes = list(le.classes_)

    X_train_text = train_df["content"].values
    X_test_text  = test_df["content"].values

    X_tr_text, X_val_text, y_tr_enc, y_val_enc = stratified_valid_split(
        X_train_text, y_train_enc, cfg.val_size, seed=RANDOM_STATE
    )
    print(f"Tuning split → Train': {len(X_tr_text)} | Valid: {len(X_val_text)}")

    # Optuna
    def objective(trial: optuna.Trial) -> float:
        pipe = make_pipeline(trial)
        pipe.fit(X_tr_text, y_tr_enc)
        y_val_pred = pipe.predict(X_val_text)

        val_macro_f1 = f1_score(y_val_enc, y_val_pred, average="macro")
        val_acc = accuracy_score(y_val_enc, y_val_pred)
        trial.set_user_attr("val_acc", float(val_acc))
        trial.set_user_attr("val_macro_f1", float(val_macro_f1))
        trial.report(val_macro_f1, step=0)
        return val_macro_f1

    def stop_when_target_reached(study: optuna.Study, trial: optuna.Trial):
        try:
            best_val_acc = study.best_trial.user_attrs.get("val_acc", 0.0)
            if best_val_acc >= cfg.target_acc:
                print(f"[Optuna] Target VALID accuracy {cfg.target_acc:.2f} reached ({best_val_acc:.3f}). Stopping.")
                study.stop()
        except Exception:
            pass

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.NopPruner(),
        study_name="svm_tfidf_optuna",
    )
    study.optimize(
        objective, n_trials=cfg.n_trials, timeout=cfg.timeout,
        callbacks=[stop_when_target_reached], gc_after_trial=True
    )

    print("\n=== Optuna best trial ===")
    print(f"Best macro-F1: {study.best_value:.4f}")
    print("Params:", study.best_trial.params)
    print("Attrs:", {k: study.best_trial.user_attrs[k] for k in study.best_trial.user_attrs})

    # Rebuild with best params (enforce same constraint again)
    def rebuild_from_best(params: dict) -> Pipeline:
        use_bigrams = params.get("use_bigrams", True)
        ngram_hi = 2 if use_bigrams else 1
        min_df = params.get("min_df", 2)
        max_df = params.get("max_df", 0.995)
        max_features = params.get("max_features", None)

        tfidf = build_tfidf(
            ngram_range=(1, ngram_hi),
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
        )
        C = float(params.get("C", 1.0))
        loss = params.get("loss", "squared_hinge")
        dual = params.get("dual", True)
        # enforce compatibility
        if loss == "hinge":
            dual = True

        svm = LinearSVC(
            C=C, loss=loss, penalty="l2", dual=bool(dual),
            class_weight="balanced", random_state=RANDOM_STATE
        )
        return Pipeline([("tfidf", tfidf), ("svm", svm)])

    best_pipe = rebuild_from_best(study.best_params)
    best_pipe.fit(X_train_text, y_train_enc)

    # Evaluate on TEST
    y_pred_enc = best_pipe.predict(X_test_text)
    test_acc = accuracy_score(y_test_enc, y_pred_enc)
    test_macro_f1 = f1_score(y_test_enc, y_pred_enc, average="macro")

    print("\n=== TEST performance ===")
    print(f"Accuracy:  {test_acc:.3f}")
    print(f"Macro F1:  {test_macro_f1:.3f}")
    print(classification_report(y_test_enc, y_pred_enc, target_names=classes, digits=3))

    cm = confusion_matrix(y_test_enc, y_pred_enc, labels=np.arange(len(classes)))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]))

    # Save (we can just store the SVM and TF-IDF from the pipeline)
    save_bundle(cfg.save_path, best_pipe.named_steps["tfidf"], None, best_pipe.named_steps["svm"])

if __name__ == "__main__":
    main()
