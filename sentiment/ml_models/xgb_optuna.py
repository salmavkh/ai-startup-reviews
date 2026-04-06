#!/usr/bin/env python3
"""
TF-IDF → XGBoost (multiclass) with Optuna tuning.

- No DB views. Uses helper.py for loading, splitting, TF-IDF, etc.
- 80/20 per-startup TEST split (fixed).
- From TRAIN, carves a small VALID set for tuning (stratified by label).
- Optimizes VALID macro-F1; also tracks VALID accuracy.
- XGBoost uses early stopping on VALID; Optuna study can stop early if
  VALID accuracy ≥ target (default 0.90).
- Retrains best params on full TRAIN, evaluates on TEST, saves bundle.

Usage:
  python train_xgb_optuna.py --db reviews.sqlite --lang en \
      --n-trials 50 --val-size 0.12 --target-acc 0.90 \
      --save models/xgb_optuna_tfidf.joblib
"""

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import xgboost as xgb
import optuna

from helper import (
    load_reviews,
    split_per_startup,
    build_tfidf,
    label_stats,
    compute_sample_weights_int,
    save_bundle,
    RANDOM_STATE,
)

# -------------------- config --------------------
@dataclass
class Config:
    db_path: str = "../../db/reviews.sqlite"
    language: Optional[str] = None
    n_trials: int = 50
    timeout: Optional[int] = None              # seconds, or None
    val_size: float = 0.12                     # portion carved from TRAIN
    target_acc: float = 0.90                   # stop study if VALID acc ≥ target
    save_path: str = "models/xgb_optuna_tfidf.joblib"
    tree_method: str = "hist"                  # "hist" or "gpu_hist"


def stratified_valid_split(
    X_text: np.ndarray, y_enc: np.ndarray, val_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carve VALID from TRAIN with stratification by label."""
    return train_test_split(
        X_text, y_enc,
        test_size=val_size,
        random_state=seed,
        stratify=y_enc,
        shuffle=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../../db/reviews.sqlite")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--val-size", type=float, default=0.12)
    ap.add_argument("--target-acc", type=float, default=0.90)
    ap.add_argument("--save", default="models/xgb_optuna_tfidf.joblib")
    ap.add_argument("--tree-method", default="hist", choices=["hist", "gpu_hist"])
    args = ap.parse_args()

    cfg = Config(
        db_path=args.db, language=args.lang, n_trials=args.n_trials, timeout=args.timeout,
        val_size=args.val_size, target_acc=args.target_acc, save_path=args.save,
        tree_method=args.tree_method,
    )

    # ---------- Load & split (fixed TEST) ----------
    df = load_reviews(cfg.db_path, language=cfg.language)
    print(f"Loaded {len(df)} reviews from {df['startup_id'].nunique()} startups.")
    label_stats("ALL", df["label"])

    train_df, test_df = split_per_startup(df, test_frac=0.20, seed=RANDOM_STATE)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    label_stats("TRAIN", train_df["label"]); label_stats("TEST", test_df["label"])

    # Labels → integers
    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)
    classes = list(le.classes_)
    num_classes = len(classes)

    # Text arrays
    X_train_text = train_df["content"].values
    X_test_text  = test_df["content"].values

    # VALID carve-out from TRAIN
    X_tr_text, X_val_text, y_tr, y_val = stratified_valid_split(
        X_train_text, y_train, cfg.val_size, seed=RANDOM_STATE
    )
    print(f"Tuning split → Train': {len(X_tr_text)} | Valid: {len(X_val_text)}")

    # Build TF-IDF *once* for speed; Optuna will only tune XGB params
    tfidf = build_tfidf(
        ngram_range=(1, 2),  # strong default for text
        min_df=2,
        max_df=0.995,
        max_features=None
    )
    X_tr = tfidf.fit_transform(X_tr_text)
    X_val = tfidf.transform(X_val_text)
    X_train_full = tfidf.fit_transform(X_train_text)  # re-fit on full TRAIN later
    X_test = tfidf.transform(X_test_text)

    assert sparse.isspmatrix_csr(X_tr)

    # Balanced per-sample weights (for the *training* fold)
    sample_weight_tr = compute_sample_weights_int(y_tr, classes=np.arange(num_classes))

    dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=sample_weight_tr)
    dvalid = xgb.DMatrix(X_val, label=y_val)

    # ---------- Optuna objective ----------
    def objective(trial: optuna.Trial) -> float:
        # Search space kept sane to avoid overfitting VALID
        params = {
            "objective": "multi:softprob",
            "num_class": num_classes,
            "tree_method": cfg.tree_method,
            "eval_metric": ["mlogloss", "merror"],
            # learning dynamics
            "eta": trial.suggest_float("eta", 0.03, 0.2, log=True),            # learning_rate
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 2.0, log=True),
            # randomness
            "seed": RANDOM_STATE,
        }

        # Train with early stopping on VALID
        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=2000,
            evals=[(dtrain, "train"), (dvalid, "valid")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )

        # Predict using best_iteration
        best_it = booster.best_iteration
        if best_it is not None:
            y_val_prob = booster.predict(dvalid, iteration_range=(0, best_it + 1))
        else:
            y_val_prob = booster.predict(dvalid)

        y_val_pred = np.argmax(y_val_prob, axis=1)

        # Metrics
        val_macro_f1 = f1_score(y_val, y_val_pred, average="macro")
        val_acc = accuracy_score(y_val, y_val_pred)

        # Log extras
        trial.set_user_attr("val_acc", float(val_acc))
        trial.set_user_attr("best_iteration", int(best_it) if best_it is not None else None)

        # Early-stop the *study* if accuracy target reached
        if val_acc >= cfg.target_acc:
            trial.study.stop()

        return val_macro_f1  # optimize macro-F1

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.NopPruner(),
        study_name="xgb_tfidf_optuna",
    )
    study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout, gc_after_trial=True)

    print("\n=== Optuna best trial ===")
    print(f"Best macro-F1 (VALID): {study.best_value:.4f}")
    print("Params:", study.best_trial.params)
    print("Attrs:", {k: study.best_trial.user_attrs[k] for k in study.best_trial.user_attrs})

    # ---------- Retrain best on full TRAIN (with early stopping on VALID carved from TRAIN again) ----------
    # Rebuild matrices using the SAME TF-IDF vocabulary (already fitted on full TRAIN above)
    # Recompute weights on full TRAIN (y_train)
    sample_weight_full = compute_sample_weights_int(y_train, classes=np.arange(num_classes))
    dtrain_full = xgb.DMatrix(X_train_full, label=y_train, weight=sample_weight_full)
    dtest = xgb.DMatrix(X_test, label=y_test)

    # For early stopping while retraining, we can reuse the earlier VALID carve-out:
    # Build VALID again with the *same* TF-IDF vocab
    X_tr_again = tfidf.transform(X_tr_text)
    X_val_again = tfidf.transform(X_val_text)
    dtrain_again = xgb.DMatrix(X_tr_again, label=y_tr, weight=sample_weight_tr)
    dvalid_again = xgb.DMatrix(X_val_again, label=y_val)

    best_params = {
        "objective": "multi:softprob",
        "num_class": num_classes,
        "tree_method": cfg.tree_method,
        "eval_metric": ["mlogloss", "merror"],
        "eta": study.best_trial.params.get("eta"),
        "max_depth": study.best_trial.params.get("max_depth"),
        "min_child_weight": study.best_trial.params.get("min_child_weight"),
        "gamma": study.best_trial.params.get("gamma"),
        "subsample": study.best_trial.params.get("subsample"),
        "colsample_bytree": study.best_trial.params.get("colsample_bytree"),
        "reg_lambda": study.best_trial.params.get("reg_lambda"),
        "reg_alpha": study.best_trial.params.get("reg_alpha"),
        "seed": RANDOM_STATE,
    }

    print("\nRetraining best params on TRAIN (with early stopping on VALID)…")
    booster = xgb.train(
        params=best_params,
        dtrain=dtrain_again,                   # train on Train' to keep early stopping behavior consistent
        num_boost_round=2000,
        evals=[(dtrain_again, "train"), (dvalid_again, "valid")],
        early_stopping_rounds=60,
        verbose_eval=False,
    )
    # (Optionally, you could retrain on *all* TRAIN without early stopping:
    #  booster = xgb.train(params=best_params, dtrain=dtrain_full, num_boost_round=booster.best_iteration+1))

    # ---------- Evaluate on TEST ----------
    best_it = booster.best_iteration
    if best_it is not None:
        y_test_prob = booster.predict(dtest, iteration_range=(0, best_it + 1))
    else:
        y_test_prob = booster.predict(dtest)
    y_test_pred = np.argmax(y_test_prob, axis=1)

    print("\n=== TEST performance ===")
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.3f}")
    print(f"Macro F1:  {f1_score(y_test, y_test_pred, average='macro'):.3f}")
    print(classification_report(y_test, y_test_pred, target_names=classes, digits=3))

    cm = confusion_matrix(y_test, y_test_pred, labels=np.arange(num_classes))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]))

    # ---------- Save bundle ----------
    # Store TF-IDF vocabulary, label encoder, and trained booster
    save_bundle(cfg.save_path, tfidf, le, booster)


if __name__ == "__main__":
    main()
