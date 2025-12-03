#!/usr/bin/env python3
"""
Evaluate LLM 6-emotion labels vs dataset labels.

Inputs:
  ./runs/open_6_emotions_w_confidence.csv  (LLM)
  ./sampled_reviews_100_6_emotions.csv     (ground truth dataset)

Both have:
  review_pk, cluster, top1_label, top1_conf, top2_label, top2_conf,
  p_sadness, p_joy, p_love, p_anger, p_fear, p_surprise

Metrics:
  - Mean / median JS divergence over the 6-dim distributions
  - Cosine similarity between distributions
  - Per-emotion Pearson correlation (GT vs LLM probs)
  - Accuracy and Cohen's kappa on top1_label
  - Per-class precision/recall/F1
  - Print review + gt label + LLM label for mismatches
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

LLM_CSV = "./runs/open_6_emotions_w_confidence.csv"
GT_CSV  = "./sampled_reviews_100_6_emotions.csv"

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Jensen–Shannon divergence between rows of p and q.
    p, q: shape (n_samples, n_classes), assumed non-negative and row-normalized.
    Returns: 1D array of length n_samples with JS divergence per sample.
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)

    m = 0.5 * (p + q)

    def kl(a, b):
        return np.sum(a * np.log(a / b), axis=1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cosine_similarity_rows(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Cosine similarity between corresponding rows of p and q.
    p, q: shape (n_samples, n_classes)
    Returns: 1D array of length n_samples with cosine similarity per sample.
    """
    # Flatten probabilities just in case, but they’re already row-wise
    num = np.sum(p * q, axis=1)
    p_norm = np.linalg.norm(p, axis=1)
    q_norm = np.linalg.norm(q, axis=1)
    denom = np.maximum(p_norm * q_norm, eps)
    return num / denom


def safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """
    Pearson correlation between two 1D arrays.
    Returns np.nan if variance is zero in either x or y.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("safe_pearson_corr expects 1D arrays")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan  # no variance
    return float(np.corrcoef(x, y)[0, 1])


def main():
    # --- load and rename to avoid collisions ---
    df_llm = pd.read_csv(LLM_CSV)
    df_gt = pd.read_csv(GT_CSV)

    # Prefix columns except keys; keep 'content' as-is for the review text
    df_llm = df_llm.rename(columns={
        col: f"llm_{col}" for col in df_llm.columns
        if col not in ["review_pk", "cluster"]
    })
    df_gt = df_gt.rename(columns={
        col: f"gt_{col}" for col in df_gt.columns
        if col not in ["review_pk", "cluster", "content"]
    })

    # --- merge on review_pk and cluster ---
    df = pd.merge(df_gt, df_llm, on=["review_pk", "cluster"], how="inner")

    print(f"Merged rows: {len(df)}")

    # --- extract distributions ---
    gt_cols = [f"gt_p_{e}" for e in EMOTIONS]
    llm_cols = [f"llm_p_{e}" for e in EMOTIONS]

    if not set(gt_cols).issubset(df.columns):
        raise ValueError(f"Missing ground-truth prob columns: {gt_cols}")
    if not set(llm_cols).issubset(df.columns):
        raise ValueError(f"Missing LLM prob columns: {llm_cols}")

    gt_probs = df[gt_cols].to_numpy(dtype=float)
    llm_probs = df[llm_cols].to_numpy(dtype=float)

    # --- JS divergence ---
    js = js_divergence(gt_probs, llm_probs)
    print("\n=== Jensen–Shannon divergence (6-emotion distributions) ===")
    print(f"Mean JS:   {js.mean():.4f}")
    print(f"Median JS: {np.median(js):.4f}")
    print(f"Min JS:    {js.min():.4f}")
    print(f"Max JS:    {js.max():.4f}")

    # --- Cosine similarity between distributions ---
    cos = cosine_similarity_rows(gt_probs, llm_probs)
    print("\n=== Cosine similarity (GT vs LLM distributions) ===")
    print(f"Mean cosine:   {cos.mean():.4f}")
    print(f"Median cosine: {np.median(cos):.4f}")
    print(f"Min cosine:    {cos.min():.4f}")
    print(f"Max cosine:    {cos.max():.4f}")

    # --- Per-emotion Pearson correlation ---
    print("\n=== Per-emotion Pearson correlation (GT prob vs LLM prob) ===")
    corrs = {}
    for idx, emo in enumerate(EMOTIONS):
        c = safe_pearson_corr(gt_probs[:, idx], llm_probs[:, idx])
        corrs[emo] = c
        print(f"{emo:9s}: {c:.4f}" if not np.isnan(c) else f"{emo:9s}: nan")

    # Mean correlation across emotions (ignoring NaNs)
    corr_vals = [v for v in corrs.values() if not np.isnan(v)]
    if corr_vals:
        print(f"\nMean Pearson correlation across emotions: {np.mean(corr_vals):.4f}")
    else:
        print("\nMean Pearson correlation across emotions: nan (no valid correlations)")

    # --- top1 label agreement ---
    if "gt_top1_label" not in df.columns or "llm_top1_label" not in df.columns:
        print("\nNo top1_label columns found, skipping label-based metrics.")
        return

    y_true = df["gt_top1_label"].astype(str)
    y_pred = df["llm_top1_label"].astype(str)

    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    print("\n=== Top-1 label agreement ===")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Cohen's κ:   {kappa:.4f}")

    print("\nConfusion matrix (rows=ground truth, cols=LLM):")
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"gt_{l}" for l in labels],
                         columns=[f"llm_{l}" for l in labels])
    print(cm_df)

    print("\nClassification report (per emotion):")
    print(classification_report(y_true, y_pred, digits=3))

    # --- print mismatched reviews ---
    mismatches = df[y_true != y_pred]
    print("\n=== Mismatched labels (ground truth vs LLM) ===")
    print(f"Total mismatches: {len(mismatches)}\n")

    for _, row in mismatches.iterrows():
        print(f"review_pk: {row['review_pk']}")
        print(f"Ground truth label: {row['gt_top1_label']}")
        print(f"LLM label:         {row['llm_top1_label']}")
        print("Review:")
        print(row["content"])
        print("-" * 80)


if __name__ == "__main__":
    main()
