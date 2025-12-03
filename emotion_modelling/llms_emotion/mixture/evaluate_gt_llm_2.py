#!/usr/bin/env python3
"""
Mixture-aware evaluation: LLM vs DistilBERT on 6x20 mixed-emotion sample.

Inputs:
  ./sampled_6x20_mixed_with_scores.csv   (DistilBERT "GT")
      - review_pk, content, cluster (maybe),
        top1_label, top1_conf, top2_label, top2_conf,
        p_sadness, p_joy, p_love, p_anger, p_fear, p_surprise

  ./runs/llm_6x20_mixed_emotions.csv     (LLM)
      - review_pk,
        top1_label, top1_conf, top2_label, top2_conf,
        p_sadness, p_joy, p_love, p_anger, p_fear, p_surprise

Metrics:
  - JS divergence between 6-dim distributions
  - Cosine similarity between distributions
  - Per-emotion Pearson correlation
  - Top-1 label accuracy + Cohen's kappa
  - Mixture accuracy: unordered top2 sets match (GT vs LLM)
  - Print mismatched mixtures with review text
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

GT_CSV  = "./sampled_6x20_mixed_with_scores.csv"
LLM_CSV = "./runs/llm_6x20_mixed_emotions.csv"

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Jensen–Shannon divergence between rows of p and q.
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
    """
    num = np.sum(p * q, axis=1)
    p_norm = np.linalg.norm(p, axis=1)
    q_norm = np.linalg.norm(q, axis=1)
    denom = np.maximum(p_norm * q_norm, eps)
    return num / denom


def safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """
    Pearson correlation between two 1D arrays.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("safe_pearson_corr expects 1D arrays")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def main():
    df_gt = pd.read_csv(GT_CSV)
    df_llm = pd.read_csv(LLM_CSV)

    # Prefix to avoid collisions; keep 'content' as is
    df_gt = df_gt.rename(columns={
        col: f"gt_{col}" for col in df_gt.columns
        if col not in ["review_pk", "content"]
    })
    df_llm = df_llm.rename(columns={
        col: f"llm_{col}" for col in df_llm.columns
        if col not in ["review_pk"]
    })

    df = pd.merge(df_gt, df_llm, on="review_pk", how="inner")
    print(f"Merged rows: {len(df)}")

    # ----------------- Distribution metrics ----------------- #
    gt_cols = [f"gt_p_{e}" for e in EMOTIONS]
    llm_cols = [f"llm_p_{e}" for e in EMOTIONS]

    if not set(gt_cols).issubset(df.columns):
        raise ValueError(f"Missing GT prob columns: {gt_cols}")
    if not set(llm_cols).issubset(df.columns):
        raise ValueError(f"Missing LLM prob columns: {llm_cols}")

    gt_probs = df[gt_cols].to_numpy(dtype=float)
    llm_probs = df[llm_cols].to_numpy(dtype=float)

    # JS divergence
    js = js_divergence(gt_probs, llm_probs)
    print("\n=== Jensen–Shannon divergence (6-emotion distributions) ===")
    print(f"Mean JS:   {js.mean():.4f}")
    print(f"Median JS: {np.median(js):.4f}")
    print(f"Min JS:    {js.min():.4f}")
    print(f"Max JS:    {js.max():.4f}")

    # Cosine similarity
    cos = cosine_similarity_rows(gt_probs, llm_probs)
    print("\n=== Cosine similarity (GT vs LLM distributions) ===")
    print(f"Mean cosine:   {cos.mean():.4f}")
    print(f"Median cosine: {np.median(cos):.4f}")
    print(f"Min cosine:    {cos.min():.4f}")
    print(f"Max cosine:    {cos.max():.4f}")

    # Per-emotion Pearson correlation
    print("\n=== Per-emotion Pearson correlation (GT prob vs LLM prob) ===")
    corrs = {}
    for idx, emo in enumerate(EMOTIONS):
        c = safe_pearson_corr(gt_probs[:, idx], llm_probs[:, idx])
        corrs[emo] = c
        if np.isnan(c):
            print(f"{emo:9s}: nan")
        else:
            print(f"{emo:9s}: {c:.4f}")

    valid_corrs = [v for v in corrs.values() if not np.isnan(v)]
    if valid_corrs:
        print(f"\nMean Pearson correlation across emotions: {np.mean(valid_corrs):.4f}")
    else:
        print("\nMean Pearson correlation across emotions: nan")

    # ----------------- Top-1 label metrics ----------------- #
    if "gt_top1_label" in df.columns and "llm_top1_label" in df.columns:
        y_true = df["gt_top1_label"].astype(str)
        y_pred = df["llm_top1_label"].astype(str)

        acc = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)

        print("\n=== Top-1 label agreement ===")
        print(f"Accuracy:    {acc:.4f}")
        print(f"Cohen's κ:   {kappa:.4f}")

        print("\nConfusion matrix (rows=GT, cols=LLM):")
        labels = sorted(set(y_true) | set(y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_df = pd.DataFrame(
            cm,
            index=[f"gt_{l}" for l in labels],
            columns=[f"llm_{l}" for l in labels],
        )
        print(cm_df)

        print("\nClassification report (per emotion):")
        print(classification_report(y_true, y_pred, digits=3))

    else:
        print("\nNo top1_label columns found, skipping top-1 metrics.")

    # ----------------- Mixture (top2-set) metrics ----------------- #
    if all(c in df.columns for c in ["gt_top1_label", "gt_top2_label",
                                     "llm_top1_label", "llm_top2_label"]):
        gt_top1 = df["gt_top1_label"].astype(str)
        gt_top2 = df["gt_top2_label"].astype(str)
        llm_top1 = df["llm_top1_label"].astype(str)
        llm_top2 = df["llm_top2_label"].astype(str)

        mixture_matches = []
        for g1, g2, l1, l2 in zip(gt_top1, gt_top2, llm_top1, llm_top2):
            gt_set = {g1, g2}
            llm_set = {l1, l2}
            # unordered top-2 set equality
            mixture_matches.append(gt_set == llm_set)

        mixture_matches = np.array(mixture_matches, dtype=bool)
        mixture_acc = mixture_matches.mean() if len(mixture_matches) > 0 else float("nan")

        print("\n=== Mixture (unordered top-2) agreement ===")
        print(f"Mixture accuracy (same top-2 set): {mixture_acc:.4f}")
        print(f"Total matched mixtures: {mixture_matches.sum()}/{len(mixture_matches)}")

        # # Print mismatched mixtures with text
        # mismix = df[~mixture_matches]
        # print("\n=== Mismatched mixtures (GT top2 vs LLM top2) ===")
        # print(f"Total mismatched mixtures: {len(mismix)}\n")

        # for _, row in mismix.iterrows():
        #     print(f"review_pk: {row['review_pk']}")
        #     print(f"GT top2:   ({row['gt_top1_label']}, {row['gt_top2_label']})"
        #           f"  conf=({row['gt_top1_conf']:.2f}, {row['gt_top2_conf']:.2f})")
        #     print(f"LLM top2:  ({row['llm_top1_label']}, {row['llm_top2_label']})"
        #           f"  conf=({row['llm_top1_conf']:.2f}, {row['llm_top2_conf']:.2f})")
        #     print("Review:")
        #     print(row["content"])
        #     print("-" * 80)
    else:
        print("\nNo full top2 columns found, skipping mixture metrics.")


if __name__ == "__main__":
    main()
