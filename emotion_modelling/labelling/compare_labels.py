#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare LLM labels (Groq, Mistral) to human emotion labels.

Inputs (CSV, all with a 'Content' column):
- ./runs/sampled_reviews_with_labels.csv  (columns: Content, emotion)   # human labels
- ./runs/groq.csv                         (columns: Content, label_groq)
- ./runs/mistral.csv                      (columns: Content, label_mistral)

Outputs:
- ./runs/metrics/summary_metrics.csv
- ./runs/metrics/per_emotion_report.csv
- Plots (PNG) in ./runs/metrics/
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
)

# --------------------------
# CONFIG
# --------------------------
HUMAN_CSV   = "./runs/sampled_reviews_with_labels.csv"
GROQ_CSV    = "./runs/groq.csv"
MISTRAL_CSV = "./runs/mistral.csv"

OUT_DIR = "./runs/metrics"
os.makedirs(OUT_DIR, exist_ok=True)

# Constrain to a known label set:
LABEL_SET = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]
LABEL_SET = [l.strip().lower() for l in LABEL_SET]

# --------------------------
# HELPERS
# --------------------------
def normalize_label(x):
    """Normalize raw label: strip, lowercase; convert blanks to None."""
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"none", "nan"}:
        return None
    s = s.lower()
    # keep only labels from the label set, else treat as None (optional)
    if LABEL_SET and (s not in LABEL_SET):
        return None
    return s

def load_and_merge():
    df_h = pd.read_csv(HUMAN_CSV)
    df_g = pd.read_csv(GROQ_CSV)
    df_m = pd.read_csv(MISTRAL_CSV)

    # Basic sanity checks
    for df, need_cols in [
        (df_h, {"Content","emotion"}),
        (df_g, {"Content","label_groq"}),
        (df_m, {"Content","label_mistral"})
    ]:
        missing = need_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {missing} in one of the CSVs")

    # Normalize keys & labels
    df_h["Content"] = df_h["Content"].astype(str)
    df_g["Content"] = df_g["Content"].astype(str)
    df_m["Content"] = df_m["Content"].astype(str)

    df_h["emotion"]        = df_h["emotion"].apply(normalize_label)
    df_g["label_groq"]     = df_g["label_groq"].apply(normalize_label)
    df_m["label_mistral"]  = df_m["label_mistral"].apply(normalize_label)

    # Inner join on Content (only compare overlapping rows)
    merged = df_h.merge(df_g, on="Content", how="inner").merge(df_m, on="Content", how="inner")

    # Drop rows with missing human labels (if any)
    merged = merged[merged["emotion"].notna()].copy()

    return merged

def compute_core_metrics(df, pred_col, gold_col="emotion"):
    """Compute strict/conditional metrics and kappa for one model."""
    y_true = df[gold_col].tolist()
    y_pred = df[pred_col].tolist()

    n_total = len(y_true)
    blanks_mask = pd.Series(y_pred).isna()
    n_blank = int(blanks_mask.sum())

    # Strict: count blanks as wrong
    correct_strict = int(sum((pd.Series(y_pred) == pd.Series(y_true)).fillna(False)))
    acc_strict = correct_strict / n_total if n_total > 0 else 0.0

    # Conditional: exclude blanks
    if n_total - n_blank > 0:
        mask_non_blank = ~blanks_mask
        y_true_nb = list(pd.Series(y_true)[mask_non_blank])
        y_pred_nb = list(pd.Series(y_pred)[mask_non_blank])
        acc_cond = sum(pd.Series(y_true_nb) == pd.Series(y_pred_nb)) / len(y_true_nb)
        f1_macro   = f1_score(y_true_nb, y_pred_nb, average="macro", labels=LABEL_SET, zero_division=0)
        f1_weight  = f1_score(y_true_nb, y_pred_nb, average="weighted", labels=LABEL_SET, zero_division=0)
        prec_macro = precision_score(y_true_nb, y_pred_nb, average="macro", labels=LABEL_SET, zero_division=0)
        rec_macro  = recall_score(y_true_nb, y_pred_nb, average="macro", labels=LABEL_SET, zero_division=0)
        kappa      = cohen_kappa_score(y_true_nb, y_pred_nb, labels=LABEL_SET)
    else:
        acc_cond = np.nan
        f1_macro = f1_weight = prec_macro = rec_macro = np.nan
        kappa = np.nan

    return {
        "n_total": n_total,
        "n_blank": n_blank,
        "blank_rate": n_blank / n_total if n_total > 0 else 0.0,
        "accuracy_strict": acc_strict,
        "accuracy_conditional": acc_cond,
        "f1_macro_nonblank": f1_macro,
        "f1_weighted_nonblank": f1_weight,
        "precision_macro_nonblank": prec_macro,
        "recall_macro_nonblank": rec_macro,
        "cohens_kappa_nonblank": kappa,
    }

def per_emotion_table(df, pred_col, gold_col="emotion"):
    """Per-emotion precision/recall/F1 + accuracy per class (conditional on non-blank)."""
    mask = df[pred_col].notna()
    if mask.sum() == 0:
        return pd.DataFrame(columns=["emotion","support","precision","recall","f1","accuracy_class"])

    y_true = df.loc[mask, gold_col]
    y_pred = df.loc[mask, pred_col]

    # classification_report as dict
    rpt = classification_report(
        y_true, y_pred, labels=LABEL_SET, output_dict=True, zero_division=0
    )

    rows = []
    for emo in LABEL_SET:
        if emo in rpt:
            pr = rpt[emo]
            # "class accuracy": among gold==emo, how many predicted emo
            support = int(pr.get("support", 0))
            rows.append({
                "emotion": emo,
                "support": support,
                "precision": pr.get("precision", 0.0),
                "recall": pr.get("recall", 0.0),
                "f1": pr.get("f1-score", 0.0),
                "accuracy_class": pr.get("recall", 0.0)  # recall == per-class accuracy on positives
            })
    return pd.DataFrame(rows)

def plot_grouped_bars(core_groq, core_mistral, out_path):
    metrics = ["accuracy_strict","accuracy_conditional","blank_rate"]
    labels = ["Accuracy (strict)","Accuracy (non-blank)","Blank rate"]
    models = ["Groq","Mistral"]
    data = np.array([
        [core_groq[m] for m in metrics],
        [core_mistral[m] for m in metrics]
    ]) * 100.0

    fig, ax = plt.subplots(figsize=(8,5))
    x = np.arange(len(models))
    width = 0.26
    for i, lab in enumerate(labels):
        ax.bar(x + (i-1)*width, data[:,i], width, label=lab)
    ax.set_ylabel("Percent")
    ax.set_title("Model Comparison: Accuracy, Conditional Accuracy, Blank Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc="best")
    ax.set_ylim(0, 100)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(x[i]+(j-1)*width, data[i,j]+1, f"{data[i,j]:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_stacked_bars(df, out_path):
    # Build stacked breakdown for each model
    def breakdown(pred_col):
        n = len(df)
        blanks = df[pred_col].isna().sum()
        correct = ((df[pred_col] == df["emotion"]) & df[pred_col].notna()).sum()
        incorrect = n - blanks - correct
        return correct/n*100, incorrect/n*100, blanks/n*100

    c_g, i_g, b_g = breakdown("label_groq")
    c_m, i_m, b_m = breakdown("label_mistral")

    models = ["Groq","Mistral"]
    correct  = [c_g, c_m]
    incorrect= [i_g, i_m]
    blanks   = [b_g, b_m]

    fig, ax = plt.subplots(figsize=(7,4.5))
    x = np.arange(len(models))
    ax.bar(x, correct, label="Correct")
    ax.bar(x, incorrect, bottom=correct, label="Incorrect")
    ax.bar(x, blanks, bottom=np.array(correct)+np.array(incorrect), label="Blank")
    ax.set_ylabel("Percent")
    ax.set_title("Outcome Breakdown (100% = all samples)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 100)
    for i in range(len(models)):
        total = 0
        for v in [correct[i], incorrect[i], blanks[i]]:
            ax.text(i, total + v/2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
            total += v
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_per_emotion_f1(df_groq, df_mistral, out_path, top_k=None):
    # merge on emotion; keep only emotions with support>0 in either
    g = df_groq.rename(columns={"f1":"f1_groq","support":"support_g"})
    m = df_mistral.rename(columns={"f1":"f1_mistral","support":"support_m"})
    j = g.merge(m, on="emotion", how="outer").fillna(0)
    # Optionally, pick top_k by total support
    j["total_support"] = j["support_g"] + j["support_m"]
    if top_k:
        j = j.sort_values("total_support", ascending=False).head(top_k)

    emotions = j["emotion"].tolist()
    f1g = j["f1_groq"].tolist()
    f1m = j["f1_mistral"].tolist()

    x = np.arange(len(emotions))
    width = 0.38
    fig, ax = plt.subplots(figsize=(min(12, 1.2*len(emotions)+4), 5))
    ax.bar(x - width/2, f1g, width, label="Groq")
    ax.bar(x + width/2, f1m, width, label="Mistral")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1 (non-blank)")
    ax.set_title("Per-Emotion F1 (non-blank predictions)")
    ax.set_xticks(x)
    ax.set_xticklabels(emotions, rotation=45, ha="right")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_confusion(df, pred_col, title, out_path):
    # Only on non-blank predictions
    sub = df[df[pred_col].notna()]
    if sub.empty:
        # create an empty figure to avoid crashing pipelines
        fig, ax = plt.subplots(figsize=(5,4))
        ax.set_axis_off()
        ax.set_title(title + " (no predictions)")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return
    y_true = sub["emotion"].tolist()
    y_pred = sub[pred_col].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_SET)
    # normalize by row (true class)
    with np.errstate(all='ignore'):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm, nan=0.0)

    fig, ax = plt.subplots(figsize=(max(8, 0.35*len(LABEL_SET)+6), max(6, 0.35*len(LABEL_SET)+4)))
    im = ax.imshow(cm_norm, aspect='auto')
    ax.set_title(title + " — Confusion (row-normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Human (True)")
    ax.set_xticks(np.arange(len(LABEL_SET)))
    ax.set_yticks(np.arange(len(LABEL_SET)))
    ax.set_xticklabels(LABEL_SET, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(LABEL_SET, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def compute_overlap_breakdown(df):
    """Return counts for: both correct / only Groq / only Mistral / both wrong / blanks."""
    # define helpers
    g_blank = df["label_groq"].isna()
    m_blank = df["label_mistral"].isna()
    g_correct = (df["label_groq"] == df["emotion"]) & (~g_blank)
    m_correct = (df["label_mistral"] == df["emotion"]) & (~m_blank)

    both_correct    = (g_correct & m_correct).sum()
    only_groq       = (g_correct & ~m_correct & ~m_blank).sum()
    only_mistral    = (~g_correct & ~g_blank & m_correct).sum()
    both_wrong      = ((~g_correct & ~g_blank) & (~m_correct & ~m_blank)).sum()
    groq_blank_any  = g_blank.sum()
    mistral_blank_any = m_blank.sum()

    n = len(df)
    return pd.DataFrame({
        "category": ["Both correct","Only Groq correct","Only Mistral correct","Both wrong","Groq blank","Mistral blank"],
        "count": [both_correct, only_groq, only_mistral, both_wrong, groq_blank_any, mistral_blank_any],
        "percent": [v/n*100 for v in [both_correct, only_groq, only_mistral, both_wrong, groq_blank_any, mistral_blank_any]]
    })

def plot_overlap_bars(overlap_df, out_path):
    fig, ax = plt.subplots(figsize=(8,4.5))
    x = np.arange(len(overlap_df))
    ax.bar(x, overlap_df["percent"].values)
    ax.set_xticks(x)
    ax.set_xticklabels(overlap_df["category"].tolist(), rotation=20, ha="right")
    ax.set_ylabel("Percent of all samples")
    ax.set_title("Groq vs Mistral vs Human — Overlap Breakdown")
    for i, p in enumerate(overlap_df["percent"].values):
        ax.text(i, p+0.8, f"{p:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# --------------------------
# MAIN
# --------------------------
def main():
    df = load_and_merge()

    # Core metrics
    core_groq    = compute_core_metrics(df, "label_groq", "emotion")
    core_mistral = compute_core_metrics(df, "label_mistral", "emotion")

    # Save summary table
    summary = pd.DataFrame([
        {"model":"Groq", **core_groq},
        {"model":"Mistral", **core_mistral},
    ])
    summary.to_csv(os.path.join(OUT_DIR, "summary_metrics.csv"), index=False)

    # Per-emotion tables
    per_g = per_emotion_table(df, "label_groq", "emotion")
    per_m = per_emotion_table(df, "label_mistral", "emotion")
    per_g["model"] = "Groq"
    per_m["model"] = "Mistral"
    per_all = pd.concat([per_g, per_m], ignore_index=True)
    per_all.to_csv(os.path.join(OUT_DIR, "per_emotion_report.csv"), index=False)

    # Plots
    plot_grouped_bars(core_groq, core_mistral, os.path.join(OUT_DIR, "grouped_accuracy_blank.png"))
    plot_stacked_bars(df, os.path.join(OUT_DIR, "stacked_outcome.png"))
    plot_per_emotion_f1(per_g, per_m, os.path.join(OUT_DIR, "per_emotion_f1.png"), top_k=None)
    plot_confusion(df, "label_groq",   "Human vs Groq",    os.path.join(OUT_DIR, "cm_human_groq.png"))
    plot_confusion(df, "label_mistral","Human vs Mistral", os.path.join(OUT_DIR, "cm_human_mistral.png"))

    # Overlap breakdown
    overlap = compute_overlap_breakdown(df)
    overlap.to_csv(os.path.join(OUT_DIR, "overlap_breakdown.csv"), index=False)
    plot_overlap_bars(overlap, os.path.join(OUT_DIR, "overlap_breakdown.png"))

    # Console summary
    print("\n=== SUMMARY (core) ===")
    print(summary.to_string(index=False))
    print("\nSaved:")
    print(f" - {os.path.join(OUT_DIR, 'summary_metrics.csv')}")
    print(f" - {os.path.join(OUT_DIR, 'per_emotion_report.csv')}")
    print(f" - plots in {OUT_DIR}/")

if __name__ == "__main__":
    main()
