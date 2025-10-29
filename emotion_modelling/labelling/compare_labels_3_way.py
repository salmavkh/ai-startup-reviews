#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
3-way polarity comparison (positive / negative / neutral) for Groq & Mistral vs human labels.

Inputs:
- ./runs/sampled_reviews_with_labels.csv  (Content, emotion)        # human
- ./runs/groq.csv                         (Content, label_groq)
- ./runs/mistral.csv                      (Content, label_mistral)

Outputs in ./runs/metrics_3_way/:
- summary_metrics_3way.csv
- per_class_report_3way.csv
- cm_human_groq_3way.png
- cm_human_mistral_3way.png
- grouped_metrics_3way.png
- stacked_outcome_3way.png
"""

import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

# --------------------------
# CONFIG
# --------------------------
HUMAN_CSV   = "./runs/sampled_reviews_with_labels.csv"
GROQ_CSV    = "./runs/groq.csv"
MISTRAL_CSV = "./runs/mistral.csv"

OUT_DIR = "./runs/metrics_3_way"
os.makedirs(OUT_DIR, exist_ok=True)

# Fine-grained label set (to validate inputs)
LABEL_SET = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]
LABEL_SET = [l.strip().lower() for l in LABEL_SET]

# # 3-way polarity mapping
# POSITIVE = {
#     "admiration","amusement","approval","caring","desire","excitement",
#     "gratitude","joy","love","optimism","pride","relief"
# }
# NEGATIVE = {
#     "anger","annoyance","disappointment","disapproval","disgust",
#     "embarrassment","fear","grief","remorse","sadness","nervousness"
# }
# NEUTRAL  = {"confusion","curiosity","realization","surprise","neutral"}

# 3-way polarity mapping from lexicon (Saif M. Mohamed)
POSITIVE = { # positive 1 negative 0
    "admiration","amusement","approval","caring","desire","excitement",
    "gratitude","joy","love","optimism","pride","relief", "curiosity"
}
NEGATIVE = { # positive 0 negative 1
    "anger","annoyance","disappointment","disapproval","disgust",
    "embarrassment","fear","grief","remorse","sadness", "confusion"
}
NEUTRAL  = { # positive 0 negative 0
    "realization","surprise","neutral", "nervousness"
}

# note:
# no "caring" but "uncaring" is labelled as negative. also: "desire" for "undesire"
# no "joy" so i use synonim "happy", no "anger" so i use "angry", no "disgust", no "fear"
# no "sadness" but because "remorse" is negative, and "sadness" is remorse, so "sadness" is negative
# none: "realization" -> "realism", "realistic", "reality" is neutral

FINE_TO_POLARITY = {lbl: "positive" for lbl in POSITIVE}
FINE_TO_POLARITY.update({lbl: "negative" for lbl in NEGATIVE})
FINE_TO_POLARITY.update({lbl: "neutral"  for lbl in NEUTRAL})

POLARITY_ORDER = ["positive","negative","neutral"]  # fixed order for metrics/plots

# --------------------------
# HELPERS
# --------------------------
def normalize_label(x):
    """Lower/trim; blanks or OOV -> None."""
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x).strip().lower()
    if s == "" or s in {"none", "nan"}:
        return None
    if s not in LABEL_SET:
        return None
    return s

def to_polarity(lbl):
    """Map fine-grained label to polarity; None if blank or unmapped."""
    if lbl is None:
        return None
    return FINE_TO_POLARITY.get(lbl)  # returns None if somehow not in mapping

def load_and_merge():
    df_h = pd.read_csv(HUMAN_CSV)
    df_g = pd.read_csv(GROQ_CSV)
    df_m = pd.read_csv(MISTRAL_CSV)

    for df, cols in [(df_h, {"Content","emotion"}),
                     (df_g, {"Content","label_groq"}),
                     (df_m, {"Content","label_mistral"})]:
        miss = cols - set(df.columns)
        if miss:
            raise ValueError(f"Missing columns {miss}")

    # Normalize
    for df in (df_h, df_g, df_m):
        df["Content"] = df["Content"].astype(str)

    df_h["emotion"]        = df_h["emotion"].apply(normalize_label)
    df_g["label_groq"]     = df_g["label_groq"].apply(normalize_label)
    df_m["label_mistral"]  = df_m["label_mistral"].apply(normalize_label)

    # Join on Content
    merged = df_h.merge(df_g, on="Content", how="inner").merge(df_m, on="Content", how="inner")

    # Drop rows with missing human labels
    merged = merged[merged["emotion"].notna()].copy()

    # Map to polarity
    merged["gold_polarity"]   = merged["emotion"].apply(to_polarity)
    merged["groq_polarity"]   = merged["label_groq"].apply(to_polarity)
    merged["mistral_polarity"]= merged["label_mistral"].apply(to_polarity)

    # Drop rows where human polarity is None (shouldn't happen with given mapping)
    merged = merged[merged["gold_polarity"].notna()].copy()

    return merged

def core_metrics_3way(df, pred_col, gold_col="gold_polarity"):
    y_true = df[gold_col].tolist()
    y_pred = df[pred_col].tolist()
    n      = len(y_true)

    # blanks
    blanks = pd.Series(y_pred).isna().sum()
    blank_rate = blanks / n if n else 0.0

    # strict accuracy (blanks wrong)
    correct = int(sum((pd.Series(y_pred) == pd.Series(y_true)).fillna(False)))
    acc_strict = correct / n if n else 0.0

    # conditional (exclude blanks)
    if n - blanks > 0:
        mask = pd.Series(y_pred).notna()
        y_true_nb = list(pd.Series(y_true)[mask])
        y_pred_nb = list(pd.Series(y_pred)[mask])
        acc_cond  = (pd.Series(y_true_nb) == pd.Series(y_pred_nb)).mean()
        f1_macro  = f1_score(y_true_nb, y_pred_nb, average="macro", labels=POLARITY_ORDER, zero_division=0)
    else:
        acc_cond = np.nan
        f1_macro = np.nan

    return {
        "n_total": n,
        "n_blank": int(blanks),
        "blank_rate": blank_rate,
        "accuracy_strict": acc_strict,
        "accuracy_conditional": acc_cond,
        "macro_f1_nonblank": f1_macro,
    }

def per_class_report_3way(df, pred_col, gold_col="gold_polarity"):
    mask = df[pred_col].notna()
    if mask.sum() == 0:
        return pd.DataFrame(columns=["class","support","precision","recall","f1"])
    y_true = df.loc[mask, gold_col]
    y_pred = df.loc[mask, pred_col]
    rpt = classification_report(y_true, y_pred, labels=POLARITY_ORDER, output_dict=True, zero_division=0)
    rows = []
    for cls in POLARITY_ORDER:
        if cls in rpt:
            pr = rpt[cls]
            rows.append({
                "class": cls,
                "support": int(pr.get("support", 0)),
                "precision": pr.get("precision", 0.0),
                "recall": pr.get("recall", 0.0),
                "f1": pr.get("f1-score", 0.0),
            })
    return pd.DataFrame(rows)

def plot_confusion_3way(df, pred_col, title, out_path):
    sub = df[df[pred_col].notna()]
    if sub.empty:
        fig, ax = plt.subplots(figsize=(4.5,3.5))
        ax.axis("off")
        ax.set_title(title + " (no predictions)")
        fig.savefig(out_path, dpi=200); plt.close(fig); return

    cm = confusion_matrix(sub["gold_polarity"], sub[pred_col], labels=POLARITY_ORDER)
    with np.errstate(all='ignore'):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm, nan=0.0)

    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm_norm, aspect='auto')
    ax.set_title(title + " — Confusion (row-normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Human (True)")
    ax.set_xticks(np.arange(len(POLARITY_ORDER)))
    ax.set_yticks(np.arange(len(POLARITY_ORDER)))
    ax.set_xticklabels(POLARITY_ORDER)
    ax.set_yticklabels(POLARITY_ORDER)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i,j]*100:.0f}%", ha="center", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_grouped_metrics(core_groq, core_mistral, out_path):
    labels = ["Accuracy (strict)","Accuracy (non-blank)","Blank rate","Macro-F1 (non-blank)"]
    keys   = ["accuracy_strict","accuracy_conditional","blank_rate","macro_f1_nonblank"]
    data = np.array([
        [core_groq[k]    for k in keys],
        [core_mistral[k] for k in keys],
    ], dtype=float)

    # convert rates to percent except macro-F1 (keep 0..1)
    to_pct = [0,1,2]  # indices to convert to percent
    data[:, to_pct] = data[:, to_pct] * 100.0

    fig, ax = plt.subplots(figsize=(9,5))
    x = np.arange(2)  # Groq, Mistral
    width = 0.2
    for i in range(len(labels)):
        ax.bar(x + (i-1.5)*width, data[:,i], width, label=labels[i])
        for m in range(2):
            val = data[m,i]
            txt = f"{val:.1f}%" if i in to_pct else f"{val:.2f}"
            ax.text(x[m] + (i-1.5)*width, val + (1.0 if i in to_pct else 0.02), txt,
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["Groq","Mistral"])
    ax.set_title("3-way Polarity: Metrics by Model")
    ax.set_ylabel("Percent / Score")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_stacked_outcome(df, out_path):
    def breakdown(pred_col):
        n = len(df)
        blanks = df[pred_col].isna().sum()
        correct = ((df[pred_col] == df["gold_polarity"]) & df[pred_col].notna()).sum()
        incorrect = n - blanks - correct
        return correct/n*100, incorrect/n*100, blanks/n*100

    c_g, i_g, b_g = breakdown("groq_polarity")
    c_m, i_m, b_m = breakdown("mistral_polarity")

    models = ["Groq","Mistral"]
    fig, ax = plt.subplots(figsize=(7,4.5))
    x = np.arange(2)
    ax.bar(x, [c_g, c_m], label="Correct")
    ax.bar(x, [i_g, i_m], bottom=[c_g, c_m], label="Incorrect")
    ax.bar(x, [b_g, b_m], bottom=[c_g+i_g, c_m+i_m], label="Blank")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Percent of all samples")
    ax.set_title("Outcome Breakdown (3-way)")
    ax.set_ylim(0, 100)
    for i in range(2):
        tot = 0
        for v in ([c_g, c_m][i], [i_g, i_m][i], [b_g, b_m][i]):
            ax.text(i, tot + v/2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
            tot += v
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

# --------------------------
# MAIN
# --------------------------
def main():
    df = load_and_merge()

    # Core metrics per model (3-way)
    core_groq    = core_metrics_3way(df, "groq_polarity", "gold_polarity")
    core_mistral = core_metrics_3way(df, "mistral_polarity", "gold_polarity")

    # Save summary
    summary = pd.DataFrame([
        {"model":"Groq", **core_groq},
        {"model":"Mistral", **core_mistral},
    ])
    summary.to_csv(os.path.join(OUT_DIR, "summary_metrics_3way.csv"), index=False)

    # Per-class reports
    rpt_g = per_class_report_3way(df, "groq_polarity", "gold_polarity")
    rpt_m = per_class_report_3way(df, "mistral_polarity", "gold_polarity")
    rpt_g["model"] = "Groq"
    rpt_m["model"] = "Mistral"
    per_class_all = pd.concat([rpt_g, rpt_m], ignore_index=True)
    per_class_all.to_csv(os.path.join(OUT_DIR, "per_class_report_3way.csv"), index=False)

    # Plots
    plot_confusion_3way(df, "groq_polarity",   "Human vs Groq (3-way)",    os.path.join(OUT_DIR, "cm_human_groq_3way.png"))
    plot_confusion_3way(df, "mistral_polarity","Human vs Mistral (3-way)", os.path.join(OUT_DIR, "cm_human_mistral_3way.png"))
    plot_grouped_metrics(core_groq, core_mistral, os.path.join(OUT_DIR, "grouped_metrics_3way.png"))
    plot_stacked_outcome(df, os.path.join(OUT_DIR, "stacked_outcome_3way.png"))

    # Console summary
    print("\n=== SUMMARY (3-way polarity) ===")
    print(summary.to_string(index=False))
    print("\nSaved files in:", OUT_DIR)

if __name__ == "__main__":
    main()
