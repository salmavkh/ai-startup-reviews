#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Valence–Arousal (4-way) comparison for Groq & Mistral vs human labels.

Quadrants:
- PVHA: Positive Valence, High Arousal
- PVLA: Positive Valence, Low  Arousal
- NVHA: Negative Valence, High Arousal
- NVLA: Negative Valence, Low  Arousal

Inputs:
- ./runs/sampled_reviews_with_labels.csv  (Content, emotion)        # human
- ./runs/groq.csv                         (Content, label_groq)
- ./runs/mistral.csv                      (Content, label_mistral)

Outputs in ./runs/metrics_va/:
- summary_metrics_va.csv
- per_class_report_va.csv
- cm_human_groq_va.png
- cm_human_mistral_va.png
- grouped_metrics_va.png
- stacked_outcome_va.png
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

OUT_DIR = "./runs/metrics_va"
os.makedirs(OUT_DIR, exist_ok=True)

# Full label set (validation)
LABEL_SET = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]
LABEL_SET = [l.strip().lower() for l in LABEL_SET]

# ---- Valence–Arousal Quadrant Mapping From Lexicon (Saif M. Mohamed) ----
PVHA = {  # Positive & high arousal (approach/activation)
    "excitement","joy","love","admiration","amusement","desire","optimism","pride",
    "curiosity","surprise", "realization"   
}
PVLA = {  # Positive & low arousal (calm/soothing)
    "gratitude","relief","caring","approval"
}
NVHA = {  # Negative & high arousal (threat/activation)
    "anger","fear","nervousness","disgust","embarrassment","annoyance","grief",
    "remorse","confusion","disapproval"
}
NVLA = {  # Negative & low arousal (deactivation)
    "sadness","neutral","disappointment"
}


FINE_TO_QUAD = {lbl: "PVHA" for lbl in PVHA}
FINE_TO_QUAD.update({lbl: "PVLA" for lbl in PVLA})
FINE_TO_QUAD.update({lbl: "NVHA" for lbl in NVHA})
FINE_TO_QUAD.update({lbl: "NVLA" for lbl in NVLA})

QUAD_ORDER = ["PVHA","PVLA","NVHA","NVLA"]  # fixed order for metrics/plots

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
    if s == "" or s in {"none","nan"}:
        return None
    if s not in LABEL_SET:
        return None
    return s

def to_quad(lbl):
    """Map fine-grained emotion to VA quadrant; None if blank or unmapped."""
    if lbl is None:
        return None
    return FINE_TO_QUAD.get(lbl)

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

    for df in (df_h, df_g, df_m):
        df["Content"] = df["Content"].astype(str)

    df_h["emotion"]        = df_h["emotion"].apply(normalize_label)
    df_g["label_groq"]     = df_g["label_groq"].apply(normalize_label)
    df_m["label_mistral"]  = df_m["label_mistral"].apply(normalize_label)

    merged = df_h.merge(df_g, on="Content", how="inner").merge(df_m, on="Content", how="inner")
    merged = merged[merged["emotion"].notna()].copy()

    # Map to quadrants
    merged["gold_quad"]    = merged["emotion"].apply(to_quad)
    merged["groq_quad"]    = merged["label_groq"].apply(to_quad)
    merged["mistral_quad"] = merged["label_mistral"].apply(to_quad)

    # Drop rows where human quadrant is None (shouldn't happen with given mapping)
    merged = merged[merged["gold_quad"].notna()].copy()
    return merged

def core_metrics_va(df, pred_col, gold_col="gold_quad"):
    y_true = df[gold_col].tolist()
    y_pred = df[pred_col].tolist()
    n      = len(y_true)

    blanks = pd.Series(y_pred).isna().sum()
    blank_rate = blanks / n if n else 0.0

    correct = int(sum((pd.Series(y_pred) == pd.Series(y_true)).fillna(False)))
    acc_strict = correct / n if n else 0.0

    if n - blanks > 0:
        mask = pd.Series(y_pred).notna()
        y_true_nb = list(pd.Series(y_true)[mask])
        y_pred_nb = list(pd.Series(y_pred)[mask])
        acc_cond  = (pd.Series(y_true_nb) == pd.Series(y_pred_nb)).mean()
        f1_macro  = f1_score(y_true_nb, y_pred_nb, average="macro", labels=QUAD_ORDER, zero_division=0)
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

def per_class_report_va(df, pred_col, gold_col="gold_quad"):
    mask = df[pred_col].notna()
    if mask.sum() == 0:
        return pd.DataFrame(columns=["class","support","precision","recall","f1"])
    y_true = df.loc[mask, gold_col]
    y_pred = df.loc[mask, pred_col]
    rpt = classification_report(y_true, y_pred, labels=QUAD_ORDER, output_dict=True, zero_division=0)
    rows = []
    for cls in QUAD_ORDER:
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

def plot_confusion_va(df, pred_col, title, out_path):
    sub = df[df[pred_col].notna()]
    if sub.empty:
        fig, ax = plt.subplots(figsize=(4.8,4.2))
        ax.axis("off")
        ax.set_title(title + " (no predictions)")
        fig.savefig(out_path, dpi=220); plt.close(fig); return

    cm = confusion_matrix(sub["gold_quad"], sub[pred_col], labels=QUAD_ORDER)
    with np.errstate(all='ignore'):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm, nan=0.0)

    fig, ax = plt.subplots(figsize=(6.2,5.2))
    im = ax.imshow(cm_norm, aspect='auto')
    ax.set_title(title + " — Confusion (row-normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Human (True)")
    ax.set_xticks(np.arange(len(QUAD_ORDER)))
    ax.set_yticks(np.arange(len(QUAD_ORDER)))
    ax.set_xticklabels(QUAD_ORDER)
    ax.set_yticklabels(QUAD_ORDER)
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

    to_pct = [0,1,2]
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
    ax.set_title("Valence–Arousal (4-way): Metrics by Model")
    ax.set_ylabel("Percent / Score")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_stacked_outcome(df, out_path):
    def breakdown(pred_col):
        n = len(df)
        blanks = df[pred_col].isna().sum()
        correct = ((df[pred_col] == df["gold_quad"]) & df[pred_col].notna()).sum()
        incorrect = n - blanks - correct
        return correct/n*100, incorrect/n*100, blanks/n*100

    c_g, i_g, b_g = breakdown("groq_quad")
    c_m, i_m, b_m = breakdown("mistral_quad")

    models = ["Groq","Mistral"]
    fig, ax = plt.subplots(figsize=(7,4.5))
    x = np.arange(2)
    ax.bar(x, [c_g, c_m], label="Correct")
    ax.bar(x, [i_g, i_m], bottom=[c_g, c_m], label="Incorrect")
    ax.bar(x, [b_g, b_m], bottom=[c_g+i_g, c_m+i_m], label="Blank")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Percent of all samples")
    ax.set_title("Outcome Breakdown (4-way)")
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

    # Core metrics per model (4-way VA)
    core_groq    = core_metrics_va(df, "groq_quad", "gold_quad")
    core_mistral = core_metrics_va(df, "mistral_quad", "gold_quad")

    # Save summary
    summary = pd.DataFrame([
        {"model":"Groq", **core_groq},
        {"model":"Mistral", **core_mistral},
    ])
    summary.to_csv(os.path.join(OUT_DIR, "summary_metrics_va.csv"), index=False)

    # Per-class reports
    rpt_g = per_class_report_va(df, "groq_quad", "gold_quad")
    rpt_m = per_class_report_va(df, "mistral_quad", "gold_quad")
    rpt_g["model"] = "Groq"
    rpt_m["model"] = "Mistral"
    per_class_all = pd.concat([rpt_g, rpt_m], ignore_index=True)
    per_class_all.to_csv(os.path.join(OUT_DIR, "per_class_report_va.csv"), index=False)

    # Plots
    plot_confusion_va(df, "groq_quad",    "Human vs Groq (VA 4-way)",    os.path.join(OUT_DIR, "cm_human_groq_va.png"))
    plot_confusion_va(df, "mistral_quad", "Human vs Mistral (VA 4-way)", os.path.join(OUT_DIR, "cm_human_mistral_va.png"))
    plot_grouped_metrics(core_groq, core_mistral, os.path.join(OUT_DIR, "grouped_metrics_va.png"))
    plot_stacked_outcome(df, os.path.join(OUT_DIR, "stacked_outcome_va.png"))

    # Console summary
    print("\n=== SUMMARY (Valence–Arousal 4-way) ===")
    print(summary.to_string(index=False))
    print("\nSaved files in:", OUT_DIR)

if __name__ == "__main__":
    main()
