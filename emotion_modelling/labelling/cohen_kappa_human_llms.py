#!/usr/bin/env python3
# compute_kappa_all.py
# Prints 3 Cohen's kappa results: 28-class, 3-way polarity, 4-quadrant VA

import argparse
import math
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# ---------- 3-way Polarity Mapping ----------
POSITIVE = {
    "admiration","amusement","approval","caring","desire","excitement",
    "gratitude","joy","love","optimism","pride","relief","curiosity"
}
NEGATIVE = {
    "anger","annoyance","disappointment","disapproval","disgust",
    "embarrassment","fear","grief","remorse","sadness","confusion"
}
NEUTRAL = {"realization","surprise","neutral","nervousness"}

def map_polarity(lbl: str):
    if lbl in POSITIVE: return "pos"
    if lbl in NEGATIVE: return "neg"
    if lbl in NEUTRAL:  return "neu"
    return None

# ---------- 4-Quadrant VA Mapping ----------
PVHA = {  # Positive, High Arousal
    "excitement","joy","love","admiration","amusement","desire",
    "optimism","pride","curiosity","surprise","realization"
}
PVLA = {  # Positive, Low Arousal
    "gratitude","relief","caring","approval"
}
NVHA = {  # Negative, High Arousal
    "anger","fear","nervousness","disgust","embarrassment",
    "annoyance","grief","remorse","confusion","disapproval"
}
NVLA = {  # Negative, Low Arousal
    "sadness","neutral","disappointment"
}

def map_va(lbl: str):
    if lbl in PVHA: return "PVHA"
    if lbl in PVLA: return "PVLA"
    if lbl in NVHA: return "NVHA"
    if lbl in NVLA: return "NVLA"
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human_csv", default="./runs/sampled_reviews_with_labels.csv")
    ap.add_argument("--groq_csv",  default="./runs/groq.csv")
    ap.add_argument("--human_col", default="emotion")
    ap.add_argument("--groq_col",  default="label_groq")
    ap.add_argument("--text_col",  default="Content")
    args = ap.parse_args()

    # Load & basic clean
    human = pd.read_csv(args.human_csv, dtype=str)[[args.text_col, args.human_col]].dropna()
    groq  = pd.read_csv(args.groq_csv,  dtype=str)[[args.text_col, args.groq_col]].dropna()

    for df, col in [(human, args.text_col), (groq, args.text_col)]:
        df[col] = df[col].astype(str).str.strip()

    human[args.human_col] = human[args.human_col].str.strip().str.lower()
    groq[args.groq_col]   = groq[args.groq_col].str.strip().str.lower()

    # Deduplicate by content
    human = human.drop_duplicates(subset=[args.text_col], keep="first")
    groq  = groq.drop_duplicates(subset=[args.text_col], keep="first")

    # Align on content
    df = pd.merge(human, groq, on=args.text_col, how="inner")
    df = df.dropna(subset=[args.human_col, args.groq_col])

    # Drop missing or blank labels
    df = df.dropna(subset=[args.human_col, args.groq_col])
    df = df[~df[args.human_col].str.strip().eq("")]
    df = df[~df[args.groq_col].str.strip().eq("")]

    # Helper to safe-print floats
    def print_value(label: str, value):
        if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
            print(f"{label}=nan")
        else:
            print(f"{label}={value:.6f}")

    # --- 1) 28-class κ ---
    if df.empty:
        print_value("kappa_28", float("nan"))
        print_value("kappa_polarity", float("nan"))
        print_value("kappa_va", float("nan"))
        return

    labels_union_28 = sorted(set(df[args.human_col]) | set(df[args.groq_col]))
    kappa_28 = cohen_kappa_score(df[args.human_col], df[args.groq_col], labels=labels_union_28)
    print_value("kappa_28", kappa_28)

    # --- 2) 3-way polarity κ ---
    pol_df = df.copy()
    pol_df["human_map"] = pol_df[args.human_col].map(map_polarity)
    pol_df["groq_map"]  = pol_df[args.groq_col].map(map_polarity)
    pol_df = pol_df.dropna(subset=["human_map", "groq_map"])

    if pol_df.empty:
        print_value("kappa_polarity", float("nan"))
    else:
        labels_union_pol = sorted(set(pol_df["human_map"]) | set(pol_df["groq_map"]))
        kappa_pol = cohen_kappa_score(pol_df["human_map"], pol_df["groq_map"], labels=labels_union_pol)
        print_value("kappa_polarity", kappa_pol)

    # --- 3) 4-quadrant VA κ ---
    va_df = df.copy()
    va_df["human_map"] = va_df[args.human_col].map(map_va)
    va_df["groq_map"]  = va_df[args.groq_col].map(map_va)
    va_df = va_df.dropna(subset=["human_map", "groq_map"])

    if va_df.empty:
        print_value("kappa_va", float("nan"))
    else:
        labels_union_va = sorted(set(va_df["human_map"]) | set(va_df["groq_map"]))
        kappa_va = cohen_kappa_score(va_df["human_map"], va_df["groq_map"], labels=labels_union_va)
        print_value("kappa_va", kappa_va)

if __name__ == "__main__":
    main()
