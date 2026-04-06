#!/usr/bin/env python3
"""
analyze_va_labels.py

Diagnostics for weak VA labels stored in `review_vad_dominant_polarity`.

- Loads valence, arousal, matched_tokens, total_tokens, rating_norm01, low_confidence.
- Plots histograms for valence and arousal.
- Computes coverage stats (matched_tokens / total_tokens).
- If ratings are available with variance, prints Pearson corr(valence, rating_norm01).
- Saves a compact JSON summary to `va_label_diagnostics/summary.json`.
"""

import sqlite3
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Resolve paths from this file so the script works from any cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DB_PATH = PROJECT_ROOT / "db" / "reviews.sqlite"
OUT_DIR = SCRIPT_DIR / "va_label_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_TABLE = "review_vad_dominant_polarity"
SHOW_PLOTS = False
SUMMARY_JSON_PATH = OUT_DIR / "summary.json"


def load_data(db_path: Path):
    """
    Load valence, arousal, matched_tokens, total_tokens, rating_norm01,
    low_confidence from review_vad_dominant_polarity.
    Returns (valence, arousal, matched, total, ratings, low_confidence).
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        f"""
        SELECT
            valence,
            arousal,
            matched_tokens,
            total_tokens,
            rating_norm01,
            low_confidence
        FROM {INPUT_TABLE}
        WHERE valence IS NOT NULL
          AND arousal IS NOT NULL
          AND total_tokens IS NOT NULL
          AND total_tokens > 0
        """
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    vals = np.array([row[0] for row in rows], dtype=float)
    aros = np.array([row[1] for row in rows], dtype=float)
    matched = np.array([row[2] for row in rows], dtype=float)
    total = np.array([row[3] for row in rows], dtype=float)
    ratings = np.array([row[4] for row in rows], dtype=float)  # may contain NaN
    low_conf = np.array([row[5] for row in rows], dtype=float)

    return vals, aros, matched, total, ratings, low_conf


def main():
    print("Loading data...")
    valence, arousal, matched, total, ratings, low_conf = load_data(DB_PATH)
    n = len(valence)
    print(f"Loaded {n} reviews with V/A (and ratings if available).")

    if n == 0:
        print("No rows found with non-null V/A and total_tokens > 0. "
              f"Check that {INPUT_TABLE} is populated.")
        return

    # ---------- Histograms for valence and arousal ----------
    plt.figure(figsize=(6, 4))
    plt.hist(valence, bins=50)
    plt.title("Valence Distribution")
    plt.xlabel("Valence")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "valence_hist.png", dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(arousal, bins=50)
    plt.title("Arousal Distribution")
    plt.xlabel("Arousal")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "arousal_hist.png", dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    # ---------- Correlation with rating_norm01 (if usable) ----------
    # Keep only rows where rating_norm01 is not NaN
    valid_mask = ~np.isnan(ratings)
    valence_valid = valence[valid_mask]
    ratings_valid = ratings[valid_mask]
    corr_va_rating = None

    if len(ratings_valid) >= 2:
        std_val = np.std(valence_valid)
        std_rat = np.std(ratings_valid)
        if std_val > 0 and std_rat > 0:
            corr_va_rating = np.corrcoef(valence_valid, ratings_valid)[0, 1]
            print("\n=== Correlation ===")
            print(f"Pearson corr(valence, rating_norm01): {corr_va_rating:.4f}")
        else:
            print("\nRatings or valence have zero variance; correlation would be undefined.")
    else:
        print("\nNot enough non-NaN ratings to compute correlation.")

    # ---------- Coverage diagnostics ----------
    coverage = matched / total

    print("\n=== Coverage stats (matched_tokens / total_tokens) ===")
    print(f"Mean coverage   : {coverage.mean():.4f}")
    print(f"Median coverage : {np.median(coverage):.4f}")
    print(f"Min coverage    : {coverage.min():.4f}")
    print(f"Max coverage    : {coverage.max():.4f}")
    print(f"Low-confidence rows in this set: {int((low_conf > 0).sum())}/{n}")

    thresholds = [0.01, 0.05, 0.10, 0.20]
    print("\nReviews passing coverage thresholds:")
    for thr in thresholds:
        mask = coverage >= thr
        count = int(mask.sum())
        pct = 100.0 * count / n
        print(f"  ≥ {thr:.2f}: {count} reviews ({pct:.1f}%)")

    plt.figure(figsize=(6, 4))
    plt.hist(coverage, bins=50)
    plt.title("Coverage Distribution")
    plt.xlabel("Coverage (matched / total)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "coverage_hist.png", dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    # ---------- Save compact summary ----------
    summary = {
        "input_table": INPUT_TABLE,
        "n_rows": int(n),
        "valence_mean": float(np.mean(valence)),
        "valence_std": float(np.std(valence)),
        "arousal_mean": float(np.mean(arousal)),
        "arousal_std": float(np.std(arousal)),
        "coverage_mean": float(np.mean(coverage)),
        "coverage_median": float(np.median(coverage)),
        "coverage_min": float(np.min(coverage)),
        "coverage_max": float(np.max(coverage)),
        "low_confidence_rows": int((low_conf > 0).sum()),
    }
    if len(ratings_valid) >= 2 and np.std(valence_valid) > 0 and np.std(ratings_valid) > 0:
            summary["pearson_corr_valence_rating_norm01"] = float(corr_va_rating)
    else:
        summary["pearson_corr_valence_rating_norm01"] = None

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary: {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()
