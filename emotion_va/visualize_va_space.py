#!/usr/bin/env python3
"""
pip install matplotlib

Visualize all review valence–arousal points in 2D space.

Loads values from:
- ../db/reviews.sqlite
- table review_vad(review_pk, valence, arousal)

Creates:
- A scatter plot of all points (valence vs arousal)
- Saves plot to ./va_plots/va_scatter.png
- Also displays the plot using plt.show()
"""

import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt
import os

DB_PATH = Path("../db/reviews.sqlite")
SAVE_DIR = Path("./va_plots")
SAVE_DIR.mkdir(parents=True, exist_ok=True)  # create folder if needed


def load_va(db_path: Path):
    """Return (valence_list, arousal_list) from review_vad table."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
        SELECT valence, arousal
        FROM review_vad_segmented
        WHERE valence IS NOT NULL AND arousal IS NOT NULL
    """)

    vals = []
    aros = []

    for v, a in cur.fetchall():
        vals.append(float(v))
        aros.append(float(a))

    conn.close()
    return vals, aros


def main():
    print("Loading V/A data...")
    valence, arousal = load_va(DB_PATH)
    print(f"Loaded {len(valence)} data points.")

    # --- Plot ---
    plt.figure(figsize=(8, 8))
    plt.scatter(valence, arousal, s=12, alpha=0.6)

    plt.title("Valence–Arousal Space for All Reviews")
    plt.xlabel("Valence")
    plt.ylabel("Arousal")

    # Axis limits assuming your lexicon range [-1, 1]
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)

    plt.grid(True, linestyle="--", alpha=0.3)

    # Save
    save_path = SAVE_DIR / "va_scatter.png"
    plt.savefig(save_path, dpi=300)
    print(f"Saved plot to: {save_path}")

    # Show
    plt.show()


if __name__ == "__main__":
    main()
