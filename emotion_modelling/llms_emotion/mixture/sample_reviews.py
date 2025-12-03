#!/usr/bin/env python3
"""
Sample up to 20 mixed-emotion reviews per primary emotion (top1_label)
from emotions_distilbert_ta4 + reviews.

Mixture rule:
  - top1_label != top2_label
  - top1_conf >= 0.4
  - top2_conf >= 0.3
  - top1_conf + top2_conf >= 0.7

Outputs:
  - ./sampled_6x20_mixed_with_scores.csv
  - ./sampled_6x20_mixed_text_only.csv
"""

import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = "../../../db/reviews.sqlite"

OUT_WITH_SCORES = "./sampled_6x20_mixed_with_scores.csv"
OUT_TEXT_ONLY   = "./sampled_6x20_mixed_text_only.csv"

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
N_PER_EMO = 20

# mixture thresholds
MIN_TOP1 = 0.4
MIN_TOP2 = 0.3
MIN_SUM  = 0.7


def main():
    conn = sqlite3.connect(DB_PATH)

    all_dfs = []
    for emo in EMOTIONS:
        query = f"""
        SELECT
            e.review_pk,
            e.cluster,
            r.content,
            e.top1_label,
            e.top1_conf,
            e.top2_label,
            e.top2_conf,
            e.p_sadness,
            e.p_joy,
            e.p_love,
            e.p_anger,
            e.p_fear,
            e.p_surprise
        FROM emotions_distilbert_ta4 AS e
        JOIN reviews AS r
          ON e.review_pk = r.review_pk
        WHERE e.top1_label = ?
          AND e.top2_label IS NOT NULL
          AND e.top1_label != e.top2_label
          AND e.top1_conf >= ?
          AND e.top2_conf >= ?
          AND (e.top1_conf + e.top2_conf) >= ?
        ORDER BY RANDOM()
        LIMIT ?
        """
        df_emo = pd.read_sql_query(
            query,
            conn,
            params=[emo, MIN_TOP1, MIN_TOP2, MIN_SUM, N_PER_EMO],
        )
        print(f"{emo}: sampled {len(df_emo)} mixed rows")
        all_dfs.append(df_emo)

    conn.close()

    if not all_dfs:
        raise SystemExit("No rows sampled for any emotion.")

    df_all = pd.concat(all_dfs, ignore_index=True)

    # Optional: shuffle final set
    df_all = df_all.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"\nTotal sampled mixed rows: {len(df_all)}")

    # CSV A: with scores / metadata
    df_all.to_csv(OUT_WITH_SCORES, index=False)
    print(f"Saved mixed with scores to: {OUT_WITH_SCORES}")

    # CSV B: text-only for LLM
    df_text = df_all[["review_pk", "content"]].copy()
    df_text.to_csv(OUT_TEXT_ONLY, index=False)
    print(f"Saved mixed text-only CSV to: {OUT_TEXT_ONLY}")


if __name__ == "__main__":
    main()
