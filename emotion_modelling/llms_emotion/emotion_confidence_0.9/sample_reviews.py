#!/usr/bin/env python3
"""
Sample up to 20 high-confidence reviews per emotion (top1_conf >= 0.9)
from emotions_distilbert_ta4 + reviews and write two CSVs:

  - ./sampled_6x20_with_scores.csv   (for analysis / "ground truth")
  - ./sampled_6x20_text_only.csv     (for LLM labelling input)

Emotions used:
  sadness, joy, love, anger, fear, surprise
"""

import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = "../../../db/reviews.sqlite"
OUT_WITH_SCORES = "./sampled_6x20_with_scores.csv"
OUT_TEXT_ONLY   = "./sampled_6x20_text_only.csv"

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
MIN_CONF = 0.9
N_PER_EMO = 20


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
          AND e.top1_conf >= ?
        ORDER BY RANDOM()
        LIMIT ?
        """
        df_emo = pd.read_sql_query(
            query,
            conn,
            params=[emo, MIN_CONF, N_PER_EMO],
        )
        print(f"{emo}: sampled {len(df_emo)} rows (top1_conf >= {MIN_CONF})")
        all_dfs.append(df_emo)

    conn.close()

    if not all_dfs:
        raise SystemExit("No rows sampled for any emotion.")

    df_all = pd.concat(all_dfs, ignore_index=True)

    # Optional: shuffle overall order
    df_all = df_all.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"\nTotal sampled rows: {len(df_all)}")

    # --- CSV A: with scores / metadata ---
    df_all.to_csv(OUT_WITH_SCORES, index=False)
    print(f"Saved with scores to: {OUT_WITH_SCORES}")

    # --- CSV B: text-only for LLM input ---
    # (cluster not needed here; keep just review_pk + content)
    df_text = df_all[["review_pk", "content"]].copy()
    df_text.to_csv(OUT_TEXT_ONLY, index=False)
    print(f"Saved text-only CSV to: {OUT_TEXT_ONLY}")


if __name__ == "__main__":
    main()
