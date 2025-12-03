#!/usr/bin/env python3

import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = "../../db/reviews.sqlite"
INPUT_CSV = "./sampled_reviews_100.csv"
OUTPUT_CSV = "./sampled_reviews_100_6_emotions.csv"

def main():
    # 1. Load sampled reviews
    df = pd.read_csv(INPUT_CSV)
    if "review_pk" not in df.columns:
        raise ValueError("INPUT_CSV must have a 'review_pk' column")

    review_pks = df["review_pk"].dropna().unique().tolist()
    if not review_pks:
        raise ValueError("No review_pk values found in input CSV")

    # 2. Connect to DB and fetch emotion rows for these review_pks
    conn = sqlite3.connect(DB_PATH)

    placeholders = ",".join("?" * len(review_pks))
    query = f"""
        SELECT
            review_pk,
            top1_label,
            top1_conf,
            top2_label,
            top2_conf,
            p_sadness,
            p_joy,
            p_love,
            p_anger,
            p_fear,
            p_surprise
        FROM emotions_distilbert_ta4
        WHERE review_pk IN ({placeholders})
    """

    df_emotions = pd.read_sql_query(query, conn, params=review_pks)
    conn.close()

    # 3. Merge on review_pk (left join to keep all sampled reviews)
    merged = df.merge(df_emotions, on="review_pk", how="left")

    # 4. Save to new CSV
    merged.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Rows: {len(merged)} (input {len(df)})")

if __name__ == "__main__":
    main()
