#!/usr/bin/env python3
"""
Sample 100 reviews: 25 from each cluster (1–4)
and write minimal columns to sampled_reviews_100.csv:

    review_pk, content, cluster

DB path is fixed: ../../db/reviews.sqlite

Usage:
    python sample_100_reviews.py
"""

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = "../../db/reviews.sqlite"
OUT_CSV = "sampled_reviews_100.csv"
CLUSTERS = [1, 2, 3, 4]
PER_CLUSTER = 25


def sample_cluster(conn, cluster_id):
    query = """
    SELECT
        r.review_pk,
        r.content,
        s.cluster
    FROM reviews r
    JOIN startups s ON r.startup_id = s.startup_id
    WHERE s.cluster = ?
      AND r.content IS NOT NULL
      AND TRIM(r.content) != ''
    ORDER BY RANDOM()
    LIMIT ?;
    """

    return pd.read_sql_query(query, conn, params=[cluster_id, PER_CLUSTER])


def main():
    conn = sqlite3.connect(DB_PATH)
    all_frames = []

    for cl in CLUSTERS:
        print(f"Sampling cluster {cl} ...")
        df = sample_cluster(conn, cl)

        if len(df) < PER_CLUSTER:
            print(f"⚠️ Warning: cluster {cl} only had {len(df)} valid reviews.")

        all_frames.append(df)

    conn.close()

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(OUT_CSV, index=False)

    print(f"\n✅ Done! Wrote {len(combined)} reviews to {OUT_CSV}")


if __name__ == "__main__":
    main()
