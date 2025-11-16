#!/usr/bin/env python3
"""
Sample 100 reviews from the SQLite DB: 25 per cluster (1–4).
Writes a clean CSV with headers and no blank rows.

Usage:
    python sample_reviews.py ../../db/reviews.sqlite sampled_reviews_100.csv
"""

import argparse
import sqlite3
from pathlib import Path
import pandas as pd


def sample_reviews(
    db_path: str,
    out_csv: str,
    clusters=(1, 2, 3, 4),
    per_cluster: int = 25,
    language: str | None = "en",
):
    conn = sqlite3.connect(db_path)
    all_frames = []

    for cl in clusters:
        lang_clause = "AND r.language = ?" if language else ""
        params = [cl]
        if language:
            params.append(language)
        params.append(per_cluster)

        query = f"""
        SELECT
            r.review_pk,
            r.review_id,
            r.startup_id,
            s.cluster,
            r.platform_id,
            r.rating_original,
            r.rating_scale_max,
            r.rating_norm01,
            r.language,
            r.content
        FROM reviews AS r
        JOIN startups AS s
          ON r.startup_id = s.startup_id
        WHERE s.cluster = ?
          AND r.content IS NOT NULL
          AND TRIM(r.content) != ''
          {lang_clause}
        ORDER BY RANDOM()
        LIMIT ?;
        """

        df = pd.read_sql_query(query, conn, params=params)

        if df.shape[0] < per_cluster:
            print(
                f"⚠️ Warning: Cluster {cl} only has {df.shape[0]} usable reviews "
                f"(requested {per_cluster})."
            )

        all_frames.append(df)

    conn.close()

    sampled = pd.concat(all_frames, ignore_index=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(out_csv, index=False)

    print(f"✅ Wrote {len(sampled)} reviews to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db_path", help="Path to SQLite DB, e.g. ../../db/reviews.sqlite")
    parser.add_argument("out_csv", help="Output CSV path")
    parser.add_argument(
        "--clusters",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        help="Cluster IDs to sample from (default: 1 2 3 4)",
    )
    parser.add_argument(
        "--per-cluster",
        type=int,
        default=25,
        help="Number of reviews per cluster (default: 25)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Filter by language (default: en, set '' to disable)",
    )

    args = parser.parse_args()
    lang = args.language if args.language.strip() else None

    sample_reviews(
        db_path=args.db_path,
        out_csv=args.out_csv,
        clusters=args.clusters,
        per_cluster=args.per_cluster,
        language=lang,
    )
