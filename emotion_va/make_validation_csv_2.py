#!/usr/bin/env python3
"""
Export balanced 1% review sample for human emotion validation.

Fixes SQLite "datatype mismatch" by NOT parameterizing LIMIT (SQLite can be picky).
"""

import sqlite3
import math
from pathlib import Path
import pandas as pd

DB_PATH = Path("../db/reviews.sqlite")
OUT_CSV = Path("./emotion_validation_sample.csv")
OUT_XLSX = Path("./emotion_validation_sample.xlsx")
SAMPLE_FRAC = 0.01  # 1%

conn = sqlite3.connect(DB_PATH)

# ---- Get total reviews per cluster ----
cluster_counts = pd.read_sql_query(
    """
    SELECT CAST(s.cluster AS TEXT) AS cluster, COUNT(*) AS n
    FROM reviews r
    JOIN startups s ON r.startup_id = s.startup_id
    GROUP BY CAST(s.cluster AS TEXT)
    ORDER BY CAST(s.cluster AS TEXT)
    """,
    conn,
)

cluster_counts["sample_n"] = (cluster_counts["n"] * SAMPLE_FRAC).apply(math.ceil)

# ---- Sample reviews per cluster ----
sampled_reviews = []

for _, row in cluster_counts.iterrows():
    cluster = row["cluster"]
    n_sample = int(row["sample_n"])

    # IMPORTANT: inline LIMIT as an integer literal (no ?)
    sql = f"""
        SELECT r.review_pk,
               r.content AS review_text,
               CAST(s.cluster AS TEXT) AS cluster
        FROM reviews r
        JOIN startups s ON r.startup_id = s.startup_id
        WHERE CAST(s.cluster AS TEXT) = ?
        ORDER BY RANDOM()
        LIMIT {n_sample}
    """

    df = pd.read_sql_query(sql, conn, params=(cluster,))
    sampled_reviews.append(df)

reviews_df = pd.concat(sampled_reviews, ignore_index=True)

# ---- Fetch applicable emotions only ----
emotions_df = pd.read_sql_query(
    """
    SELECT review_pk,
           taxonomy,
           emotion,
           intensity
    FROM review_emotion_applicability
    WHERE is_applicable = 1
    """,
    conn,
)

conn.close()

# ---- Aggregate emotions per (review_pk, taxonomy) ----
def format_emotions(subdf: pd.DataFrame) -> str:
    subdf = subdf.sort_values("intensity", ascending=False)
    return "\n".join(f"• {r.emotion} ({float(r.intensity):.2f})" for _, r in subdf.iterrows())

agg_emotions = (
    emotions_df
    .groupby(["review_pk", "taxonomy"], as_index=False)
    .apply(lambda g: pd.Series({"applicable_emotions": format_emotions(g)}))
)

# ---- Join: reviews × (review_pk,taxonomy emotion list) ----
final_df = reviews_df.merge(agg_emotions, on="review_pk", how="left")

final_df["applicable_emotions"] = final_df["applicable_emotions"].fillna("(none)")
final_df["human_rating_1to5"] = ""

final_df = final_df[
    ["review_pk", "cluster", "taxonomy", "review_text", "applicable_emotions", "human_rating_1to5"]
].sort_values(["cluster", "review_pk", "taxonomy"])

final_df.to_csv(OUT_CSV, index=False)
final_df.to_excel(OUT_XLSX, index=False)

print(f"Saved {len(final_df)} rows ({final_df['review_pk'].nunique()} unique reviews)")
print(f"- CSV  : {OUT_CSV}")
print(f"- Excel: {OUT_XLSX}")
