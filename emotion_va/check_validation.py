#!/usr/bin/env python3
"""
Check how many review_pk in the validation CSV
do NOT pass low_confidence = 0.
"""

import sqlite3
import pandas as pd
from pathlib import Path

# ---- CONFIG ----
DB_PATH = Path("../db/reviews.sqlite")
CSV_PATH = Path("./emotion_validation_sample.csv")  # change if needed
# ----------------

# Load CSV
df = pd.read_csv(CSV_PATH)
review_pks = sorted(df["review_pk"].unique().tolist())

conn = sqlite3.connect(DB_PATH)

# Fetch low_confidence flags for those review_pks
placeholders = ",".join(["?"] * len(review_pks))
query = f"""
    SELECT review_pk, low_confidence
    FROM review_vad_dominant_polarity
    WHERE review_pk IN ({placeholders})
"""

vad_df = pd.read_sql_query(query, conn, params=review_pks)
conn.close()

# Merge back to see failures
merged = pd.DataFrame({"review_pk": review_pks}).merge(
    vad_df, on="review_pk", how="left"
)

# Reviews that fail the filter
failed = merged[merged["low_confidence"] != 0]

print("=== Validation CSV confidence check ===")
print(f"Total unique review_pk in CSV : {len(review_pks)}")
print(f"Reviews failing low_confidence=0 : {len(failed)}")

if len(failed) > 0:
    print("\nExample failing review_pk (up to 10):")
    print(failed["review_pk"].head(10).tolist())
else:
    print("\nAll reviews pass low_confidence=0 ✅")
