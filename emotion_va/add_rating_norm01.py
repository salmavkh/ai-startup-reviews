#!/usr/bin/env python3
"""
Add and populate rating_norm01 column in review_vad table.

rating_norm01 = rating_original / rating_scale_max
"""

import sqlite3
from pathlib import Path

DB_PATH = Path("../db/reviews.sqlite")


def column_exists(cursor, table, column):
    cursor.execute(f"PRAGMA table_info({table})")
    cols = [row[1] for row in cursor.fetchall()]
    return column in cols


def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    print("Checking for rating_norm01 column in review_vad...")

    # Add column if missing
    if not column_exists(cur, "review_vad", "rating_norm01"):
        print("Column missing — adding rating_norm01 to review_vad...")
        cur.execute("ALTER TABLE review_vad ADD COLUMN rating_norm01 REAL")
        conn.commit()
    else:
        print("Column already exists.")

    # Populate values via JOIN
    print("Populating rating_norm01 in review_vad...")

    cur.execute(
        """
        UPDATE review_vad
        SET rating_norm01 = (
            SELECT rating_original * 1.0 / rating_scale_max
            FROM reviews
            WHERE reviews.review_pk = review_vad.review_pk
              AND rating_original IS NOT NULL
              AND rating_scale_max IS NOT NULL
              AND rating_scale_max > 0
        )
        """
    )
    conn.commit()

    # Count how many rows got filled
    cur.execute("SELECT COUNT(*) FROM review_vad WHERE rating_norm01 IS NOT NULL")
    count = cur.fetchone()[0]

    print(f"rating_norm01 populated for {count} rows in review_vad.")

    conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
