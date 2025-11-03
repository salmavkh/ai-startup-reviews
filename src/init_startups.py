# init_startups.py
# Inserts startup rows (name, website, country, cluster) into the DB.
# Robust to header casing/whitespace.

import csv
from typing import Optional
from config import CSV_PATH
from common_db import get_conn, init_db, upsert_startup

def normalize_name(s: str) -> str:
    return " ".join((s or "").strip().split())

def get_col(row: dict, wanted: str) -> Optional[str]:
    """Fetch a column ignoring case and surrounding spaces in the header."""
    wanted_norm = wanted.strip().lower()
    for k, v in row.items():
        if (k or "").strip().lower() == wanted_norm:
            return v
    return None

def parse_cluster(val: Optional[str]) -> Optional[int]:
    """Parse cluster to int 1..4; return None if invalid/empty."""
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        n = int(float(s))  # handle "1", "1.0"
    except ValueError:
        return None
    return n if 1 <= n <= 4 else None

def main():
    conn = get_conn()
    init_db(conn)

    inserted = 0
    missing_cluster = 0

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = normalize_name(get_col(row, "name"))
            if not name:
                continue

            website = (get_col(row, "website") or "").strip() or None
            country = (get_col(row, "country") or "").strip() or None
            cluster = parse_cluster(get_col(row, "cluster"))

            sid = upsert_startup(conn, name, website=website, country=country, cluster=cluster)
            inserted += 1

            if cluster is None:
                missing_cluster += 1
                print(f"⚠️ {inserted:>4}: {name} (ID={sid}) — cluster missing/invalid; left unchanged")
            else:
                print(f"✅ {inserted:>4}: {name} (ID={sid}) — cluster={cluster}, website={website or '-'}, country={country or '-'}")

    conn.close()
    print(f"\nDone. Processed {inserted} startups. {missing_cluster} without a valid cluster.")

if __name__ == "__main__":
    main()
