import sqlite3
import csv
from pathlib import Path

DB_PATH = "db/reviews.sqlite"
CSV_PATH = "data/startups_updated.csv"

def normalize_site(site: str) -> str:
    """Normalize website for comparison (lowercase, remove scheme, www, and trailing slash)."""
    if not site or not isinstance(site, str):
        return ""
    s = site.strip().lower()
    for prefix in ("https://", "http://"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if s.startswith("www."):
        s = s[4:]
    s = s.rstrip("/")
    return s

def ensure_table_and_column(conn) -> str:
    """Find startup/startups table and ensure 'cluster' column exists."""
    cur = conn.cursor()
    table = None
    for name in ("startup", "startups"):
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (name,))
        if cur.fetchone():
            table = name
            break
    if not table:
        raise RuntimeError("❌ Could not find table 'startup' or 'startups' in database")

    cur.execute(f"PRAGMA table_info({table});")
    cols = [r[1].lower() for r in cur.fetchall()]
    if "cluster" not in cols:
        print("ℹ️ Adding 'cluster' column...")
        cur.execute(f"ALTER TABLE {table} ADD COLUMN cluster TEXT;")
        conn.commit()

    return table

def main():
    if not Path(DB_PATH).exists():
        raise FileNotFoundError(f"{DB_PATH} not found")
    if not Path(CSV_PATH).exists():
        raise FileNotFoundError(f"{CSV_PATH} not found")

    conn = sqlite3.connect(DB_PATH)
    table = ensure_table_and_column(conn)
    cur = conn.cursor()

    updated, not_found = 0, 0

    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or row.get("startup name") or "").strip()
            website = normalize_site(row.get("website"))
            cluster = str(row.get("cluster") or "").strip()

            if not cluster:
                continue

            # Try to match first by both, then fallback to one
            matched = False
            if name and website:
                cur.execute(
                    f"UPDATE {table} SET cluster = ? "
                    "WHERE LOWER(TRIM(name)) = ? OR LOWER(TRIM(website)) LIKE ?;",
                    (cluster, name.lower(), f"%{website}%")
                )
                matched = cur.rowcount > 0
            if not matched and name:
                cur.execute(
                    f"UPDATE {table} SET cluster = ? WHERE LOWER(TRIM(name)) = ?;",
                    (cluster, name.lower())
                )
                matched = cur.rowcount > 0
            if not matched and website:
                cur.execute(
                    f"UPDATE {table} SET cluster = ? WHERE LOWER(TRIM(website)) LIKE ?;",
                    (cluster, f"%{website}%")
                )
                matched = cur.rowcount > 0

            if matched:
                updated += 1
            else:
                not_found += 1

    conn.commit()
    conn.close()

    print("✅ Update complete")
    print(f"Updated rows: {updated}")
    print(f"Not matched:  {not_found}")

if __name__ == "__main__":
    main()
