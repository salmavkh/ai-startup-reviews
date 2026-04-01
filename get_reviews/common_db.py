import os, sqlite3, json
from typing import Optional, Dict, Any, Iterable
from config import DB_PATH, RATING_SCALE_MAX, ENGLISH_ONLY, ENABLE_LANGDETECT, ENGLISH_DETECT_MIN_PROB

SCHEMA_PATH = "db/init_db.sql"

def get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    first_time = not os.path.exists(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    if first_time:
        init_db(conn)
    return conn

def init_db(conn: sqlite3.Connection):
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        conn.executescript(f.read())
    conn.commit()
    seed_platforms(conn)

def seed_platforms(conn: sqlite3.Connection):
    # Ensure platform rows exist
    from config import GP_NAME, AS_NAME, G2_NAME, TP_NAME
    for name in (GP_NAME, AS_NAME, G2_NAME, TP_NAME):
        upsert_platform(conn, name)

def upsert_platform(conn: sqlite3.Connection, name: str) -> int:
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO platforms(name) VALUES(?)", (name,))
    conn.commit()
    cur.execute("SELECT platform_id FROM platforms WHERE name=?", (name,))
    row = cur.fetchone()
    return row[0] if row else None

def upsert_startup(conn: sqlite3.Connection, name: str, website: Optional[str] = None,
                   country: Optional[str] = None, cluster: Optional[int] = None) -> int:
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO startups(name, website, country, cluster)
        VALUES(?, ?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
          website=COALESCE(excluded.website, startups.website),
          country=COALESCE(excluded.country, startups.country),
          cluster=COALESCE(excluded.cluster, startups.cluster)
    """, (name, website, country, cluster))
    conn.commit()
    cur.execute("SELECT startup_id FROM startups WHERE name=?", (name,))
    return cur.fetchone()[0]

def upsert_platform_identifier(conn: sqlite3.Connection, startup_id: int, platform_id: int,
                               external_id: str, url: Optional[str] = None):
    cur = conn.cursor()
    cur.execute("""
      INSERT INTO platform_identifiers(startup_id, platform_id, external_id, url)
      VALUES(?, ?, ?, ?)
      ON CONFLICT(startup_id, platform_id) DO UPDATE SET
        external_id=excluded.external_id,
        url=COALESCE(excluded.url, platform_identifiers.url)
    """, (startup_id, platform_id, external_id, url))
    conn.commit()

def upsert_review(conn: sqlite3.Connection, review: Dict[str, Any]):
    cur = conn.cursor()
    cur.execute("""
      INSERT INTO reviews(
        review_id, startup_id, platform_id, platform_review_id, title, content,
        rating_original, rating_scale_max, review_date, language,
        country_code, app_version, reviewer_name, reviewer_role, review_url, raw_json
      ) VALUES (
        :review_id, :startup_id, :platform_id, :platform_review_id, :title, :content,
        :rating_original, :rating_scale_max, :review_date, :language,
        :country_code, :app_version, :reviewer_name, :reviewer_role, :review_url, :raw_json
      )
      ON CONFLICT(review_id) DO UPDATE SET
        title=excluded.title,
        content=excluded.content,
        rating_original=excluded.rating_original,
        rating_scale_max=excluded.rating_scale_max,
        review_date=excluded.review_date,
        language=excluded.language,
        country_code=excluded.country_code,
        app_version=excluded.app_version,
        reviewer_name=excluded.reviewer_name,
        reviewer_role=excluded.reviewer_role,
        review_url=excluded.review_url,
        raw_json=excluded.raw_json
    """, review)
    conn.commit()

def is_english(text: Optional[str]) -> bool:
    """
    Returns True if we should accept the text under the current English-only policy.
    If ENABLE_LANGDETECT is True, uses langdetect; otherwise simple heuristic.
    """
    if not ENGLISH_ONLY:
        return True
    if not text:
        return True  # allow empty titles, etc.

    if ENABLE_LANGDETECT:
        try:
            from langdetect import detect_langs
            probs = detect_langs(text)
            # accept if any english prob >= threshold
            return any(p.lang == "en" and p.prob >= ENGLISH_DETECT_MIN_PROB for p in probs)
        except Exception:
            # fall back to heuristic on failure
            pass

    # lightweight heuristic: mostly ASCII + some common English tokens
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(1, len(text))
    if ascii_ratio < 0.9:
        return False
    lower = text.lower()
    en_tokens = (" the ", " and ", " to ", " for ", " of ", " in ", " with ", " is ", " it ")
    return any(tok in lower for tok in en_tokens)