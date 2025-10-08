# Uses Apple iTunes RSS (JSON) endpoint to fetch recent App Store reviews by app ID.

import csv, json, requests
from typing import Optional
from config import CSV_PATH, AS_NAME, RATING_SCALE_MAX, DEFAULT_LIMIT, PREFER_COUNTRY, FALLBACK_COUNTRY
from common_db import get_conn, init_db, upsert_platform, upsert_startup, upsert_platform_identifier, upsert_review, is_english

def fetch_app_store_reviews(app_id: str, startup_name: str, website: Optional[str], country: str, limit: int):
    url = f"https://itunes.apple.com/{country}/rss/customerreviews/id={app_id}/sortBy=mostRecent/json"
    resp = requests.get(url, timeout=30)
    if resp.status_code != 200:
        return 0
    data = resp.json()

    entries = data.get("feed", {}).get("entry", [])
    if entries and isinstance(entries, list) and "im:name" in entries[0]:
        entries = entries[1:]

    entries = entries[:limit] if limit else entries

    conn = get_conn()
    init_db(conn)
    platform_id = upsert_platform(conn, AS_NAME)
    startup_id = upsert_startup(conn, startup_name, website=website)
    upsert_platform_identifier(conn, startup_id, platform_id, external_id=app_id)

    inserted = 0
    for e in entries:
        platform_review_id = (e.get("id", {}) or {}).get("label")
        title = (e.get("title", {}) or {}).get("label")
        content = (e.get("content", {}) or {}).get("label")

        if not is_english(f"{title or ''} {content}"):
            continue

        rating_str = (e.get("im:rating", {}) or {}).get("label")
        rating = float(rating_str) if rating_str else None
        review_date = (e.get("updated", {}) or {}).get("label")
        author = ((e.get("author", {}) or {}).get("name", {}) or {}).get("label")

        review_dict = {
            "review_id": f"as_{platform_review_id or ''}",
            "startup_id": startup_id,
            "platform_id": platform_id,
            "platform_review_id": platform_review_id,
            "title": title,
            "content": content,
            "rating_original": rating,
            "rating_scale_max": RATING_SCALE_MAX,
            "review_date": review_date,
            "language": None,
            "country_code": country.upper(),
            "app_version": None,
            "reviewer_name": author,
            "reviewer_role": None,
            "review_url": None,
            "raw_json": json.dumps(e, ensure_ascii=False)
        }
        if platform_review_id:
            upsert_review(conn, review_dict)
            inserted += 1

    conn.close()
    return inserted

def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            app_id = (row.get("ios_store") or "").strip()
            if not app_id:
                continue
            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None

            # Try CA first, fallback US
            n = fetch_app_store_reviews(app_id, name, website, PREFER_COUNTRY.lower(), DEFAULT_LIMIT)
            if n == 0 and FALLBACK_COUNTRY and FALLBACK_COUNTRY.upper() != PREFER_COUNTRY.upper():
                fetch_app_store_reviews(app_id, name, website, FALLBACK_COUNTRY.lower(), DEFAULT_LIMIT)

if __name__ == "__main__":
    main()
