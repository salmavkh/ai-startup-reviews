# Uses google-play-scraper to fetch recent Google Play reviews by package name.

from google_play_scraper import reviews, Sort
import csv, json
from typing import Optional
from config import CSV_PATH, LANG, PREFER_COUNTRY, FALLBACK_COUNTRY, DEFAULT_LIMIT, GP_NAME, RATING_SCALE_MAX
from common_db import get_conn, init_db, upsert_platform, upsert_startup, upsert_platform_identifier, upsert_review, is_english

def fetch_google_play_reviews(package_name: str, startup_name: str, website: Optional[str], lang: str, country: str, count: int):
    result, _ = reviews(
        package_name,
        lang=lang,
        country=country,
        sort=Sort.NEWEST,
        count=count
    )
    conn = get_conn()
    init_db(conn)
    platform_id = upsert_platform(conn, GP_NAME)
    startup_id = upsert_startup(conn, startup_name, website=website)
    upsert_platform_identifier(conn, startup_id, platform_id, external_id=package_name)

    inserted = 0
    for r in result:
        platform_review_id = r.get("reviewId")
        rating = r.get("score")
        content = r.get("content")
        title = r.get("title") or None
        
        # english-only filter
        if not is_english(f"{title or ''} {content}"):
            continue

        dt = r.get("at")
        review_date = dt.isoformat() if dt else None
        user_name = r.get("userName")
        app_version = r.get("reviewCreatedVersion")

        review_dict = {
            "review_id": f"gp_{platform_review_id or ''}",
            "startup_id": startup_id,
            "platform_id": platform_id,
            "platform_review_id": platform_review_id,
            "title": title,
            "content": content,
            "rating_original": rating,
            "rating_scale_max": RATING_SCALE_MAX,
            "review_date": review_date,
            "language": lang,
            "country_code": country.upper(),
            "app_version": app_version,
            "reviewer_name": user_name,
            "reviewer_role": None,
            "review_url": None,
            "raw_json": json.dumps(r, default=str, ensure_ascii=False)
        }
        if platform_review_id:
            upsert_review(conn, review_dict)
            inserted += 1

    conn.close()
    return inserted

def main():
    # CSV columns: name,website,country,cluster,google_play_store,ios_store,g2,trustpilot
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pkg = (row.get("google_play_store") or "").strip()
            if not pkg:
                continue
            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None

            # Try CA first, fallback US if nothing inserted
            n = fetch_google_play_reviews(pkg, name, website, LANG, PREFER_COUNTRY.lower(), DEFAULT_LIMIT)
            if n == 0 and FALLBACK_COUNTRY and FALLBACK_COUNTRY.upper() != PREFER_COUNTRY.upper():
                fetch_google_play_reviews(pkg, name, website, LANG, FALLBACK_COUNTRY.lower(), DEFAULT_LIMIT)

if __name__ == "__main__":
    main()
