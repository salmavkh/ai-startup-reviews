# Uses the Apify API (apify-client) to fetch G2 reviews by product slug.
# Reference: https://github.com/balmasi/g2_reviews_llm_topic_modeling/tree/main

import os, csv, json
from typing import Dict, Any
from apify_client import ApifyClient
from dotenv import load_dotenv
from config import CSV_PATH, G2_NAME, DEFAULT_LIMIT, APIFY_ACTOR_ID, RATING_SCALE_MAX
from common_db import get_conn, init_db, upsert_platform, upsert_startup, upsert_platform_identifier, upsert_review, is_english

def ensure_token() -> str:
    load_dotenv()
    token = os.getenv("APIFY_API_TOKEN")
    if not token:
        raise SystemExit("Missing APIFY_API_TOKEN. Create a .env file with APIFY_API_TOKEN=...")
    return token

def map_item_to_review(it: Dict[str, Any], startup_id: int, platform_id: int) -> Dict[str, Any]:
    answers = it.get("answers")
    title = (answers[0] if isinstance(answers, list) and answers else "") or (it.get("headline") or "")
    content = "\n\n".join([a or "" for a in answers[:4]]) if isinstance(answers, list) else (it.get("content") or it.get("text") or "")
    
    if not is_english(f"{title or ''} {content}"):
        return None

    rating = it.get("score")
    try:
        rating_f = float(rating) if rating is not None else None
    except Exception:
        rating_f = None

    review_date = (
        (it.get("date") or {}).get("published")
        or (it.get("date") or {}).get("submitted")
        or (it.get("date") or {}).get("updated")
        or it.get("createdAt")
        or it.get("submissionTime")
        or it.get("date")
    )

    reviewer_name = it.get("name") or it.get("author") or ""
    reviewer_role = it.get("role") or ""
    country = (it.get("location") or {}).get("country")

    platform_review_id = str(it.get("id") or "")
    product_slug = it.get("product_slug") or ""
    review_url = f"https://www.g2.com/products/{product_slug}/reviews" if product_slug else None

    return {
        "review_id": platform_review_id or f"g2_{startup_id}_{reviewer_name}_{review_date}",
        "startup_id": startup_id,
        "platform_id": platform_id,
        "platform_review_id": platform_review_id or None,
        "title": title,
        "content": content,
        "rating_original": rating_f,
        "rating_scale_max": RATING_SCALE_MAX,
        "review_date": review_date,
        "language": None,
        "country_code": country,
        "app_version": None,
        "reviewer_name": reviewer_name,
        "reviewer_role": reviewer_role,
        "review_url": review_url,
        "raw_json": json.dumps(it, ensure_ascii=False),
    }

def fetch_for_slug(client: ApifyClient, slug: str, limit: int):
    run_input = {"query": slug, "mode": "review", "limit": int(limit)}
    run = client.actor(APIFY_ACTOR_ID).call(run_input=run_input)
    dsid = run.get("defaultDatasetId")
    if not dsid:
        return []
    return list(client.dataset(dsid).iterate_items())

def main():
    token = ensure_token()
    client = ApifyClient(token)

    conn = get_conn()
    init_db(conn)
    platform_id = upsert_platform(conn, G2_NAME)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            slug = (row.get("g2") or "").strip()
            if not slug:
                continue
            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None
            startup_id = upsert_startup(conn, name, website=website)

            slug_url = f"https://www.g2.com/products/{slug}/reviews"
            upsert_platform_identifier(conn, startup_id, platform_id, external_id=slug, url=slug_url)

            items = fetch_for_slug(client, slug, DEFAULT_LIMIT)
            for it in items[:DEFAULT_LIMIT]:
                review = map_item_to_review(it, startup_id, platform_id)
                if review is None:
                    continue
                upsert_review(conn, review)

    conn.close()

if __name__ == "__main__":
    main()
