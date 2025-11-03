# ios_fetch.py
# Uses the iTunes RSS (JSON) endpoint to fetch recent App Store reviews by app ID.
# Supports one or two app IDs per startup and multi-country cascading.
# Progress printing included.

import csv
import json
import re
from typing import Optional, List

import requests

# Config & DB
try:
    from config import (
        CSV_PATH, AS_NAME, RATING_SCALE_MAX, DEFAULT_LIMIT,
        PREFER_COUNTRY, ENGLISH_STOREFRONTS
    )
except ImportError:
    from config import (
        CSV_PATH, AS_NAME, RATING_SCALE_MAX, DEFAULT_LIMIT,
        PREFER_COUNTRY
    )
    ENGLISH_STOREFRONTS = ["us", "gb", "au", "ie", "nz", "sg"]

from common_db import (
    get_conn, init_db,
    upsert_platform, upsert_startup, upsert_platform_identifier, upsert_review,
    is_english
)

# ----------------------------
# Helpers
# ----------------------------

def country_sequence(prefer_country: Optional[str], extras: Optional[List[str]]) -> List[str]:
    """Build storefront sequence: prefer_country first, then extras, de-duplicated."""
    seq = []
    if prefer_country:
        seq.append(prefer_country.lower())
    if extras:
        seq.extend([c.lower() for c in extras])
    seen, out = set(), []
    for c in seq:
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out

def split_quota(total: int):
    """Half/half split; first side gets +1 if odd."""
    return total // 2 + (total % 2), total // 2

def parse_ios_ids(raw: str) -> List[str]:
    """
    Parse one or two iOS app IDs from 'ios_store' column.
    Accepts comma and/or whitespace separators. Dedup, preserve order, max 2.
    """
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[,\s]+", raw) if p.strip()]
    seen, out = set(), []
    for p in parts:
        if p not in seen:
            out.append(p)
            seen.add(p)
        if len(out) == 2:
            break
    return out

# ----------------------------
# Core fetcher (per app & country)
# ----------------------------

def fetch_app_store_reviews(
    app_id: str,
    startup_name: str,
    website: Optional[str],
    country: str,
    limit: int
) -> int:
    """
    Fetch up to `limit` reviews for a single iOS app ID from a single storefront.
    Normalizes RSS 'entry' (can be list or dict), skips metadata entry, filters English,
    upserts into DB, and returns inserted count.
    """
    if limit <= 0:
        return 0

    url = f"https://itunes.apple.com/{country.lower()}/rss/customerreviews/id={app_id}/sortBy=mostRecent/json"
    try:
        resp = requests.get(url, timeout=30)
    except Exception:
        return 0
    if resp.status_code != 200:
        return 0

    try:
        data = resp.json()
    except ValueError:
        return 0

    feed = data.get("feed", {}) or {}
    entries = feed.get("entry", [])  # can be list, dict, or missing

    # ✅ Normalize to list
    if isinstance(entries, dict):
        entries = [entries]
    elif not isinstance(entries, list):
        entries = []

    # The first entry can be the app metadata (has "im:name"); skip it if present.
    if entries and isinstance(entries[0], dict) and "im:name" in entries[0]:
        entries = entries[1:]

    if not entries:
        return 0

    # Safe trim to limit
    if limit:
        entries = entries[:limit]

    conn = get_conn()
    init_db(conn)
    platform_id = upsert_platform(conn, AS_NAME)
    startup_id = upsert_startup(conn, startup_name, website=website)
    upsert_platform_identifier(conn, startup_id, platform_id, external_id=app_id)

    inserted = 0
    for e in entries:
        if not isinstance(e, dict):
            continue

        platform_review_id = (e.get("id", {}) or {}).get("label")
        title = (e.get("title", {}) or {}).get("label")
        content = (e.get("content", {}) or {}).get("label")

        # English-only
        if not is_english(f"{title or ''} {content or ''}"):
            continue

        rating_str = (e.get("im:rating", {}) or {}).get("label")
        try:
            rating = float(rating_str) if rating_str else None
        except Exception:
            rating = None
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
            "language": None,  # we filter ourselves
            "country_code": country.upper(),
            "app_version": None,
            "reviewer_name": author,
            "reviewer_role": None,
            "review_url": None,
            "raw_json": json.dumps(e, ensure_ascii=False),
        }
        if platform_review_id:
            upsert_review(conn, review_dict)
            inserted += 1

    conn.close()
    return inserted

# ----------------------------
# Dual-app orchestrator (split + reallocation + multi-country)
# ----------------------------

def fetch_app_store_dual(
    app_ids: List[str],
    startup_name: str,
    website: Optional[str],
    total_limit: int,
    prefer_country: Optional[str],
    extra_countries: Optional[List[str]]
) -> int:
    """
    - If two IDs: split total_limit half/half (odd -> first gets +1).
      For each app, try countries in order until its target is met.
      If app A under-fills, app B can take more. Finally, top up A.
    - If one ID: try countries in order until total_limit is met.
    """
    if not app_ids:
        return 0

    countries = country_sequence(prefer_country, extra_countries)

    def fetch_id_all_countries(app_id: str, target: int) -> int:
        inserted = 0
        for cc in countries:
            need = target - inserted
            if need <= 0:
                break
            print(f"      • iOS {app_id}: {cc.upper()} need={need}")
            ins = fetch_app_store_reviews(app_id, startup_name, website, cc, need)
            inserted += ins
            print(f"        ↳ inserted {ins} (cumulative {inserted}/{target})")
        return inserted

    if len(app_ids) == 1:
        a = app_ids[0]
        print(f"   → Getting reviews from iOS app {a} (single app; target={total_limit})")
        return fetch_id_all_countries(a, total_limit)

    a1, a2 = app_ids[0], app_ids[1]
    t1, t2 = split_quota(total_limit)

    print(f"   → Getting reviews from iOS app {a1} (1/2; target={t1})")
    ins1 = fetch_id_all_countries(a1, t1)

    remaining_for_2 = max(0, total_limit - ins1)
    print(f"   → Getting reviews from iOS app {a2} (2/2; target={remaining_for_2})")
    ins2 = fetch_id_all_countries(a2, remaining_for_2)

    total = ins1 + ins2
    extra = total_limit - total
    if extra > 0:
        print(f"   → Top-up iOS {a1} for remaining {extra}")
        total += fetch_id_all_countries(a1, extra)

    return total

# ----------------------------
# Main
# ----------------------------

def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        total_rows = len(reader)

        for i, row in enumerate(reader, start=1):
            raw_ids = (row.get("ios_store") or "").strip()
            if not raw_ids:
                continue

            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None
            ids = parse_ios_ids(raw_ids)

            print(f"\n=== Getting App Store reviews for {name or '(Unnamed Startup)'} ({i}/{total_rows}) ===")
            for idx, app_id in enumerate(ids, start=1):
                print(f"   • App {idx}/{len(ids)}: {app_id}")

            total_inserted = fetch_app_store_dual(
                app_ids=ids,
                startup_name=name,
                website=website,
                total_limit=DEFAULT_LIMIT,
                prefer_country=PREFER_COUNTRY,
                extra_countries=ENGLISH_STOREFRONTS
            )

            print(f"✅ Done (iOS): {name or '(Unnamed Startup)'} — {total_inserted} reviews inserted\n")

if __name__ == "__main__":
    main()
