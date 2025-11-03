# gp_fetch.py
# Uses google-play-scraper to fetch recent Google Play reviews by package name.
# Supports one or two packages per startup and multi-country cascading.
# Progress printing included.

import csv
import json
import re
from typing import Optional, List

from google_play_scraper import reviews, Sort

# Config & DB
try:
    from config import (
        CSV_PATH, LANG, PREFER_COUNTRY, DEFAULT_LIMIT,
        GP_NAME, RATING_SCALE_MAX, ENGLISH_STOREFRONTS
    )
except ImportError:
    from config import (
        CSV_PATH, LANG, PREFER_COUNTRY, DEFAULT_LIMIT,
        GP_NAME, RATING_SCALE_MAX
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

def parse_gp_packages(raw: str) -> List[str]:
    """
    Parse one or two package IDs from 'google_play_store' column.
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
# Core fetcher (per package & country)
# ----------------------------

def fetch_google_play_reviews(
    package_name: str,
    startup_name: str,
    website: Optional[str],
    lang: str,
    country: str,
    count: int
) -> int:
    """
    Fetch up to `count` reviews for a single package from a single storefront.
    Inserts into DB (upsert), filters to English, returns number inserted.
    """
    if count <= 0:
        return 0

    result, _ = reviews(
        package_name,
        lang=lang,
        country=country.lower(),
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
        title = r.get("title") or None
        content = r.get("content")

        # English-only
        if not is_english(f"{title or ''} {content or ''}"):
            continue

        rating = r.get("score")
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

# ----------------------------
# Dual-app orchestrator (split + reallocation + multi-country)
# ----------------------------

def fetch_google_play_dual(
    packages: List[str],
    startup_name: str,
    website: Optional[str],
    lang: str,
    total_limit: int,
    prefer_country: Optional[str],
    extra_countries: Optional[List[str]]
) -> int:
    """
    - If two packages: split total_limit half/half (odd -> first gets +1).
      For each package, try countries in order until its target is met.
      If package A under-fills, package B can take more. Finally, top up A.
    - If one package: try countries in order until total_limit is met.
    """
    if not packages:
        return 0

    countries = country_sequence(prefer_country, extra_countries)

    def fetch_pkg_all_countries(pkg: str, target: int) -> int:
        inserted = 0
        for cc in countries:
            need = target - inserted
            if need <= 0:
                break
            print(f"      • {pkg}: {cc.upper()} need={need}")
            ins = fetch_google_play_reviews(pkg, startup_name, website, lang, cc, need)
            inserted += ins
            print(f"        ↳ inserted {ins} (cumulative {inserted}/{target})")
        return inserted

    if len(packages) == 1:
        p = packages[0]
        print(f"   → Getting reviews from {p} (single app; target={total_limit})")
        return fetch_pkg_all_countries(p, total_limit)

    p1, p2 = packages[0], packages[1]
    t1, t2 = split_quota(total_limit)

    print(f"   → Getting reviews from {p1} (1/2; target={t1})")
    ins1 = fetch_pkg_all_countries(p1, t1)

    remaining_for_2 = max(0, total_limit - ins1)
    print(f"   → Getting reviews from {p2} (2/2; target={remaining_for_2})")
    ins2 = fetch_pkg_all_countries(p2, remaining_for_2)

    total = ins1 + ins2
    extra = total_limit - total
    if extra > 0:
        print(f"   → Top-up {p1} for remaining {extra}")
        total += fetch_pkg_all_countries(p1, extra)

    return total

# ----------------------------
# Main
# ----------------------------

def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        total_rows = len(reader)

        for i, row in enumerate(reader, start=1):
            raw_pkg = (row.get("google_play_store") or "").strip()
            if not raw_pkg:
                continue

            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None
            packages = parse_gp_packages(raw_pkg)

            print(f"\n=== Getting Google Play reviews for {name or '(Unnamed Startup)'} ({i}/{total_rows}) ===")
            for idx, pkg in enumerate(packages, start=1):
                print(f"   • Package {idx}/{len(packages)}: {pkg}")

            total_inserted = fetch_google_play_dual(
                packages=packages,
                startup_name=name,
                website=website,
                lang=LANG,
                total_limit=DEFAULT_LIMIT,
                prefer_country=PREFER_COUNTRY,
                extra_countries=ENGLISH_STOREFRONTS
            )

            print(f"✅ Done (Google Play): {name or '(Unnamed Startup)'} — {total_inserted} reviews inserted\n")

if __name__ == "__main__":
    main()
