# Scrapes Trustpilot Next.js __NEXT_DATA__ JSON to fetch company reviews by domain slug.
# Reference: https://github.com/hakimkhalafi/trustpilot-scraper?tab=readme-ov-file

import csv, json, time, hashlib, requests
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from bs4 import BeautifulSoup

from config import CSV_PATH, TP_NAME, DEFAULT_LIMIT, RATING_SCALE_MAX
from common_db import (
    get_conn,
    init_db,
    upsert_platform,
    upsert_startup,
    upsert_platform_identifier,
    upsert_review,
    is_english,   # <- english-only gate
)

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36")


def to_company_url(target: str) -> Tuple[str, str]:
    """
    Accept either a full Trustpilot URL or just the domain tail (e.g., spotify.com).
    Returns (normalized_url, slug_external_id).
    """
    if target.startswith("http"):
        u = urlparse(target)
        parts = [p for p in u.path.split("/") if p]
        if len(parts) >= 2 and parts[0] == "review":
            ext_id = parts[1]  # e.g., spotify.com
            base = f"{u.scheme}://{u.netloc}/review/{ext_id}"
            return base, ext_id
        raise SystemExit("Unrecognized Trustpilot URL. Expected .../review/<domain>")
    else:
        ext_id = target.strip().lstrip("/")
        return f"https://www.trustpilot.com/review/{ext_id}", ext_id


def fetch_page(url: str, page: int) -> str:
    pg = url if page == 1 else f"{url}?page={page}"
    r = requests.get(pg, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.text


def extract_next_data(html: str) -> Optional[Dict[str, Any]]:
    """Pull the Next.js data blob from the page. Trustpilot renders reviews via __NEXT_DATA__."""
    soup = BeautifulSoup(html, "html.parser")
    for s in soup.find_all("script"):
        t = (s.get("type") or "").lower()
        if s.get("id") == "__NEXT_DATA__" or "application/json" in t:
            js = s.string or s.text or ""
            if js.strip().startswith("{") and "pageProps" in js:
                try:
                    return json.loads(js)
                except Exception:
                    continue
    return None


def flatten_reviews(next_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Find reviews array in common Next.js shapes and normalize core fields."""
    jd = next_data
    reviews = []
    paths = [
        ["props", "pageProps", "reviews"],
        ["props", "pageProps", "reviewsList", "reviews"],
        ["props", "pageProps", "businessUnit", "reviews"],
        ["props", "pageProps", "pageStore", "reviews"],
    ]
    for p in paths:
        cur = jd
        ok = True
        for k in p:
            if not isinstance(cur, dict) or k not in cur:
                ok = False
                break
            cur = cur[k]
        if ok and isinstance(cur, list):
            reviews = cur
            break
        if ok and isinstance(cur, dict) and "reviews" in cur and isinstance(cur["reviews"], list):
            reviews = cur["reviews"]
            break

    out = []
    for r in reviews:
        out.append({
            "id": str(r.get("id") or r.get("reviewId") or ""),
            "title": r.get("title") or r.get("headline") or "",
            "text": r.get("text") or r.get("content") or r.get("body") or "",
            "stars": r.get("stars") or r.get("rating") or None,
            "published": (r.get("dates") or {}).get("publishedAt") or r.get("createdAt") or r.get("date"),
            "displayName": (r.get("consumer") or {}).get("displayName") or r.get("author") or r.get("userName") or "",
            "country": (r.get("consumer") or {}).get("country") or (r.get("location") or {}).get("country")
        })
    return out


def make_review_id(slug: str, rid: Optional[str], published: Optional[str], who: str, title: str, text: str) -> str:
    """Generate unique ID even when Trustpilot 'id' is missing."""
    if rid:
        return f"tp_{rid}"
    key = f"{slug}||{published or ''}||{who or ''}||{title or ''}||{text or ''}"
    return "tp_" + hashlib.sha1(key.encode("utf-8")).hexdigest()


def main():
    conn = get_conn()
    init_db(conn)
    platform_id = upsert_platform(conn, TP_NAME)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        total_rows = len(reader)

        for i, row in enumerate(reader, start=1):
            target = (row.get("trustpilot") or "").strip()
            if not target:
                continue

            name = (row.get("name") or "").strip()
            website = (row.get("website") or "").strip() or None
            base_url, slug = to_company_url(target)

            print(f"\n=== Getting Trustpilot reviews for {name or '(Unnamed Startup)'} ({i}/{total_rows}) ===")
            print(f"   • URL: {base_url}")

            startup_id = upsert_startup(conn, name, website=website)
            upsert_platform_identifier(conn, startup_id, platform_id, external_id=slug, url=base_url)

            collected, page = 0, 1
            while collected < DEFAULT_LIMIT:
                try:
                    html = fetch_page(base_url, page)
                except Exception as e:
                    print(f"      ⚠️ Failed to fetch page {page}: {e}")
                    break

                next_data = extract_next_data(html)
                if not next_data:
                    print(f"      ⚠️ No __NEXT_DATA__ found on page {page}.")
                    break

                items = flatten_reviews(next_data)
                if not items:
                    print(f"      ⚠️ No reviews found on page {page}.")
                    break

                page_inserted = 0
                for it in items:
                    title = it.get("title") or ""
                    text = it.get("text") or ""
                    if not is_english(f"{title} {text}"):
                        continue

                    rid = make_review_id(
                        slug,
                        it.get("id"),
                        it.get("published"),
                        it.get("displayName") or "",
                        title,
                        text,
                    )
                    stars = it.get("stars")
                    try:
                        stars_f = float(stars) if stars is not None else None
                    except Exception:
                        stars_f = None

                    review = {
                        "review_id": rid,
                        "startup_id": startup_id,
                        "platform_id": platform_id,
                        "platform_review_id": it.get("id"),
                        "title": title,
                        "content": text,
                        "rating_original": stars_f,
                        "rating_scale_max": RATING_SCALE_MAX,
                        "review_date": it.get("published"),
                        "language": None,   # Trustpilot doesn’t expose language reliably
                        "country_code": it.get("country"),
                        "app_version": None,
                        "reviewer_name": it.get("displayName") or "",
                        "reviewer_role": None,
                        "review_url": base_url,
                        "raw_json": json.dumps(it, ensure_ascii=False),
                    }
                    upsert_review(conn, review)
                    collected += 1
                    page_inserted += 1

                    if collected >= DEFAULT_LIMIT:
                        break

                print(f"      • Page {page}: inserted {page_inserted} reviews "
                      f"(total {collected}/{DEFAULT_LIMIT})")

                if page_inserted == 0:
                    break  # stop if no new reviews found on this page

                page += 1
                time.sleep(0.5)

            print(f"✅ Done (Trustpilot): {name or '(Unnamed Startup)'} — {collected} reviews inserted\n")

    conn.close()


if __name__ == "__main__":
    main()
