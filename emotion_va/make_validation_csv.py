#!/usr/bin/env python3
"""
make_validation_csv.py

Run:
  python make_validation_csv.py

Defaults:
- DB: ../db/reviews.sqlite
- Output CSV: ./out/validation_1pct_minimal.csv
- Filters: low_confidence = 0, valence/arousal not null
- Sample: ~1% balanced across 4 VA quadrants (with fallback if a region is short)
- Emotions: include ALL applicable emotions (is_applicable=1) per taxonomy
- Output columns (minimal):
    content, emotion_1, agree_1, emotion_2, agree_2, emotion_3, agree_3

Fill in agree_1/2/3 with your Likert score (e.g., 0–5), explained outside the sheet.

IMPORTANT:
- The script shuffles which taxonomy becomes emotion_1/2/3 per review (to reduce bias).
- If you want a fixed mapping (emotion_1=Ekman, emotion_2=Plutchik, emotion_3=EmoTweet),
  set SHUFFLE_TAXONOMIES_PER_REVIEW = False below.
"""

import csv
import random
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# -------------------------
# CONFIG (edit if needed)
# -------------------------
DB_PATH = Path("../db/reviews.sqlite")
OUT_CSV = Path("./out/validation_1pct_minimal.csv")

PCT = 0.01
SEED = 42

# Must match review_emotion_applicability.taxonomy values in your DB
TAXONOMY_ORDER = ["ekman-6", "plutchik-8", "emotweet-28"]

REQUIRE_LOW_CONFIDENCE_0 = True

# Reduce bias by randomizing which taxonomy is emotion_1/2/3 for each review
SHUFFLE_TAXONOMIES_PER_REVIEW = True


def va_region(valence: float, arousal: float) -> str:
    if valence >= 0 and arousal >= 0:
        return "Q1"
    if valence < 0 and arousal >= 0:
        return "Q2"
    if valence < 0 and arousal < 0:
        return "Q3"
    return "Q4"


def format_emotions(items: List[Tuple[str, float]]) -> str:
    """All applicable emotions, one per line."""
    if not items:
        return "(none)"
    return "\n".join([f"- {emo} ({intensity:.3f})" for emo, intensity in items])


def chunk_list(lst, n=900):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def main():
    random.seed(SEED)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"DB not found: {DB_PATH.resolve()}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    # 1) eligible reviews with VA + (optional) low_confidence=0
    where = ["rv.valence IS NOT NULL", "rv.arousal IS NOT NULL"]
    if REQUIRE_LOW_CONFIDENCE_0:
        where.append("rv.low_confidence = 0")

    reviews = cur.execute(
        f"""
        SELECT
            r.review_pk,
            r.content,
            rv.valence,
            rv.arousal
        FROM reviews r
        JOIN review_vad_dominant_polarity rv ON rv.review_pk = r.review_pk
        WHERE {" AND ".join(where)}
        """
    ).fetchall()

    if not reviews:
        raise RuntimeError("No eligible reviews found (check DB + low_confidence filter).")

    total_eligible = len(reviews)
    target_total = max(1, int(round(total_eligible * PCT)))
    target_per_region = target_total // 4

    # 2) bucket by VA quadrant
    regions = ["Q1", "Q2", "Q3", "Q4"]
    buckets: Dict[str, List[sqlite3.Row]] = defaultdict(list)
    for r in reviews:
        buckets[va_region(r["valence"], r["arousal"])].append(r)

    for reg in regions:
        random.shuffle(buckets[reg])

    # 3) balanced sampling + fallback
    selected: List[sqlite3.Row] = []
    remaining: Dict[str, List[sqlite3.Row]] = {}
    deficits = 0

    for reg in regions:
        b = buckets.get(reg, [])
        take = min(target_per_region, len(b))
        selected.extend(b[:take])
        remaining[reg] = b[take:]
        deficits += max(0, target_per_region - take)

    extras_needed = max(0, target_total - len(selected))
    need_more = deficits + extras_needed

    while need_more > 0:
        regs_with_left = [reg for reg in regions if remaining.get(reg)]
        if not regs_with_left:
            break
        random.shuffle(regs_with_left)
        progressed = False
        for reg in regs_with_left:
            if need_more <= 0:
                break
            if remaining[reg]:
                selected.append(remaining[reg].pop())
                need_more -= 1
                progressed = True
        if not progressed:
            break

    if len(selected) < target_total:
        leftovers = []
        for reg in regions:
            leftovers.extend(remaining.get(reg, []))
        random.shuffle(leftovers)
        selected.extend(leftovers[: (target_total - len(selected))])

    # de-dup and truncate
    seen = set()
    uniq = []
    for r in selected:
        pk = int(r["review_pk"])
        if pk not in seen:
            seen.add(pk)
            uniq.append(r)
    selected = uniq[:target_total]

    # 4) fetch applicable emotions for selected reviews
    selected_pks = [int(r["review_pk"]) for r in selected]
    emo_map: Dict[int, Dict[str, List[Tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))

    for chunk in chunk_list(selected_pks):
        placeholders = ",".join(["?"] * len(chunk))
        emo_rows = cur.execute(
            f"""
            SELECT review_pk, taxonomy, emotion, intensity
            FROM review_emotion_applicability
            WHERE review_pk IN ({placeholders})
              AND is_applicable = 1
            ORDER BY review_pk, taxonomy, intensity DESC
            """,
            chunk,
        ).fetchall()

        for er in emo_rows:
            pk = int(er["review_pk"])
            tax = str(er["taxonomy"])
            emo = str(er["emotion"])
            intensity = float(er["intensity"])
            emo_map[pk][tax].append((emo, intensity))

    # 5) write minimal CSV rows
    out_rows = []
    for r in selected:
        pk = int(r["review_pk"])
        tax_to_items = emo_map.get(pk, {})
        for t in TAXONOMY_ORDER:
            tax_to_items.setdefault(t, [])

        if SHUFFLE_TAXONOMIES_PER_REVIEW:
            tax_list = TAXONOMY_ORDER[:]
            random.shuffle(tax_list)
        else:
            tax_list = TAXONOMY_ORDER[:]  # fixed order

        t1, t2, t3 = tax_list

        out_rows.append({
            "content": r["content"],
            "emotion_1": format_emotions(tax_to_items[t1]),
            "agree_1": "",
            "emotion_2": format_emotions(tax_to_items[t2]),
            "agree_2": "",
            "emotion_3": format_emotions(tax_to_items[t3]),
            "agree_3": "",
        })

    fieldnames = ["content", "emotion_1", "agree_1", "emotion_2", "agree_2", "emotion_3", "agree_3"]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows to: {OUT_CSV.resolve()}")
    print(f"Eligible reviews (after filters): {total_eligible}")
    print(f"Sample fraction: {PCT*100:.2f}%")
    print("Done.")

    con.close()


if __name__ == "__main__":
    main()
