#!/usr/bin/env python3
"""
Compute derived emotion intensities from (review VA) -> (emotion anchor VA) distances
and store per-review, per-taxonomy, per-emotion:
- intensity (softmax weight)
- cutoff
- is_applicable (intensity >= cutoff)

Writes into:
  review_emotion_applicability(review_pk, taxonomy, emotion, intensity, cutoff, is_applicable)

Assumes existing tables:
- reviews(review_pk, content, ...)
- review_vad_dominant_polarity(review_pk, valence, arousal, ...)

Lexicon:
- NRC VAD Lexicon v2.1 (valence, arousal already scaled to [-1, 1])

Usage examples:
  python store_emotion_applicability.py \
    --db ../db/reviews.sqlite \
    --lex ./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt \
    --taxonomies plutchik-8,ekman-6,emotweet-28 \
    --temperature 0.35 \
    --limit 1000

  # Only update one taxonomy:
  python store_emotion_applicability.py --taxonomies ekman-6

  # Drop & rebuild table:
  python store_emotion_applicability.py --drop_table
"""

import argparse
import csv
import math
import sqlite3
from pathlib import Path
from typing import Dict, Tuple, List, Iterable, Optional


# -----------------------------
# Config: taxonomies + cutoffs
# -----------------------------
TAXONOMIES: Dict[str, List[str]] = {
    "plutchik-8": [
        "joy", "sadness", "trust", "disgust", "fear", "anger", "surprise", "anticipation"
    ],
    "emotweet-28": [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
        "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
        "nervousness", "optimism", "pride", "realization", "relief", "remorse",
        "sadness", "surprise", "neutral",
    ],
    "ekman-6": ["anger", "disgust", "fear", "joy", "sadness", "surprise"],
}

TAXONOMY_CUTOFF = {
    "plutchik-8": 0.10,
    "ekman-6": 0.10,
    "emotweet-28": 0.01,
}


# -----------------------------
# Lexicon loader
# -----------------------------
def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
    """
    Returns: {term_lower: (valence, arousal)} in [-1,1]
    """
    lex: Dict[str, Tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            term = (row.get("term") or "").strip().lower()
            if not term:
                continue
            v = float(row["valence"])
            a = float(row["arousal"])
            lex[term] = (v, a)
    return lex


def build_emotion_anchors(
    lex: Dict[str, Tuple[float, float]],
    emotions: List[str],
) -> Tuple[Dict[str, Tuple[float, float]], List[str]]:
    """
    Returns:
      anchors: {emotion: (v,a)} for emotions present in lexicon
      missing: [emotion_lower,...] not found in lexicon
    """
    anchors: Dict[str, Tuple[float, float]] = {}
    missing: List[str] = []
    for emo in emotions:
        key = emo.lower()
        if key in lex:
            anchors[emo] = lex[key]
        else:
            missing.append(key)
    return anchors, missing


# -----------------------------
# Softmax over negative squared distance
# -----------------------------
def softmax_weights_from_dist2(
    v: float,
    a: float,
    anchors: Dict[str, Tuple[float, float]],
    temperature: float,
) -> Dict[str, float]:
    """
    weight(emo) ∝ exp( -dist2 / temperature )
    """
    if not anchors:
        return {}

    scores: Dict[str, float] = {}
    denom = 0.0
    t = max(1e-9, float(temperature))

    for emo, (ve, ae) in anchors.items():
        d2 = (v - ve) ** 2 + (a - ae) ** 2
        s = math.exp(-d2 / t)
        scores[emo] = s
        denom += s

    if denom <= 0:
        # fallback: uniform
        n = len(scores)
        return {emo: 1.0 / n for emo in scores}

    return {emo: s / denom for emo, s in scores.items()}


# -----------------------------
# DB helpers
# -----------------------------
def ensure_table(conn: sqlite3.Connection, drop_table: bool = False) -> None:
    cur = conn.cursor()
    if drop_table:
        cur.execute("DROP TABLE IF EXISTS review_emotion_applicability;")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS review_emotion_applicability (
            review_pk      INTEGER NOT NULL,
            taxonomy       TEXT    NOT NULL,
            emotion        TEXT    NOT NULL,
            intensity      REAL    NOT NULL,
            cutoff         REAL    NOT NULL,
            is_applicable  INTEGER NOT NULL,
            PRIMARY KEY (review_pk, taxonomy, emotion),
            FOREIGN KEY (review_pk) REFERENCES reviews(review_pk)
        );
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_rea_review_tax ON review_emotion_applicability (review_pk, taxonomy);"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_rea_tax_app ON review_emotion_applicability (taxonomy, is_applicable);"
    )
    conn.commit()


def iter_reviews_with_va(
    conn: sqlite3.Connection,
    limit: Optional[int] = None,
    where_extra: str = "",
) -> Iterable[Tuple[int, float, float]]:
    """
    Yields (review_pk, valence, arousal) for rows with non-null VA.
    """
    cur = conn.cursor()
    sql = f"""
        SELECT review_pk, valence, arousal
        FROM review_vad_dominant_polarity
        WHERE valence IS NOT NULL
          AND arousal IS NOT NULL
          {where_extra}
        ORDER BY review_pk
    """
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        cur.execute(sql, (int(limit),))
    else:
        cur.execute(sql)

    for row in cur.fetchall():
        yield int(row[0]), float(row[1]), float(row[2])


def upsert_rows(
    conn: sqlite3.Connection,
    rows: List[Tuple[int, str, str, float, float, int]],
) -> None:
    """
    rows: (review_pk, taxonomy, emotion, intensity, cutoff, is_applicable)
    """
    cur = conn.cursor()
    cur.executemany(
        """
        INSERT INTO review_emotion_applicability
            (review_pk, taxonomy, emotion, intensity, cutoff, is_applicable)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(review_pk, taxonomy, emotion)
        DO UPDATE SET
            intensity = excluded.intensity,
            cutoff = excluded.cutoff,
            is_applicable = excluded.is_applicable
        """,
        rows,
    )
    conn.commit()


def delete_taxonomy_for_reviews(conn: sqlite3.Connection, taxonomy: str) -> None:
    """
    Optional cleanup: wipe old rows for a taxonomy before recompute.
    If you use UPSERT, this isn't strictly necessary, but it helps if the emotion set changes.
    """
    cur = conn.cursor()
    cur.execute("DELETE FROM review_emotion_applicability WHERE taxonomy = ?", (taxonomy,))
    conn.commit()


# -----------------------------
# Main compute + store
# -----------------------------
def compute_and_store(
    conn: sqlite3.Connection,
    lex: Dict[str, Tuple[float, float]],
    taxonomy_names: List[str],
    temperature: float,
    limit: Optional[int],
    wipe_taxonomy_first: bool,
    batch_size: int = 5000,
) -> None:
    for tax in taxonomy_names:
        if tax not in TAXONOMIES:
            raise ValueError(f"Unknown taxonomy: {tax!r}. Choose from {list(TAXONOMIES.keys())}")

        emotions = TAXONOMIES[tax]
        cutoff = float(TAXONOMY_CUTOFF.get(tax, 0.0))

        anchors, missing = build_emotion_anchors(lex, emotions)
        if not anchors:
            print(f"[WARN] taxonomy={tax}: no anchors found in lexicon (all missing). Skipping.")
            continue

        if missing:
            print(f"[INFO] taxonomy={tax}: missing in lexicon (skipped): {', '.join(missing)}")

        if wipe_taxonomy_first:
            print(f"[INFO] Deleting old rows for taxonomy={tax} ...")
            delete_taxonomy_for_reviews(conn, tax)

        print(f"[INFO] Processing taxonomy={tax} (cutoff={cutoff:g}, temperature={temperature:g})")

        buffer: List[Tuple[int, str, str, float, float, int]] = []
        n_reviews = 0
        n_rows = 0

        for review_pk, v, a in iter_reviews_with_va(conn, limit=limit):
            weights = softmax_weights_from_dist2(v, a, anchors, temperature=temperature)

            for emo, w in weights.items():
                is_app = 1 if w >= cutoff else 0
                buffer.append((review_pk, tax, emo, float(w), cutoff, is_app))

            n_reviews += 1
            n_rows += len(weights)

            if len(buffer) >= batch_size:
                upsert_rows(conn, buffer)
                buffer.clear()
                if n_reviews % 200 == 0:
                    print(f"  ... {tax}: {n_reviews} reviews -> {n_rows} rows stored")

        if buffer:
            upsert_rows(conn, buffer)
            buffer.clear()

        print(f"[DONE] taxonomy={tax}: {n_reviews} reviews, {n_rows} rows stored/updated")


def parse_taxonomies(arg: str) -> List[str]:
    raw = [x.strip() for x in (arg or "").split(",") if x.strip()]
    return raw or list(TAXONOMIES.keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("../db/reviews.sqlite"))
    ap.add_argument("--lex", type=Path, default=Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"))
    ap.add_argument("--taxonomies", type=str, default="plutchik-8,emotweet-28,ekman-6",
                    help="Comma-separated: plutchik-8,emotweet-28,ekman-6")
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--drop_table", action="store_true", help="Drop and recreate the output table")
    ap.add_argument("--wipe_taxonomy_first", action="store_true",
                    help="Delete existing rows for each taxonomy before recomputing")
    args = ap.parse_args()

    if not args.db.exists():
        raise FileNotFoundError(f"DB not found: {args.db}")
    if not args.lex.exists():
        raise FileNotFoundError(f"Lexicon not found: {args.lex}")

    taxonomy_names = parse_taxonomies(args.taxonomies)
    limit = None if args.limit <= 0 else int(args.limit)

    lex = load_vad_lexicon(args.lex)

    conn = sqlite3.connect(str(args.db))
    try:
        ensure_table(conn, drop_table=args.drop_table)

        compute_and_store(
            conn=conn,
            lex=lex,
            taxonomy_names=taxonomy_names,
            temperature=float(args.temperature),
            limit=limit,
            wipe_taxonomy_first=bool(args.wipe_taxonomy_first),
        )

        # quick sanity check
        cur = conn.cursor()
        cur.execute("SELECT taxonomy, COUNT(*) FROM review_emotion_applicability GROUP BY taxonomy;")
        print("\n[SUMMARY] rows per taxonomy:")
        for tax, cnt in cur.fetchall():
            print(f"  {tax:12s}  {cnt}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
