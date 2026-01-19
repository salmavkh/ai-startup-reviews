#!/usr/bin/env python3
"""
Compute review-level valence and arousal scores from the NRC VAD Lexicon v2.1
using sentence-level weighting, and store them in a new table review_vad_segmented.

How it works (high level):
- Connects to ../db/reviews.sqlite and reads all rows from the `reviews` table.
- Splits each review into sentences.
- For each sentence, tokenizes, looks up tokens in the NRC VAD lexicon, and
  computes a sentence-level (valence, arousal).
- Computes a weight per sentence:
    intensity = distance from neutral in VA space (sqrt(V^2 + A^2))
    coverage  = matched_tokens_segment / total_tokens_segment
    weight    = intensity * coverage
- Review-level VA is the weighted average over sentences.

New table:
- review_vad_segmented(
      review_pk      INTEGER PRIMARY KEY,
      valence        REAL,
      arousal        REAL,
      matched_tokens INTEGER,
      total_tokens   INTEGER,
      rating_norm01  REAL,
      FOREIGN KEY(review_pk) REFERENCES reviews(review_pk)
  )

rating_norm01:
- If `reviews.rating_norm01` exists, it is copied through.
- Else if `rating_original` and `rating_scale_max` exist, uses:
      rating_norm01 = rating_original / rating_scale_max
- Else if `rating` exists, assumes a 1–5 scale:
      rating_norm01 = rating / 5.0
- Otherwise, rating_norm01 is stored as NULL.
"""

import sqlite3
import csv
import re
from pathlib import Path
from typing import Dict, Tuple, Optional

DB_PATH = Path("../db/reviews.sqlite")
LEXICON_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")


def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
    """Load NRC VAD lexicon as {term -> (valence, arousal)}."""
    lexicon: Dict[str, Tuple[float, float]] = {}

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            term = row["term"].strip().lower()
            valence = float(row["valence"])
            arousal = float(row["arousal"])
            lexicon[term] = (valence, arousal)

    return lexicon


TOKEN_RE = re.compile(r"\b\w[\w'-]*\w\b|\b\w\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def compute_review_vad_weighted(
    text: Optional[str],
    lexicon: Dict[str, Tuple[float, float]],
) -> Tuple[Optional[float], Optional[float], int, int]:
    """
    Compute weighted review-level (valence, arousal) using sentence segments.

    Returns:
        (valence_review, arousal_review, matched_tokens, total_tokens)

    If no usable segments are found, valence/arousal are None.
    matched_tokens/total_tokens are still reported for coverage diagnostics.
    """
    if not text:
        return None, None, 0, 0

    # Split into rough "sentences"
    segments_raw = SENTENCE_SPLIT_RE.split(text.strip())
    segments: list[Tuple[float, float, float]] = []  # (V_i, A_i, w_i)

    total_tokens = 0
    matched_tokens = 0

    for seg in segments_raw:
        seg = seg.strip()
        if not seg:
            continue

        tokens = TOKEN_RE.findall(seg.lower())
        if not tokens:
            continue

        total_tokens_seg = len(tokens)
        total_tokens += total_tokens_seg

        seg_valences = []
        seg_arousals = []

        for tok in tokens:
            if tok in lexicon:
                v, a = lexicon[tok]
                seg_valences.append(v)
                seg_arousals.append(a)
                matched_tokens += 1

        if not seg_valences:
            # No lexicon hits in this sentence → it doesn't contribute to VA
            continue

        # Sentence-level VA
        V_i = sum(seg_valences) / len(seg_valences)
        A_i = sum(seg_arousals) / len(seg_arousals)

        # Coverage and intensity for weighting
        coverage_i = len(seg_valences) / total_tokens_seg
        intensity_i = (V_i * V_i + A_i * A_i) ** 0.5  # distance from (0,0)

        weight_i = intensity_i * coverage_i
        if weight_i <= 0.0:
            continue

        segments.append((V_i, A_i, weight_i))

    if not segments:
        return None, None, matched_tokens, total_tokens

    sum_w = sum(w for _, _, w in segments)
    if sum_w == 0:
        return None, None, matched_tokens, total_tokens

    valence_review = sum(V_i * w_i for V_i, _, w_i in segments) / sum_w
    arousal_review = sum(A_i * w_i for _, A_i, w_i in segments) / sum_w

    return valence_review, arousal_review, matched_tokens, total_tokens


def get_reviews_columns(cur: sqlite3.Cursor) -> set[str]:
    cur.execute("PRAGMA table_info(reviews)")
    return {row[1] for row in cur.fetchall()}


def main() -> None:
    lexicon = load_vad_lexicon(LEXICON_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Create new table for segmented VAD
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS review_vad_segmented (
            review_pk      INTEGER PRIMARY KEY,
            valence        REAL,
            arousal        REAL,
            matched_tokens INTEGER,
            total_tokens   INTEGER,
            rating_norm01  REAL,
            FOREIGN KEY(review_pk) REFERENCES reviews(review_pk)
        )
        """
    )

    # Work out what rating info is available
    review_cols = get_reviews_columns(cur)

    if "rating_norm01" in review_cols:
        # Normalized rating already stored in reviews
        select_sql = """
            SELECT review_pk, content, rating_norm01
            FROM reviews
        """
        rating_mode = "norm_direct"
    elif {"rating_original", "rating_scale_max"}.issubset(review_cols):
        select_sql = """
            SELECT review_pk, content, rating_original, rating_scale_max
            FROM reviews
        """
        rating_mode = "orig_scale"
    elif "rating" in review_cols:
        select_sql = """
            SELECT review_pk, content, rating
            FROM reviews
        """
        rating_mode = "simple_rating"
    else:
        select_sql = """
            SELECT review_pk, content
            FROM reviews
        """
        rating_mode = "none"

    cur.execute(select_sql)
    rows = cur.fetchall()

    for row in rows:
        # Unpack depending on rating_mode
        if rating_mode == "norm_direct":
            review_pk, content, rating_norm01 = row
        elif rating_mode == "orig_scale":
            review_pk, content, rating_original, rating_scale_max = row
            if rating_scale_max is not None and rating_scale_max != 0:
                rating_norm01 = rating_original / rating_scale_max
            else:
                rating_norm01 = None
        elif rating_mode == "simple_rating":
            review_pk, content, rating = row
            if rating is not None:
                # Assume 1–5 star rating if nothing else is specified
                rating_norm01 = rating / 5.0
            else:
                rating_norm01 = None
        else:
            review_pk, content = row
            rating_norm01 = None

        valence, arousal, matched, total = compute_review_vad_weighted(
            content, lexicon
        )

        cur.execute(
            """
            INSERT OR REPLACE INTO review_vad_segmented
                (review_pk, valence, arousal, matched_tokens, total_tokens, rating_norm01)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (review_pk, valence, arousal, matched, total, rating_norm01),
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
