#!/usr/bin/env python3
"""
Compute review-level valence and arousal scores from the NRC VAD Lexicon v2.1
and store them in the reviews.sqlite database.

How it works:
- Connects to ../db/reviews.sqlite and reads all rows from the `reviews` table.
- For each review, it takes the `content` text, tokenizes it into words, and
  looks up each token in the NRC VAD lexicon at
  ./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt.
- For all tokens that are found in the lexicon, it collects their valence and
  arousal values and computes the simple average across those tokens.
- These averaged scores are treated as the review-level valence and arousal.

Notes:
- `matched_tokens` / `total_tokens` is a coverage ratio indicating how much of
  the review was represented in the lexicon (higher = more reliable score).
- If no tokens in a review are found in the lexicon, valence and arousal are
  stored as NULL for that review.
- VAD values in this lexicon are approximately in the range [-1, 1], where
  0 is neutral, positive values indicate more positive valence / higher arousal,
  and negative values indicate more negative valence / lower arousal.
"""

import sqlite3
import csv
import re
from pathlib import Path

DB_PATH = Path("../db/reviews.sqlite")
LEXICON_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")


def load_vad_lexicon(path: Path) -> dict[str, tuple[float, float]]:
    """Load NRC VAD lexicon as {term -> (valence, arousal)}."""
    lexicon: dict[str, tuple[float, float]] = {}

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            term = row["term"].strip().lower()
            valence = float(row["valence"])
            arousal = float(row["arousal"])
            lexicon[term] = (valence, arousal)

    return lexicon


TOKEN_RE = re.compile(r"\b\w[\w'-]*\w\b|\b\w\b")


def compute_review_vad(text: str | None,
                       lexicon: dict[str, tuple[float, float]]
                       ) -> tuple[float | None, float | None, int, int]:
    """
    Return (valence, arousal, matched_tokens, total_tokens) for a review.
    If no tokens match the lexicon, valence/arousal are None.
    """
    if not text:
        return None, None, 0, 0

    tokens = TOKEN_RE.findall(text.lower())
    total_tokens = len(tokens)

    valences = []
    arousals = []

    for tok in tokens:
        if tok in lexicon:
            v, a = lexicon[tok]
            valences.append(v)
            arousals.append(a)

    matched_tokens = len(valences)

    if matched_tokens == 0:
        return None, None, 0, total_tokens

    valence_review = sum(valences) / matched_tokens
    arousal_review = sum(arousals) / matched_tokens
    return valence_review, arousal_review, matched_tokens, total_tokens


def main() -> None:
    lexicon = load_vad_lexicon(LEXICON_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # New table: one row per review_pk
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS review_vad (
            review_pk      INTEGER PRIMARY KEY,
            valence        REAL,
            arousal        REAL,
            matched_tokens INTEGER,
            total_tokens   INTEGER,
            FOREIGN KEY(review_pk) REFERENCES reviews(review_pk)
        )
        """
    )

    # Process all reviews (you can add WHERE clauses later if needed)
    cur.execute("SELECT review_pk, content FROM reviews")
    rows = cur.fetchall()

    for review_pk, content in rows:
        valence, arousal, matched, total = compute_review_vad(content, lexicon)

        cur.execute(
            """
            INSERT OR REPLACE INTO review_vad
                (review_pk, valence, arousal, matched_tokens, total_tokens)
            VALUES (?, ?, ?, ?, ?)
            """,
            (review_pk, valence, arousal, matched, total),
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
