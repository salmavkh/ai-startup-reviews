#!/usr/bin/env python3
"""
Compute Plutchik 8-emotion scores for each review based on its valence/arousal
and the VA of the emotion words themselves from the NRC VAD lexicon.

Emotions: Joy, Sadness, Trust, Disgust, Fear, Anger, Surprise, Anticipation

Steps:
- Load NRC VAD Lexicon v2.1 (term -> valence, arousal).
- For each of the 8 emotion words, look up its VA in the SAME lexicon.
  - Print a warning and raise an error if any emotion word is missing.
- Read review-level VA from review_vad (valence, arousal).
- For each review:
    * Compute Euclidean distance to each emotion's VA point.
    * Convert distance -> similarity = 1 / (d + epsilon).
    * Normalize similarities so scores sum to 1.
- Store results in review_vad_emotion.
"""

import sqlite3
import csv
import math
from pathlib import Path
from typing import Dict, Tuple, Optional

DB_PATH = Path("../db/reviews.sqlite")
LEXICON_VAD_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")

PLUTCHIK_EMOTIONS = [
    "joy",
    "sadness",
    "trust",
    "disgust",
    "fear",
    "anger",
    "surprise",
    "anticipation",
]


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


def build_emotion_va_from_lexicon(
    vad_lexicon: Dict[str, Tuple[float, float]]
) -> Dict[str, Tuple[float, float]]:
    """
    For each Plutchik emotion word, look up its VA in the same VAD lexicon.

    Returns: {emotion -> (valence, arousal)}

    Prints a warning and raises RuntimeError if any emotion is not found.
    """
    centroids: Dict[str, Tuple[float, float]] = {}
    missing = []

    for emo in PLUTCHIK_EMOTIONS:
        emo_word = emo.lower()
        if emo_word in vad_lexicon:
            centroids[emo] = vad_lexicon[emo_word]
        else:
            print(f"[WARN] Emotion word '{emo_word}' not found in VAD lexicon.")
            missing.append(emo)

    if missing:
        raise RuntimeError(
            "Some emotion words were not found in the VAD lexicon: "
            + ", ".join(missing)
        )

    return centroids


def compute_emotion_scores_for_va(
    valence: Optional[float],
    arousal: Optional[float],
    centroids: Dict[str, Tuple[float, float]],
    epsilon: float = 1e-6,
) -> Dict[str, Optional[float]]:
    """
    Given a (valence, arousal) point and emotion VA prototypes, compute
    normalized emotion scores based on inverse Euclidean distance.

    If valence or arousal is None, returns all emotions as None.
    """
    if valence is None or arousal is None:
        return {emo: None for emo in PLUTCHIK_EMOTIONS}

    distances = {}
    for emo, (v_e, a_e) in centroids.items():
        d = math.sqrt((valence - v_e) ** 2 + (arousal - a_e) ** 2)
        distances[emo] = d

    # distance -> similarity
    raw_scores = {emo: 1.0 / (d + epsilon) for emo, d in distances.items()}
    total = sum(raw_scores.values())

    if total <= 0:
        # Extremely unlikely; fallback to uniform
        uniform = 1.0 / len(PLUTCHIK_EMOTIONS)
        return {emo: uniform for emo in PLUTCHIK_EMOTIONS}

    return {emo: raw_scores[emo] / total for emo in PLUTCHIK_EMOTIONS}


def ensure_table(cur: sqlite3.Cursor) -> None:
    """Create review_vad_emotion table if it does not exist."""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS review_vad_emotion_segmented (
            review_pk    INTEGER PRIMARY KEY,
            joy          REAL,
            sadness      REAL,
            trust        REAL,
            disgust      REAL,
            fear         REAL,
            anger        REAL,
            surprise     REAL,
            anticipation REAL,
            FOREIGN KEY(review_pk) REFERENCES reviews(review_pk)
        )
        """
    )


def main() -> None:
    # Load VAD lexicon and emotion VA prototypes
    vad_lexicon = load_vad_lexicon(LEXICON_VAD_PATH)
    centroids = build_emotion_va_from_lexicon(vad_lexicon)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    ensure_table(cur)

    # Read review-level VA
    cur.execute(
        """
        SELECT review_pk, valence, arousal
        FROM review_vad_segmented
        """
    )
    rows = cur.fetchall()

    for review_pk, valence, arousal in rows:
        scores = compute_emotion_scores_for_va(valence, arousal, centroids)

        cur.execute(
            """
            INSERT OR REPLACE INTO review_vad_emotion_segmented (
                review_pk,
                joy,
                sadness,
                trust,
                disgust,
                fear,
                anger,
                surprise,
                anticipation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_pk,
                scores["joy"],
                scores["sadness"],
                scores["trust"],
                scores["disgust"],
                scores["fear"],
                scores["anger"],
                scores["surprise"],
                scores["anticipation"],
            ),
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
