#!/usr/bin/env python3
"""
Visualize one review in VA space with Plutchik 8 emotion points.

- Reads a single review by review_pk from:
    - reviews (content)
    - review_vad_segmented (valence, arousal)
    - review_vad_emotion_segmented (8 emotion scores, sum to 1)
- Loads VA for the 8 emotion words (joy, sadness, ...) from NRC VAD lexicon.
- Plots:
    * Review VA point
    * 8 emotion VA points
    * Lines from review VA to each emotion point (distance)
- Prints emotion scores and review content.

Change REVIEW_PK to visualize a different review.
"""

import sqlite3
import csv
import math
from pathlib import Path
from typing import Dict, Tuple, Optional

import matplotlib.pyplot as plt
import textwrap  # <-- for wrapping the full review text

# ---- CONFIG ----
DB_PATH = Path("../db/reviews.sqlite")
LEXICON_VAD_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")

# Change this to visualize a different review
REVIEW_PK = 632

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


# ---- LEXICON HELPERS ----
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


# ---- DB HELPERS ----
def fetch_review_data(conn: sqlite3.Connection, review_pk: int):
    """
    Fetch content, VA, and emotion scores for one review.

    Returns:
        content: str
        valence: float or None
        arousal: float or None
        emotion_scores: dict[emotion -> float or None]
    """
    cur = conn.cursor()

    # content
    cur.execute(
        "SELECT content FROM reviews WHERE review_pk = ?", (review_pk,)
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"review_pk {review_pk} not found in reviews table")
    content = row[0]

    # VA
    cur.execute(
        "SELECT valence, arousal FROM review_vad_segmented WHERE review_pk = ?",
        (review_pk,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"review_pk {review_pk} not found in review_vad table")
    valence, arousal = row

    # emotion scores
    cur.execute(
        """
        SELECT joy, sadness, trust, disgust, fear, anger, surprise, anticipation
        FROM review_vad_emotion_segmented
        WHERE review_pk = ?
        """,
        (review_pk,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(
            f"review_pk {review_pk} not found in review_vad_emotion table"
        )

    scores = {
        "joy": row[0],
        "sadness": row[1],
        "trust": row[2],
        "disgust": row[3],
        "fear": row[4],
        "anger": row[5],
        "surprise": row[6],
        "anticipation": row[7],
    }

    return content, valence, arousal, scores


# ---- PLOT ----
def plot_review_and_emotions(
    review_pk: int,
    content: str,
    valence: Optional[float],
    arousal: Optional[float],
    emotion_scores: Dict[str, Optional[float]],
    emotion_va: Dict[str, Tuple[float, float]],
):
    if valence is None or arousal is None:
        raise ValueError(
            f"Review {review_pk} has NULL valence/arousal; cannot plot."
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot emotion points
    emo_vs = [emotion_va[e][0] for e in PLUTCHIK_EMOTIONS]
    emo_as = [emotion_va[e][1] for e in PLUTCHIK_EMOTIONS]

    emo_scatter = ax.scatter(
        emo_vs,
        emo_as,
        marker="o",
        label="Emotion prototypes (lexicon)",
    )

    # Annotate each emotion with its name
    for emo in PLUTCHIK_EMOTIONS:
        v_e, a_e = emotion_va[emo]
        ax.text(
            v_e,
            a_e,
            emo.capitalize(),
            fontsize=9,
            ha="left",
            va="bottom",
        )

    # Plot review point
    review_scatter = ax.scatter(
        [valence],
        [arousal],
        marker="X",
        s=80,
        label="Review VA",
    )

    # Draw lines from review to each emotion
    for emo in PLUTCHIK_EMOTIONS:
        v_e, a_e = emotion_va[emo]
        ax.plot(
            [valence, v_e],
            [arousal, a_e],
            linestyle="--",
            linewidth=0.8,
            alpha=0.5,
        )

    # Basic styling
    ax.set_xlabel("Valence")
    ax.set_ylabel("Arousal")
    ax.set_title(f"Review {review_pk}: VA and Plutchik Emotions")

    # Legend: two entries (review vs emotion points)
    ax.legend(handles=[review_scatter, emo_scatter], loc="best")

    # Wrap FULL review text instead of a preview
    wrapped_content = "\n".join(textwrap.wrap(content, width=80))

    scores_lines = [
        f"{emo.capitalize()}: {emotion_scores.get(emo):.3f}"
        if emotion_scores.get(emo) is not None
        else f"{emo.capitalize()}: None"
        for emo in PLUTCHIK_EMOTIONS
    ]
    scores_text = "Emotion scores (sum=1):\n" + "\n".join(scores_lines)

    full_text = f"Review content:\n{wrapped_content}\n\n{scores_text}"

    # Put the text just outside the plot area on the right
    # Adjust right margin a bit so it doesn't get cut
    plt.subplots_adjust(right=0.65)

    fig.text(
        0.99,
        0.5,
        full_text,
        fontsize=8,
        va="center",
        ha="right",
    )

    ax.grid(True, alpha=0.3)
    plt.show()


def main():
    # Load lexicon and emotion VA
    vad_lexicon = load_vad_lexicon(LEXICON_VAD_PATH)
    emotion_va = build_emotion_va_from_lexicon(vad_lexicon)

    conn = sqlite3.connect(DB_PATH)

    content, v, a, scores = fetch_review_data(conn, REVIEW_PK)

    conn.close()

    # Print info to console too
    print(f"=== Review {REVIEW_PK} ===")
    print("Content:")
    print(content)
    print("\nValence, Arousal:", v, a)
    print("\nEmotion scores (should sum ~1):")
    for emo in PLUTCHIK_EMOTIONS:
        print(f"  {emo.capitalize():12s}: {scores.get(emo)}")
    total_score = sum(s for s in scores.values() if s is not None)
    print(f"\nTotal score: {total_score}")

    plot_review_and_emotions(REVIEW_PK, content, v, a, scores, emotion_va)


if __name__ == "__main__":
    main()
