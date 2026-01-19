#!/usr/bin/env python3
"""
Visualize one review in VA space with Plutchik 8 emotion points (VA in [-1, 1]).

- Reads a single review by review_pk from:
    - reviews (content)
    - review_vad_emotion_segmented_2 (valence, arousal, coverage/confidence)
- Loads VA for the 8 emotion words (joy, sadness, ...) from the same lexicon file.
- Plots:
    * Review VA point
    * 8 emotion VA points
    * Lines from review VA to each emotion point
- Optionally derives "soft" emotion weights from VA distances (sum to 1)
  for debugging/interpretation (not ground-truth emotion labels).

Change REVIEW_PK to visualize a different review.
"""

import sqlite3
import csv
import math
from pathlib import Path
from typing import Dict, Tuple, Optional

import matplotlib.pyplot as plt
import textwrap

# ---- CONFIG ----
DB_PATH = Path("../db/reviews.sqlite")
LEXICON_VAD_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")

REVIEW_PK = 2619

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

# For derived emotion weights from distance:
# smaller temperature -> sharper (more peaky) distribution
SOFTMAX_TEMPERATURE = 0.35


# ---- LEXICON HELPERS ----
def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
    """Load NRC VAD lexicon as {term -> (valence, arousal)}."""
    lexicon: Dict[str, Tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            term = row["term"].strip().lower()
            v = float(row["valence"])
            a = float(row["arousal"])
            lexicon[term] = (v, a)
    return lexicon


def build_emotion_va_from_lexicon(
    vad_lexicon: Dict[str, Tuple[float, float]]
) -> Dict[str, Tuple[float, float]]:
    """Lookup VA for each Plutchik emotion word from the lexicon."""
    centroids: Dict[str, Tuple[float, float]] = {}
    missing = []

    for emo in PLUTCHIK_EMOTIONS:
        emo_word = emo.lower()
        if emo_word in vad_lexicon:
            centroids[emo] = vad_lexicon[emo_word]
        else:
            missing.append(emo_word)

    if missing:
        raise RuntimeError(
            "Missing emotion words in VAD lexicon: " + ", ".join(missing)
        )

    return centroids


# ---- DB HELPERS ----
def fetch_review_data(conn: sqlite3.Connection, review_pk: int):
    """
    Fetch content + VA + diagnostics for one review.

    Returns:
        content: str
        valence: float or None
        arousal: float or None
        coverage_review: float or None
        low_confidence: int (0/1) or None
        rating_norm01: float or None
    """
    cur = conn.cursor()

    cur.execute("SELECT content FROM reviews WHERE review_pk = ?", (review_pk,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"review_pk {review_pk} not found in reviews")
    content = row[0]

    cur.execute(
        """
        SELECT valence, arousal, coverage_review, low_confidence, rating_norm01
        FROM review_vad_emotion_segmented_2
        WHERE review_pk = ?
        """,
        (review_pk,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(
            f"review_pk {review_pk} not found in review_vad_emotion_segmented_2"
        )

    valence, arousal, coverage_review, low_confidence, rating_norm01 = row
    return content, valence, arousal, coverage_review, low_confidence, rating_norm01


# ---- EMOTION WEIGHTS (DERIVED) ----
def derived_emotion_weights_from_distance(
    v: float,
    a: float,
    emotion_va: Dict[str, Tuple[float, float]],
    temperature: float = SOFTMAX_TEMPERATURE,
) -> Dict[str, float]:
    """
    Derive a soft distribution over emotions from Euclidean distance in VA space.
    This is *not* ground truth — just a visualization aid.

    weight(emo) ∝ exp(-dist(emo)^2 / temperature)
    """
    scores = {}
    for emo, (ve, ae) in emotion_va.items():
        d2 = (v - ve) ** 2 + (a - ae) ** 2
        scores[emo] = math.exp(-d2 / max(1e-9, temperature))

    Z = sum(scores.values()) or 1.0
    return {emo: s / Z for emo, s in scores.items()}


# ---- PLOT ----
def plot_review_and_emotions(
    review_pk: int,
    content: str,
    valence: Optional[float],
    arousal: Optional[float],
    coverage_review: Optional[float],
    low_confidence: Optional[int],
    rating_norm01: Optional[float],
    emotion_va: Dict[str, Tuple[float, float]],
):
    if valence is None or arousal is None:
        raise ValueError(f"Review {review_pk} has NULL valence/arousal; cannot plot.")

    # Derived "emotion scores" for display (optional)
    derived_scores = derived_emotion_weights_from_distance(valence, arousal, emotion_va)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot emotion prototype points
    emo_vs = [emotion_va[e][0] for e in PLUTCHIK_EMOTIONS]
    emo_as = [emotion_va[e][1] for e in PLUTCHIK_EMOTIONS]
    emo_scatter = ax.scatter(emo_vs, emo_as, marker="o", label="Emotion prototypes (lexicon)")

    for emo in PLUTCHIK_EMOTIONS:
        v_e, a_e = emotion_va[emo]
        ax.text(v_e, a_e, emo.capitalize(), fontsize=9, ha="left", va="bottom")

    # Plot review point
    review_scatter = ax.scatter([valence], [arousal], marker="X", s=90, label="Review VA")

    # Draw lines from review to each emotion point
    for emo in PLUTCHIK_EMOTIONS:
        v_e, a_e = emotion_va[emo]
        ax.plot([valence, v_e], [arousal, a_e], linestyle="--", linewidth=0.8, alpha=0.5)

    # Axes / scale notes: VA is [-1, 1] with neutral at (0,0)
    ax.axhline(0.0, linewidth=0.8, alpha=0.4)
    ax.axvline(0.0, linewidth=0.8, alpha=0.4)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)

    ax.set_xlabel("Valence ([-1, 1])")
    ax.set_ylabel("Arousal ([-1, 1])")
    ax.set_title(f"Review {review_pk}: VA and Plutchik emotion prototypes")

    ax.legend(handles=[review_scatter, emo_scatter], loc="best")
    ax.grid(True, alpha=0.3)

    # Right-side text block (full review + diagnostics + derived scores)
    wrapped_content = "\n".join(textwrap.wrap(content or "", width=80))

    diag_lines = [
        f"Valence: {valence:.3f}",
        f"Arousal: {arousal:.3f}",
        f"Coverage: {coverage_review:.3f}" if coverage_review is not None else "Coverage: None",
        f"Low confidence: {low_confidence}" if low_confidence is not None else "Low confidence: None",
        f"Rating (0–1): {rating_norm01:.3f}" if rating_norm01 is not None else "Rating (0–1): None",
        "",
        "Derived emotion weights (sum=1):",
    ]
    score_lines = [f"{emo.capitalize():12s}: {derived_scores[emo]:.3f}" for emo in PLUTCHIK_EMOTIONS]

    full_text = "Review content:\n" + wrapped_content + "\n\n" + "\n".join(diag_lines + score_lines)

    plt.subplots_adjust(right=0.65)
    fig.text(0.99, 0.5, full_text, fontsize=8, va="center", ha="right")

    plt.show()


def main():
    vad_lexicon = load_vad_lexicon(LEXICON_VAD_PATH)
    emotion_va = build_emotion_va_from_lexicon(vad_lexicon)

    conn = sqlite3.connect(DB_PATH)
    content, v, a, cov, low_conf, rating = fetch_review_data(conn, REVIEW_PK)
    conn.close()

    print(f"=== Review {REVIEW_PK} ===")
    print("Content:")
    print(content)
    print("\nVA:", v, a)
    print("Coverage:", cov, "Low confidence:", low_conf, "Rating_norm01:", rating)

    plot_review_and_emotions(REVIEW_PK, content, v, a, cov, low_conf, rating, emotion_va)


if __name__ == "__main__":
    main()
