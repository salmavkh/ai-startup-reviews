#!/usr/bin/env python3
"""
Interactive VA visualization:
- Prev / Next buttons (by review_pk order)
- Random button
- Textbox to jump to a specific review_pk
- Taxonomy button to cycle between emotion sets (Plutchik / EmoTweet / Ekman)
- Emotion intensity shown sorted (highest -> lowest)
- Cutoff filtering per taxonomy:
    * ekman-6:      score < 0.10 -> not applicable
    * plutchik-8:   score < 0.10 -> not applicable
    * emotweet-28:  score < 0.01 -> not applicable

Behavior:
- Prints "Applicable emotions" then "Not applicable (below cutoff)" below it.
- Does NOT draw distance lines in VA space for emotions that are not applicable.
- Emotions missing from NRC VAD lexicon are listed separately and skipped safely.
"""

import sqlite3
import csv
import math
import random
import textwrap
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

# ---- CONFIG ----
DB_PATH = Path("../db/reviews.sqlite")
LEXICON_VAD_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")

START_REVIEW_PK = 2619  # initial view
SOFTMAX_TEMPERATURE = 0.35

# ---- TAXONOMIES ----
TAXONOMIES: Dict[str, List[str]] = {
    "plutchik-8": [
        "joy",
        "sadness",
        "trust",
        "disgust",
        "fear",
        "anger",
        "surprise",
        "anticipation",
    ],
    "emotweet-28": [
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
        "neutral",  # may be missing in NRC VAD -> skipped safely
    ],
    "ekman-6": [
        "anger",
        "disgust",
        "fear",
        "joy",
        "sadness",
        "surprise",
    ],
}

TAXONOMY_ORDER = ["plutchik-8", "emotweet-28", "ekman-6"]

# ---- CUTOFFS ----
TAXONOMY_CUTOFF: Dict[str, float] = {
    "plutchik-8": 0.10,
    "ekman-6": 0.10,
    "emotweet-28": 0.01,
}


def get_cutoff(taxonomy_name: str) -> float:
    # default fallback if you add more later
    return TAXONOMY_CUTOFF.get(taxonomy_name, 0.0)


# ---- LEXICON HELPERS ----
def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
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
    vad_lexicon: Dict[str, Tuple[float, float]],
    emotions: List[str],
) -> Tuple[Dict[str, Tuple[float, float]], List[str]]:
    centroids: Dict[str, Tuple[float, float]] = {}
    missing: List[str] = []
    for emo in emotions:
        key = emo.lower()
        if key in vad_lexicon:
            centroids[emo] = vad_lexicon[key]
        else:
            missing.append(key)
    return centroids, missing


# ---- DB HELPERS ----
def fetch_review_data(conn: sqlite3.Connection, review_pk: int):
    cur = conn.cursor()

    cur.execute("SELECT content FROM reviews WHERE review_pk = ?", (review_pk,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"review_pk {review_pk} not found in reviews")
    content = row[0]

    cur.execute(
        """
        SELECT valence, arousal, coverage_review, low_confidence, rating_norm01
        FROM review_vad_dominant_polarity
        WHERE review_pk = ?
        """,
        (review_pk,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"review_pk {review_pk} not found in review_vad_dominant_polarity")

    valence, arousal, coverage_review, low_confidence, rating_norm01 = row
    return content, valence, arousal, coverage_review, low_confidence, rating_norm01


def fetch_all_valid_review_pks(conn: sqlite3.Connection) -> List[int]:
    """Navigation list = only rows with non-null VA so plots always work."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT review_pk
        FROM review_vad_dominant_polarity
        WHERE valence IS NOT NULL AND arousal IS NOT NULL
        ORDER BY review_pk
        """
    )
    return [r[0] for r in cur.fetchall()]


# ---- EMOTION WEIGHTS (DERIVED) ----
def derived_emotion_weights_from_distance(
    v: float,
    a: float,
    emotion_va: Dict[str, Tuple[float, float]],
    temperature: float = SOFTMAX_TEMPERATURE,
) -> Dict[str, float]:
    scores = {}
    for emo, (ve, ae) in emotion_va.items():
        d2 = (v - ve) ** 2 + (a - ae) ** 2
        scores[emo] = math.exp(-d2 / max(1e-9, temperature))
    Z = sum(scores.values()) or 1.0
    return {emo: s / Z for emo, s in scores.items()}


# ---- INTERACTIVE APP ----
class ReviewVAViz:
    def __init__(
        self,
        conn: sqlite3.Connection,
        review_pks: List[int],
        vad_lexicon: Dict[str, Tuple[float, float]],
        start_pk: int,
    ):
        self.conn = conn
        self.review_pks = review_pks
        self.vad_lexicon = vad_lexicon

        self.pk_to_index = {pk: i for i, pk in enumerate(review_pks)}
        self.idx = self.pk_to_index.get(start_pk, 0)

        # taxonomy state
        self.taxonomy_i = 0
        self.taxonomy_name = TAXONOMY_ORDER[self.taxonomy_i]
        self.emotions = TAXONOMIES[self.taxonomy_name]
        self.emotion_va, self.missing_emotions = build_emotion_va_from_lexicon(
            self.vad_lexicon, self.emotions
        )

        # ---- figure layout ----
        self.fig = plt.figure(figsize=(10.8, 6.7))

        # Main axes for plot (leave space at right for text and bottom for buttons)
        self.ax = self.fig.add_axes([0.07, 0.18, 0.55, 0.75])

        # Right-side text block
        self.text_obj = self.fig.text(0.985, 0.56, "", fontsize=8, va="center", ha="right")

        # Buttons
        ax_prev = self.fig.add_axes([0.07, 0.05, 0.10, 0.08])
        ax_next = self.fig.add_axes([0.18, 0.05, 0.10, 0.08])
        ax_rand = self.fig.add_axes([0.29, 0.05, 0.10, 0.08])
        ax_tax = self.fig.add_axes([0.40, 0.05, 0.14, 0.08])

        self.btn_prev = Button(ax_prev, "Prev")
        self.btn_next = Button(ax_next, "Next")
        self.btn_rand = Button(ax_rand, "Random")
        self.btn_tax = Button(ax_tax, "Taxonomy")

        self.btn_prev.on_clicked(self.on_prev)
        self.btn_next.on_clicked(self.on_next)
        self.btn_rand.on_clicked(self.on_random)
        self.btn_tax.on_clicked(self.on_taxonomy)

        # TextBox + Go button
        self.ax_box = self.fig.add_axes([0.56, 0.062, 0.12, 0.06])
        self.pk_box = TextBox(self.ax_box, "pk", initial=str(review_pks[self.idx]))

        ax_go = self.fig.add_axes([0.69, 0.05, 0.06, 0.08])
        self.btn_go = Button(ax_go, "Go")
        self.btn_go.on_clicked(self.on_go)
        self.pk_box.on_submit(lambda _: self.on_go(None))

        # initial render
        self.render()

    def set_index(self, new_idx: int):
        self.idx = max(0, min(new_idx, len(self.review_pks) - 1))
        self.pk_box.set_val(str(self.review_pks[self.idx]))
        self.render()

    def set_pk(self, pk: int):
        if pk in self.pk_to_index:
            self.set_index(self.pk_to_index[pk])
        else:
            self.text_obj.set_text(f"review_pk {pk} not found (or has NULL VA).")
            self.fig.canvas.draw_idle()

    def on_prev(self, _evt):
        self.set_index(self.idx - 1)

    def on_next(self, _evt):
        self.set_index(self.idx + 1)

    def on_random(self, _evt):
        self.set_index(random.randrange(0, len(self.review_pks)))

    def on_go(self, _evt):
        raw = (self.pk_box.text or "").strip()
        if not raw:
            return
        try:
            pk = int(raw)
        except ValueError:
            self.text_obj.set_text(f"Invalid pk: {raw!r} (must be an integer).")
            self.fig.canvas.draw_idle()
            return
        self.set_pk(pk)

    def on_taxonomy(self, _evt):
        # cycle taxonomy
        self.taxonomy_i = (self.taxonomy_i + 1) % len(TAXONOMY_ORDER)
        self.taxonomy_name = TAXONOMY_ORDER[self.taxonomy_i]
        self.emotions = TAXONOMIES[self.taxonomy_name]
        self.emotion_va, self.missing_emotions = build_emotion_va_from_lexicon(
            self.vad_lexicon, self.emotions
        )
        self.render()

    def render(self):
        review_pk = self.review_pks[self.idx]
        content, v, a, cov, low_conf, rating = fetch_review_data(self.conn, review_pk)

        if v is None or a is None:
            self.text_obj.set_text(f"Review {review_pk} has NULL valence/arousal.")
            self.fig.canvas.draw_idle()
            return

        cutoff = get_cutoff(self.taxonomy_name)

        derived_scores = derived_emotion_weights_from_distance(v, a, self.emotion_va)

        # Split into applicable vs not-applicable based on cutoff
        applicable = [(emo, s) for emo, s in derived_scores.items() if s >= cutoff]
        not_applicable = [(emo, s) for emo, s in derived_scores.items() if s < cutoff]

        # sort (high -> low) within each bucket
        applicable.sort(key=lambda kv: kv[1], reverse=True)
        not_applicable.sort(key=lambda kv: kv[1], reverse=True)

        # Clear & redraw plot
        self.ax.clear()

        # Emotion prototype points (only those found in lexicon)
        emo_list_present = list(self.emotion_va.keys())
        emo_vs = [self.emotion_va[e][0] for e in emo_list_present]
        emo_as = [self.emotion_va[e][1] for e in emo_list_present]
        emo_scatter = self.ax.scatter(
            emo_vs, emo_as, marker="o", label=f"Emotion anchors ({self.taxonomy_name})"
        )

        for emo in emo_list_present:
            ve, ae = self.emotion_va[emo]
            self.ax.text(ve, ae, emo.capitalize(), fontsize=9, ha="left", va="bottom")

        # Review point
        review_scatter = self.ax.scatter([v], [a], marker="X", s=90, label="Review VA")

        # Lines from review -> ONLY applicable emotion points
        for emo, _score in applicable:
            ve, ae = self.emotion_va[emo]
            self.ax.plot([v, ve], [a, ae], linestyle="--", linewidth=0.8, alpha=0.5)

        # Axes
        self.ax.axhline(0.0, linewidth=0.8, alpha=0.4)
        self.ax.axvline(0.0, linewidth=0.8, alpha=0.4)
        self.ax.set_xlim(-1.05, 1.05)
        self.ax.set_ylim(-1.05, 1.05)
        self.ax.set_xlabel("Valence ([-1, 1])")
        self.ax.set_ylabel("Arousal ([-1, 1])")
        self.ax.set_title(f"Review {review_pk}: VA + anchors ({self.taxonomy_name})")
        self.ax.legend(handles=[review_scatter, emo_scatter], loc="best")
        self.ax.grid(True, alpha=0.3)

        # Right-side text block
        wrapped_content = "\n".join(textwrap.wrap(content or "", width=80))

        diag_lines = [
            f"Taxonomy: {self.taxonomy_name}",
            f"Cutoff: {cutoff:g}  (score < cutoff = not applicable)",
        ]
        if self.missing_emotions:
            diag_lines.append("Missing in NRC VAD (skipped): " + ", ".join(self.missing_emotions))

        diag_lines += [
            "",
            f"Valence: {v:.3f}",
            f"Arousal: {a:.3f}",
            f"Coverage: {cov:.3f}" if cov is not None else "Coverage: None",
            f"Low confidence: {low_conf}" if low_conf is not None else "Low confidence: None",
            f"Rating (0–1): {rating:.3f}" if rating is not None else "Rating (0–1): None",
            "",
            "Applicable emotions (>= cutoff, high→low):",
        ]

        if applicable:
            applicable_lines = [f"{emo.capitalize():14s}: {score:.3f}" for emo, score in applicable]
        else:
            applicable_lines = ["(none)"]

        not_app_lines_header = ["", "Not applicable (< cutoff, high→low):"]
        if not_applicable:
            not_app_lines = [f"{emo.capitalize():14s}: {score:.3f}" for emo, score in not_applicable]
        else:
            not_app_lines = ["(none)"]

        full_text = (
            "Review content:\n"
            + wrapped_content
            + "\n\n"
            + "\n".join(diag_lines + applicable_lines + not_app_lines_header + not_app_lines)
        )
        self.text_obj.set_text(full_text)

        self.fig.canvas.draw_idle()


def main():
    vad_lexicon = load_vad_lexicon(LEXICON_VAD_PATH)

    conn = sqlite3.connect(DB_PATH)
    review_pks = fetch_all_valid_review_pks(conn)
    if not review_pks:
        raise RuntimeError("No valid review_pks found (valence/arousal are NULL everywhere).")

    app = ReviewVAViz(
        conn=conn,
        review_pks=review_pks,
        vad_lexicon=vad_lexicon,
        start_pk=START_REVIEW_PK,
    )
    plt.show()
    conn.close()


if __name__ == "__main__":
    main()
