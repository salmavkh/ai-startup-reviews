#!/usr/bin/env python3
"""
build_emotion_labels_rbf.py

Compute Gaussian/RBF emotion intensities from (review VA) -> (emotion anchor VA) distances
and store per-review, per-taxonomy, per-emotion:

  intensity = exp( -||x - mu_e||^2 / (2*sigma^2) )

Writes into:
  emotion_intensity_rbf(review_pk, taxonomy, emotion, intensity)

Assumes existing tables:
- reviews(review_pk, content, ...)
- review_vad_dominant_polarity(review_pk, valence, arousal, ...)

Lexicon:
- NRC VAD Lexicon v2.1 (valence, arousal scaled to [-1, 1])

Usage:
  python emotion_va/build_emotion_labels_rbf.py

Edit CONFIG below to change DB path, lexicon path, sigma, taxonomies, etc.
"""

import csv
import math
import sqlite3
from pathlib import Path
from typing import Dict, Tuple, List, Iterable, Optional

# Resolve paths from this file so the script works from any cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# =============================
# CONFIG (EDIT THESE)
# =============================
DB_PATH = PROJECT_ROOT / "db" / "reviews.sqlite"
LEXICON_VAD_PATH = SCRIPT_DIR / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1.txt"

# Which taxonomies to compute (subset of TAXONOMIES keys below)
TAXONOMY_NAMES = ["plutchik-8", "emotweet-28", "ekman-6"]

# RBF sigma controlling decay: bigger => flatter (more non-tiny), smaller => sharper
RBF_SIGMA = 0.40

# If True, wipes existing rows for each taxonomy before recomputing (recommended if you change emotion sets)
WIPE_TAXONOMY_FIRST = True

# If True, drops and recreates the whole table before running (dangerous but clean)
DROP_TABLE = False

# Limit reviews for debugging; set to None for all
LIMIT_REVIEWS: Optional[int] = None  # e.g., 1000

# Batch size for DB upserts
BATCH_SIZE = 5000


# =============================
# TAXONOMIES
# =============================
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


# =============================
# LEXICON LOADER
# =============================
def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
    """
    Returns: {term_lower: (valence, arousal)}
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


# =============================
# RBF INTENSITY MAPPING
# =============================
def rbf_intensities_from_va(
    v: float,
    a: float,
    anchors: Dict[str, Tuple[float, float]],
    sigma: float,
) -> Dict[str, float]:
    """
    intensity(emo) = exp( -dist2 / (2*sigma^2) )
    NOT normalized to sum-to-1.
    """
    if not anchors:
        return {}

    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("RBF_SIGMA must be > 0")

    sigma2 = max(1e-12, sigma ** 2)
    denom = 2.0 * sigma2

    out: Dict[str, float] = {}
    for emo, (ve, ae) in anchors.items():
        d2 = (v - ve) ** 2 + (a - ae) ** 2
        out[emo] = math.exp(-d2 / denom)
    return out


# =============================
# DB HELPERS
# =============================
def ensure_table(conn: sqlite3.Connection, drop_table: bool = False) -> None:
    cur = conn.cursor()
    if drop_table:
        cur.execute("DROP TABLE IF EXISTS emotion_intensity_rbf;")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS emotion_intensity_rbf (
            review_pk  INTEGER NOT NULL,
            taxonomy   TEXT    NOT NULL,
            emotion    TEXT    NOT NULL,
            intensity  REAL    NOT NULL,
            PRIMARY KEY (review_pk, taxonomy, emotion),
            FOREIGN KEY (review_pk) REFERENCES reviews(review_pk)
        );
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_eir_review_tax ON emotion_intensity_rbf (review_pk, taxonomy);"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_eir_tax_emotion ON emotion_intensity_rbf (taxonomy, emotion);"
    )
    conn.commit()


def iter_reviews_with_va(
    conn: sqlite3.Connection,
    limit: Optional[int] = None,
) -> Iterable[Tuple[int, float, float]]:
    """
    Yields (review_pk, valence, arousal) for rows with non-null VA.
    """
    cur = conn.cursor()
    sql = """
        SELECT review_pk, valence, arousal
        FROM review_vad_dominant_polarity
        WHERE valence IS NOT NULL
          AND arousal IS NOT NULL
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
    rows: List[Tuple[int, str, str, float]],
) -> None:
    """
    rows: (review_pk, taxonomy, emotion, intensity)
    """
    cur = conn.cursor()
    cur.executemany(
        """
        INSERT INTO emotion_intensity_rbf
            (review_pk, taxonomy, emotion, intensity)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(review_pk, taxonomy, emotion)
        DO UPDATE SET
            intensity = excluded.intensity
        """,
        rows,
    )
    conn.commit()


def delete_taxonomy(conn: sqlite3.Connection, taxonomy: str) -> None:
    cur = conn.cursor()
    cur.execute("DELETE FROM emotion_intensity_rbf WHERE taxonomy = ?", (taxonomy,))
    conn.commit()


# =============================
# COMPUTE + STORE
# =============================
def compute_and_store(
    conn: sqlite3.Connection,
    lex: Dict[str, Tuple[float, float]],
    taxonomy_names: List[str],
    sigma: float,
    limit: Optional[int],
    wipe_taxonomy_first: bool,
    batch_size: int,
) -> None:
    for tax in taxonomy_names:
        if tax not in TAXONOMIES:
            raise ValueError(f"Unknown taxonomy: {tax!r}. Choose from {list(TAXONOMIES.keys())}")

        emotions = TAXONOMIES[tax]
        anchors, missing = build_emotion_anchors(lex, emotions)
        if not anchors:
            print(f"[WARN] taxonomy={tax}: no anchors found in lexicon (all missing). Skipping.")
            continue

        if missing:
            print(f"[INFO] taxonomy={tax}: missing in lexicon (skipped): {', '.join(missing)}")

        if wipe_taxonomy_first:
            print(f"[INFO] Deleting old rows for taxonomy={tax} ...")
            delete_taxonomy(conn, tax)

        print(f"[INFO] Processing taxonomy={tax} (sigma={sigma:g})")

        buffer: List[Tuple[int, str, str, float]] = []
        n_reviews = 0
        n_rows = 0

        for review_pk, v, a in iter_reviews_with_va(conn, limit=limit):
            intensities = rbf_intensities_from_va(v, a, anchors, sigma=sigma)
            for emo, val in intensities.items():
                buffer.append((review_pk, tax, emo, float(val)))

            n_reviews += 1
            n_rows += len(intensities)

            if len(buffer) >= batch_size:
                upsert_rows(conn, buffer)
                buffer.clear()
                if n_reviews % 200 == 0:
                    print(f"  ... {tax}: {n_reviews} reviews -> {n_rows} rows stored")

        if buffer:
            upsert_rows(conn, buffer)
            buffer.clear()

        print(f"[DONE] taxonomy={tax}: {n_reviews} reviews, {n_rows} rows stored/updated")


# =============================
# MAIN
# =============================
def main():
    # ---- sanity checks ----
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DB not found: {DB_PATH.resolve()}")
    if not LEXICON_VAD_PATH.exists():
        raise FileNotFoundError(f"Lexicon not found: {LEXICON_VAD_PATH.resolve()}")
    if not TAXONOMY_NAMES:
        raise ValueError("TAXONOMY_NAMES is empty")
    for t in TAXONOMY_NAMES:
        if t not in TAXONOMIES:
            raise ValueError(f"TAXONOMY_NAMES includes unknown taxonomy: {t!r}")

    sigma = float(RBF_SIGMA)
    if sigma <= 0:
        raise ValueError("RBF_SIGMA must be > 0")

    print("[CONFIG]")
    print(f"  DB_PATH: {DB_PATH}")
    print(f"  LEXICON_VAD_PATH: {LEXICON_VAD_PATH}")
    print(f"  TAXONOMY_NAMES: {', '.join(TAXONOMY_NAMES)}")
    print(f"  RBF_SIGMA: {sigma:g}")
    print(f"  DROP_TABLE: {DROP_TABLE}")
    print(f"  WIPE_TAXONOMY_FIRST: {WIPE_TAXONOMY_FIRST}")
    print(f"  LIMIT_REVIEWS: {LIMIT_REVIEWS}")
    print(f"  BATCH_SIZE: {BATCH_SIZE}")
    print()

    # ---- load lexicon ----
    print("[INFO] Loading VAD lexicon...")
    lex = load_vad_lexicon(LEXICON_VAD_PATH)
    print(f"[INFO] Loaded {len(lex):,} lexicon terms")

    # ---- open db + write ----
    conn = sqlite3.connect(str(DB_PATH))
    try:
        ensure_table(conn, drop_table=bool(DROP_TABLE))

        compute_and_store(
            conn=conn,
            lex=lex,
            taxonomy_names=TAXONOMY_NAMES,
            sigma=sigma,
            limit=LIMIT_REVIEWS,
            wipe_taxonomy_first=bool(WIPE_TAXONOMY_FIRST),
            batch_size=int(BATCH_SIZE),
        )

        # ---- quick sanity summary ----
        cur = conn.cursor()
        cur.execute("SELECT taxonomy, COUNT(*) FROM emotion_intensity_rbf GROUP BY taxonomy;")
        print("\n[SUMMARY] rows per taxonomy:")
        for tax, cnt in cur.fetchall():
            print(f"  {tax:12s}  {cnt}")

        cur.execute("SELECT COUNT(*) FROM emotion_intensity_rbf;")
        total = cur.fetchone()[0]
        print(f"\n[SUMMARY] total rows: {total:,}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
