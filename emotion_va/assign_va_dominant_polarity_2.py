#!/usr/bin/env python3
"""
Compute review-level valence/arousal from an NRC-style VAD lexicon scaled to [-1, 1] (neutral=0),
with clean, interpretable context rules, and store results in review_vad_dominant_polarity.

Keeps:
- DROP TABLE IF EXISTS, then CREATE TABLE (same name) each run
- Sentence segmentation + contrast handling ("but/however/though")
- Negation handling (flip V around 0 within a short scope)
- Segment base-weighting: weight = intensity * coverage
- Review-level aggregation: Rating hint + dominant-polarity pooling
- Low-confidence flag using coverage threshold
- Prints 3 reviews + full breakdown (segments + matched items)

Adds (simple expressiveness -> affects segment WEIGHT, not VA):
- punctuation boost (!!!, ??, ?!)
- emoji boost (unicode-range detection)
- caps + elongation boost (ALL CAPS words, "soooo")
- Still keeps coverage + conflict metrics so neutral ≠ meaningless etc.

Implements (no heavy NLP):
- Stopword-skipping MWE matching derived ONLY from the VAD lexicon
- Optional rating-informed polarity gating (uses rating_original 0–5)
"""

import sqlite3
import csv
import re
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Iterable, Any

# ---- CONFIG ----
DB_PATH = Path("../db/reviews.sqlite")
LEXICON_PATH = Path("./NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt")

# # ---- Tunables ----
# NEGATION_SCOPE_TOKENS = 6
# CONTRAST_WEIGHT = 2.0
# LOW_CONFIDENCE_COVERAGE = 0.05

# # Stopword-skipping MWE matching limits
# MAX_PHRASE_CONTENT_LEN = 4    # max content tokens in a phrase key
# MAX_SPAN_TOKENS = 10          # max raw tokens spanned when searching (incl stopwords)

# # Rating polarity gating (optional)
# ENABLE_RATING_GATING = True
# DISAGREE_WEIGHT = 0.20        # try 0.10–0.30
# AGREE_WEIGHT = 1.00
# NEUTRAL_WEIGHT = 1.00
# VALENCE_EPS = 0.05            # treat tiny valence as neutral for gating / sign

# # Expressiveness boosts (affect segment weight only; keep small + capped)
# ENABLE_EXPRESSIVE_BOOSTS = True

# # punctuation
# PUNCT_EXCL_STEP = 0.10        # per '!' up to cap
# PUNCT_Q_STEP = 0.05           # per '?' up to cap
# PUNCT_MIXED_BONUS = 0.10      # if segment has both ! and ?
# PUNCT_CAP_BOOST = 0.30        # max additive boost from punctuation

# # emoji
# EMOJI_STEP = 0.10             # per emoji up to cap
# EMOJI_CAP_BOOST = 0.20

# # caps + elongation
# CAPS_STEP = 0.05              # per ALLCAPS word (len>=2) up to cap
# CAPS_CAP_BOOST = 0.20
# ELONG_STEP = 0.05             # per elongated token ("soooo") up to cap
# ELONG_CAP_BOOST = 0.20

# ---- Tunables ----
NEGATION_SCOPE_TOKENS = 6
CONTRAST_WEIGHT = 2.0
LOW_CONFIDENCE_COVERAGE = 0.05

# Stopword-skipping MWE matching limits
MAX_PHRASE_CONTENT_LEN = 4    # max content tokens in a phrase key
MAX_SPAN_TOKENS = 10          # max raw tokens spanned when searching (incl stopwords)

# Rating polarity gating (optional)
ENABLE_RATING_GATING = True
DISAGREE_WEIGHT = 0.20        # try 0.10–0.30
AGREE_WEIGHT = 1.00
NEUTRAL_WEIGHT = 1.00
VALENCE_EPS = 0.05            # treat tiny valence as neutral for gating / sign

# Expressiveness boosts (affect segment weight only)
ENABLE_EXPRESSIVE_BOOSTS = True

# ---------------------------------
# More aggressive punctuation tuning
# ---------------------------------
# Stronger per-mark boosts + higher caps.
# If you want even more, raise caps or add a "run length" bonus in code.
PUNCT_EXCL_STEP = 0.22        # per '!' (cap count separately in code)
PUNCT_Q_STEP = 0.12           # per '?' (questions also raise arousal)
PUNCT_MIXED_BONUS = 0.30      # '?!' or '!?' is strong arousal

# Optional: treat repeated punctuation as super-arousing (recommend: in code via regex)
# Example patterns: "!!+", "\?\?+", "!\?|\?!"
PUNCT_RUN_BONUS_STEP = 0.20   # per detected run (e.g., "!!!" counts as 1 run)
PUNCT_RUN_BONUS_CAP = 0.60

# Overall punctuation boost cap (additive; multiplier = 1 + total_boost)
PUNCT_CAP_BOOST = 1.20        # was 0.30 (this is the main "aggressive" change)

# -----------------------
# Emoji (slightly higher)
# -----------------------
EMOJI_STEP = 0.18             # per emoji up to cap
EMOJI_CAP_BOOST = 0.45

# -------------------------------
# Caps + elongation (more weight)
# -------------------------------
CAPS_STEP = 0.10              # per ALLCAPS word (len>=2)
CAPS_CAP_BOOST = 0.50

ELONG_STEP = 0.10             # per elongated token ("soooo")
ELONG_CAP_BOOST = 0.50

# Debug printing
PRINT_N_REVIEWS = 3
DEBUG_MAX_ITEMS_PER_SEG = 14

# ---- Regexes ----
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
CONTRAST_RE = re.compile(r"\b(but|however|though)\b", flags=re.IGNORECASE)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[A-Za-z0-9'\-]*[A-Za-z0-9]+)?|[.!?,;:]")

# caps/elongation (operate on raw segment text)
ALLCAPS_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
# elongated: any character repeated 3+ times (e.g., "soooo", "noooo")
ELONG_RE = re.compile(r"(.)\1{2,}")

PUNCT_STOP = {".", "!", "?", ",", ";", ":"}

# ---- Stopwords (conservative set; expand if needed) ----
STOPWORDS = {
    "of", "the", "a", "an", "to", "for", "in", "on", "at", "by", "with", "from",
    "is", "are", "was", "were", "be", "been", "being",
    "it", "this", "that", "these", "those",
    "my", "your", "our", "their", "his", "her",
    "and", "or",
}

# ---- Negation cues (includes quantifier negation) ----
NEGATION_CUES = {
    "not", "no", "never", "without", "hardly", "barely", "scarcely",
    "don't", "dont", "can't", "cant", "won't", "wont",
    "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
    "weren't", "werent", "didn't", "didnt", "doesn't", "doesnt",
    "couldn't", "couldnt", "shouldn't", "shouldnt", "wouldn't", "wouldnt",
    "none", "nothing", "nobody", "nowhere",
}


# -----------------------------
# Lexicon loading
# -----------------------------
def load_vad_lexicon(path: Path) -> Dict[str, Tuple[float, float]]:
    """Load lexicon as {term -> (V,A)}. Assumes V,A already in [-1,1]."""
    lex: Dict[str, Tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            term = row["term"].strip().lower()
            v = float(row["valence"])
            a = float(row["arousal"])
            lex[term] = (v, a)
    return lex


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def is_stopword(tok: str) -> bool:
    return tok in STOPWORDS


def is_punct(tok: str) -> bool:
    return tok in PUNCT_STOP


def intensity(V: float, A: float) -> float:
    return (V * V + A * A) ** 0.5


# -----------------------------
# Rating gating helpers
# -----------------------------
def rating_to_polarity(rating_original: Optional[float]) -> int:
    """
    -1 for negative (<=2), 0 for neutral (3 or missing), +1 for positive (>=4).
    """
    if rating_original is None:
        return 0
    try:
        r = float(rating_original)
    except Exception:
        return 0
    if r <= 2.0:
        return -1
    if r >= 4.0:
        return +1
    return 0


def polarity_gate(review_polarity: int, item_valence: float) -> float:
    """
    Soft gating multiplier.
    If review polarity is negative, positive items get downweighted, and vice versa.
    """
    if not ENABLE_RATING_GATING or review_polarity == 0:
        return 1.0

    if abs(item_valence) < VALENCE_EPS:
        return NEUTRAL_WEIGHT

    item_sign = 1 if item_valence > 0 else -1
    return AGREE_WEIGHT if item_sign == review_polarity else DISAGREE_WEIGHT


def valence_sign(v: float) -> int:
    """-1, 0, +1 with eps deadzone around 0."""
    if abs(v) < VALENCE_EPS:
        return 0
    return 1 if v > 0 else -1


# -----------------------------
# Expressiveness detection (punctuation, emoji, caps, elongation)
# -----------------------------
def count_emojis(text: str) -> int:
    """
    Simple unicode-range emoji detector. Counts codepoints in common emoji blocks.
    Not perfect, but works well enough for "boost arousal weight" logic.
    """
    n = 0
    for ch in text:
        cp = ord(ch)
        if (
            (0x1F300 <= cp <= 0x1F5FF) or
            (0x1F600 <= cp <= 0x1F64F) or
            (0x1F680 <= cp <= 0x1F6FF) or
            (0x1F900 <= cp <= 0x1F9FF) or
            (0x2600 <= cp <= 0x26FF)
        ):
            n += 1
    return n


def expressiveness_multiplier(seg_text: str) -> Tuple[float, Dict[str, float]]:
    """
    Returns (multiplier, breakdown_dict).
    Multiplier is 1 + capped additive boosts from:
      - punctuation, emoji, caps, elongation
    """
    if not ENABLE_EXPRESSIVE_BOOSTS or not seg_text:
        return 1.0, {"punct_boost": 0.0, "emoji_boost": 0.0, "caps_boost": 0.0, "elong_boost": 0.0}

    # punctuation
    num_excl = seg_text.count("!")
    num_q = seg_text.count("?")
    mixed = 1 if (num_excl > 0 and num_q > 0) else 0
    punct_boost = (PUNCT_EXCL_STEP * min(num_excl, 3)) + (PUNCT_Q_STEP * min(num_q, 3)) + (PUNCT_MIXED_BONUS if mixed else 0.0)
    punct_boost = min(punct_boost, PUNCT_CAP_BOOST)

    # emoji
    ecount = count_emojis(seg_text)
    emoji_boost = EMOJI_STEP * min(ecount, 3)
    emoji_boost = min(emoji_boost, EMOJI_CAP_BOOST)

    # caps
    caps_count = len(ALLCAPS_WORD_RE.findall(seg_text))
    caps_boost = CAPS_STEP * min(caps_count, 4)
    caps_boost = min(caps_boost, CAPS_CAP_BOOST)

    # elongation (count elongated tokens roughly by matches)
    elong_count = len(ELONG_RE.findall(seg_text))
    elong_boost = ELONG_STEP * min(elong_count, 4)
    elong_boost = min(elong_boost, ELONG_CAP_BOOST)

    total_boost = punct_boost + emoji_boost + caps_boost + elong_boost
    mult = 1.0 + total_boost
    return mult, {
        "punct_boost": punct_boost,
        "emoji_boost": emoji_boost,
        "caps_boost": caps_boost,
        "elong_boost": elong_boost,
    }


# -----------------------------
# Build phrase keys (content-token signatures) FROM LEXICON ONLY
# -----------------------------
def content_signature(tokens: List[str]) -> Tuple[str, ...]:
    """Keep content tokens only (exclude stopwords + punctuation)."""
    return tuple(t for t in tokens if (not is_punct(t)) and (not is_stopword(t)))


def build_phrase_map_from_lexicon(
    lexicon: Dict[str, Tuple[float, float]],
) -> Tuple[Dict[Tuple[str, ...], Tuple[float, float]], int]:
    """
    Build a phrase map keyed by content-signature tuples, derived ONLY from
    lexicon multi-word terms.
    """
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]] = {}
    max_len = 1

    for term, va in lexicon.items():
        if " " not in term:
            continue
        toks = term.split()
        sig = content_signature(toks)
        if len(sig) < 2:
            continue
        if len(sig) > MAX_PHRASE_CONTENT_LEN:
            continue

        phrase_map[sig] = va
        max_len = max(max_len, len(sig))

    return phrase_map, max_len


# -----------------------------
# Stopword-skipping MWE matching (clean + interpretable)
# -----------------------------
# Matched item structure for debugging:
# (surface_span, key_sig, V, A, content_len, raw_span_len, gate_mult)
MatchedItem = Tuple[str, Tuple[str, ...], float, float, int, int, float]


def total_content_tokens(tokens: List[str]) -> int:
    return sum(1 for t in tokens if (not is_punct(t)) and (not is_stopword(t)))


def match_at_i_stopword_skipping(
    tokens: List[str],
    i: int,
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]],
    max_phrase_len: int,
) -> Optional[Tuple[int, Tuple[str, Tuple[str, ...], float, float, int, int, float]]]:
    """
    Try to match the best (longest-content) phrase starting at index i, allowing stopwords in between.
    Returns (end_index_exclusive, raw_item_with_gate_placeholder) or None.
    """
    if i >= len(tokens):
        return None
    if is_punct(tokens[i]) or is_stopword(tokens[i]):
        return None

    content: List[str] = []
    best: Optional[Tuple[int, MatchedItem]] = None

    end_limit = min(len(tokens), i + MAX_SPAN_TOKENS)
    j = i
    while j < end_limit:
        tj = tokens[j]
        if is_punct(tj):
            break

        if not is_stopword(tj):
            content.append(tj)
            if len(content) > max_phrase_len:
                break

            sig = tuple(content)
            if sig in phrase_map:
                V, A = phrase_map[sig]
                surface = " ".join(tokens[i:j+1])
                item: MatchedItem = (surface, sig, V, A, len(sig), (j + 1 - i), 1.0)

                # choose longest-content match; if tie, choose longer surface span
                if best is None:
                    best = (j + 1, item)
                else:
                    _, best_item = best
                    if len(sig) > best_item[4] or (len(sig) == best_item[4] and (j + 1 - i) > best_item[5]):
                        best = (j + 1, item)

        j += 1

    return best


def match_items_stream(
    tokens: List[str],
    lexicon: Dict[str, Tuple[float, float]],
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]],
    max_phrase_len: int,
    review_polarity: int,
) -> Tuple[List[MatchedItem], int, int]:
    """
    Walk tokens, applying:
    - negation scope (flip unigram V)
    - stopword-skipping phrase match (phrases consume span; no double counting)
    - unigram fallback for content tokens (skip stopwords/punct)
    Coverage uses content-token counts (stopwords excluded).
    """
    total_ctok = total_content_tokens(tokens)
    matched_items: List[MatchedItem] = []

    neg_remaining = 0
    i = 0
    while i < len(tokens):
        t = tokens[i]

        if is_punct(t):
            neg_remaining = 0
            i += 1
            continue

        if t in NEGATION_CUES:
            neg_remaining = NEGATION_SCOPE_TOKENS
            i += 1
            continue

        # Try lexicon-derived phrase match starting at i
        m = match_at_i_stopword_skipping(tokens, i, phrase_map, max_phrase_len)
        if m is not None:
            end_j, item = m
            surface, sig, V, A, content_len, span_len, _ = item

            # Conservative phrase negation:
            contains_neg_word = any(w in NEGATION_CUES for w in sig)
            if neg_remaining > 0 and not contains_neg_word:
                V = -V

            gate = polarity_gate(review_polarity, V)
            matched_items.append((surface, sig, V, A, content_len, span_len, gate))

            # reduce neg scope by content tokens consumed (roughly)
            consumed_ctok = sum(
                1 for x in tokens[i:end_j] if (not is_punct(x)) and (not is_stopword(x))
            )
            if neg_remaining > 0:
                neg_remaining = max(0, neg_remaining - consumed_ctok)

            i = end_j
            continue

        # Unigram fallback (content tokens only)
        if (not is_stopword(t)) and (t in lexicon):
            V, A = lexicon[t]
            if neg_remaining > 0:
                V = -V
            gate = polarity_gate(review_polarity, V)
            matched_items.append((t, (t,), V, A, 1, 1, gate))
            if neg_remaining > 0:
                neg_remaining = max(0, neg_remaining - 1)

        # Move on
        if (not is_stopword(t)) and neg_remaining > 0:
            neg_remaining = max(0, neg_remaining - 1)

        i += 1

    matched_ctok = sum(item[4] for item in matched_items)  # sum content_len
    return matched_items, matched_ctok, total_ctok


# -----------------------------
# Segment scoring
# -----------------------------
def compute_clause_va(
    clause_text: str,
    lexicon: Dict[str, Tuple[float, float]],
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]],
    max_phrase_len: int,
    review_polarity: int,
) -> Tuple[Optional[float], Optional[float], int, int, List[MatchedItem]]:
    tokens = tokenize(clause_text)
    items, matched_ctok, total_ctok = match_items_stream(
        tokens, lexicon, phrase_map, max_phrase_len, review_polarity
    )

    if not items:
        return None, None, matched_ctok, total_ctok, items

    weights = []
    for _, _, V, A, _, _, gate in items:
        w = intensity(V, A) * gate
        weights.append(w)

    sum_w = sum(weights)
    if sum_w <= 0:
        return None, None, matched_ctok, total_ctok, items

    V_clause = sum(w * it[2] for w, it in zip(weights, items)) / sum_w
    A_clause = sum(w * it[3] for w, it in zip(weights, items)) / sum_w
    return V_clause, A_clause, matched_ctok, total_ctok, items


def compute_segment_va_with_contrast(
    seg_text: str,
    lexicon: Dict[str, Tuple[float, float]],
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]],
    max_phrase_len: int,
    review_polarity: int,
):
    parts = CONTRAST_RE.split(seg_text)
    if len(parts) >= 3:
        before = parts[0].strip()
        after = " ".join(parts[2:]).strip()

        V1, A1, m1, t1, items1 = compute_clause_va(before, lexicon, phrase_map, max_phrase_len, review_polarity)
        V2, A2, m2, t2, items2 = compute_clause_va(after,  lexicon, phrase_map, max_phrase_len, review_polarity)

        matched = m1 + m2
        total = t1 + t2

        if V1 is None and V2 is None:
            return None, None, matched, total, (items1, items2), True
        if V1 is None:
            return V2, A2, matched, total, (items1, items2), True
        if V2 is None:
            return V1, A1, matched, total, (items1, items2), True

        w1, w2 = 1.0, CONTRAST_WEIGHT
        V = (V1 * w1 + V2 * w2) / (w1 + w2)
        A = (A1 * w1 + A2 * w2) / (w1 + w2)
        return V, A, matched, total, (items1, items2), True

    V, A, matched, total, items = compute_clause_va(seg_text, lexicon, phrase_map, max_phrase_len, review_polarity)
    return V, A, matched, total, (items, []), False


# -----------------------------
# Review aggregation: Rating hint + dominant polarity + expressiveness boosts
# -----------------------------
def compute_review_vad_dominant_polarity(
    text: Optional[str],
    lexicon: Dict[str, Tuple[float, float]],
    phrase_map: Dict[Tuple[str, ...], Tuple[float, float]],
    max_phrase_len: int,
    review_polarity: int,
):
    if not text:
        return None, None, 0, 0, [], 0.0, 0.0, 0.0, 0, 0.0

    segments_raw = SENTENCE_SPLIT_RE.split(text.strip())
    seg_records: List[Dict[str, Any]] = []

    matched_total = 0
    token_total = 0

    # pools: (V_seg, A_seg, w_seg_gated)
    pos_pool: List[Tuple[float, float, float]] = []
    neg_pool: List[Tuple[float, float, float]] = []

    # optional: average expressiveness multiplier across contributing segments
    expr_sum_w = 0.0
    expr_sum = 0.0

    for seg in segments_raw:
        seg = seg.strip()
        if not seg:
            continue

        V_seg, A_seg, matched_i, total_i, items_pair, had_contrast = compute_segment_va_with_contrast(
            seg, lexicon, phrase_map, max_phrase_len, review_polarity
        )

        matched_total += matched_i
        token_total += total_i

        cov_i = (matched_i / total_i) if total_i else None
        inten_i = intensity(V_seg, A_seg) if (V_seg is not None and A_seg is not None) else None

        expr_mult, expr_parts = expressiveness_multiplier(seg)

        seg_records.append({
            "text": seg,
            "V": V_seg,
            "A": A_seg,
            "matched": matched_i,
            "total": total_i,
            "coverage": cov_i,
            "intensity": inten_i,
            "items_before": items_pair[0],
            "items_after": items_pair[1],
            "had_contrast": had_contrast,
            "expr_mult": expr_mult,
            "expr_parts": expr_parts,
        })

        if V_seg is None or A_seg is None or total_i <= 0:
            continue

        # Base segment weight: intensity * coverage
        w_base = (inten_i or 0.0) * (cov_i or 0.0)
        if w_base <= 0:
            continue

        # Expressiveness boosts (small, capped)
        w_expr = w_base * expr_mult

        # Rating hint at segment level: gate based on segment valence sign
        seg_gate = polarity_gate(review_polarity, V_seg)
        w_seg = w_expr * seg_gate
        if w_seg <= 0:
            continue

        # track average expressiveness of contributing segments (weighted)
        expr_sum += expr_mult * w_seg
        expr_sum_w += w_seg

        sgn = valence_sign(V_seg)
        if sgn > 0:
            pos_pool.append((V_seg, A_seg, w_seg))
        elif sgn < 0:
            neg_pool.append((V_seg, A_seg, w_seg))
        # neutral segments (|V|<eps) are ignored for dominance; still shown in debug

    pos_weight = sum(w for _, _, w in pos_pool)
    neg_weight = sum(w for _, _, w in neg_pool)

    denom = pos_weight + neg_weight
    if denom > 0:
        dominance_ratio = max(pos_weight, neg_weight) / denom
        conflict_score = 1.0 - (abs(pos_weight - neg_weight) / denom)  # 0 one-sided, 1 balanced
    else:
        dominance_ratio = 0.0
        conflict_score = 0.0

    # Choose dominant pool
    if pos_weight > neg_weight:
        dom = +1
        pool = pos_pool
    elif neg_weight > pos_weight:
        dom = -1
        pool = neg_pool
    else:
        dom = 0
        pool = pos_pool if pos_pool else neg_pool

    avg_expr_mult = (expr_sum / expr_sum_w) if expr_sum_w > 0 else 1.0

    if not pool:
        return None, None, matched_total, token_total, seg_records, pos_weight, neg_weight, conflict_score, dom, avg_expr_mult

    sum_w = sum(w for _, _, w in pool)
    if sum_w <= 0:
        return None, None, matched_total, token_total, seg_records, pos_weight, neg_weight, conflict_score, dom, avg_expr_mult

    V_review = sum(V * w for V, _, w in pool) / sum_w
    A_review = sum(A * w for _, A, w in pool) / sum_w

    return V_review, A_review, matched_total, token_total, seg_records, pos_weight, neg_weight, conflict_score, dom, avg_expr_mult


# -----------------------------
# DB helpers + debug printing
# -----------------------------
def get_reviews_columns(cur: sqlite3.Cursor) -> set[str]:
    cur.execute("PRAGMA table_info(reviews)")
    return {row[1] for row in cur.fetchall()}


def pick_three_review_pks(cur: sqlite3.Cursor) -> List[int]:
    cols = get_reviews_columns(cur)
    if "rating_original" in cols:
        cur.execute("""
            SELECT review_pk FROM reviews
            WHERE rating_original IS NOT NULL
            ORDER BY rating_original ASC
            LIMIT 1
        """)
        low = cur.fetchone()

        cur.execute("""
            SELECT review_pk FROM reviews
            WHERE rating_original IS NOT NULL
            ORDER BY ABS(rating_original - 3.0) ASC
            LIMIT 1
        """)
        mid = cur.fetchone()

        cur.execute("""
            SELECT review_pk FROM reviews
            WHERE rating_original IS NOT NULL
            ORDER BY rating_original DESC
            LIMIT 1
        """)
        high = cur.fetchone()

        pks = [x[0] for x in (low, mid, high) if x]
        if len(pks) == 3:
            return pks

    cur.execute("SELECT review_pk FROM reviews LIMIT 3")
    return [r[0] for r in cur.fetchall()]


def fmt_items(items: List[MatchedItem]) -> Iterable[str]:
    for surface, sig, V, A, content_len, span_len, gate in items[:DEBUG_MAX_ITEMS_PER_SEG]:
        extra = f" [gate={gate:.2f}]" if gate != 1.0 else ""
        yield f"        - {surface!r}  key={sig}  V={V:.3f} A={A:.3f}  (content={content_len}, span={span_len}){extra}"
    if len(items) > DEBUG_MAX_ITEMS_PER_SEG:
        yield f"        ... ({len(items) - DEBUG_MAX_ITEMS_PER_SEG} more)"


def print_breakdown(
    review_pk: int,
    content: str,
    V: Optional[float],
    A: Optional[float],
    matched: int,
    total: int,
    rating_original: Optional[float],
    rating_norm01: Optional[float],
    polarity: int,
    seg_records: List[Dict[str, Any]],
    pos_weight: float,
    neg_weight: float,
    conflict_score: float,
    dominance_polarity: int,
    avg_expr_mult: float,
) -> None:
    print("\n" + "=" * 100)
    print(f"Review PK: {review_pk}")
    print(f"Rating original: {rating_original} | rating_norm01: {rating_norm01} | polarity: {polarity}")
    print(f"Final VA: V={None if V is None else round(V, 4)}, A={None if A is None else round(A, 4)}")
    cov = (matched / total) if total else None
    print(f"Matched/Total (content tokens): {matched}/{total}  Coverage={None if cov is None else round(cov, 4)}")
    print(f"Dominant-polarity pooling: dom={dominance_polarity} (pos_w={pos_weight:.4f}, neg_w={neg_weight:.4f}) | conflict={conflict_score:.4f}")
    print(f"Avg expressiveness multiplier (contributing segments): {avg_expr_mult:.3f}")
    print("-" * 100)
    print("Content:")
    print(content)
    print("-" * 100)
    print("Segment breakdown:")

    for idx, s in enumerate(seg_records, start=1):
        seg_text = s["text"]
        V_seg, A_seg = s["V"], s["A"]
        matched_i, total_i = s["matched"], s["total"]
        cov_i, inten_i = s["coverage"], s["intensity"]
        had_contrast = s["had_contrast"]
        expr_mult = s.get("expr_mult", 1.0)
        expr_parts = s.get("expr_parts", {})

        print(f"\n  [{idx}] Segment: {seg_text}")
        print(
            f"      VA: {None if V_seg is None else round(V_seg, 4)}, {None if A_seg is None else round(A_seg, 4)}"
            f" | matched/total={matched_i}/{total_i}"
            f" | coverage={None if cov_i is None else round(cov_i, 4)}"
            f" | intensity={None if inten_i is None else round(inten_i, 4)}"
            f"{' | contrast-split' if had_contrast else ''}"
        )
        if ENABLE_EXPRESSIVE_BOOSTS:
            pb = expr_parts.get("punct_boost", 0.0)
            eb = expr_parts.get("emoji_boost", 0.0)
            cb = expr_parts.get("caps_boost", 0.0)
            lb = expr_parts.get("elong_boost", 0.0)
            print(f"      Expressiveness: mult={expr_mult:.3f}  (punct={pb:.2f}, emoji={eb:.2f}, caps={cb:.2f}, elong={lb:.2f})")

        before_items = s["items_before"] or []
        after_items = s["items_after"] or []

        if had_contrast:
            print("      Matched items (before contrast):")
            for line in fmt_items(before_items):
                print(line)
            print("      Matched items (after contrast, upweighted):")
            for line in fmt_items(after_items):
                print(line)
        else:
            print("      Matched items:")
            for line in fmt_items(before_items):
                print(line)


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    lexicon = load_vad_lexicon(LEXICON_PATH)
    phrase_map, max_phrase_len = build_phrase_map_from_lexicon(lexicon)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Drop + recreate table each run
    cur.execute("DROP TABLE IF EXISTS review_vad_dominant_polarity")
    cur.execute(
        """
        CREATE TABLE review_vad_dominant_polarity (
            review_pk           INTEGER PRIMARY KEY,
            valence             REAL,
            arousal             REAL,
            matched_tokens      INTEGER,
            total_tokens        INTEGER,
            coverage_review     REAL,
            low_confidence      INTEGER,
            rating_original     REAL,
            rating_norm01       REAL,
            rating_polarity     INTEGER,
            pos_weight          REAL,
            neg_weight          REAL,
            dominance_polarity  INTEGER,
            dominance_ratio     REAL,
            conflict_score      REAL,
            avg_expr_mult       REAL,
            FOREIGN KEY(review_pk) REFERENCES reviews(review_pk)
        )
        """
    )

    cols = get_reviews_columns(cur)
    if "rating_original" in cols:
        cur.execute("SELECT review_pk, content, rating_original FROM reviews")
        rows = cur.fetchall()
        rating_scale_max = 5.0
    elif "rating" in cols:
        cur.execute("SELECT review_pk, content, rating FROM reviews")
        rows = cur.fetchall()
        rating_scale_max = 5.0
    else:
        cur.execute("SELECT review_pk, content, NULL FROM reviews")
        rows = cur.fetchall()
        rating_scale_max = 5.0

    for pk, content, rating_orig in rows:
        polarity = rating_to_polarity(rating_orig)
        rating_norm01 = (rating_orig / rating_scale_max) if rating_orig is not None else None

        V, A, matched, total, seg_records, pos_w, neg_w, conflict, dom, avg_expr = compute_review_vad_dominant_polarity(
            content, lexicon, phrase_map, max_phrase_len, polarity
        )

        coverage_review = (matched / total) if total and total > 0 else None
        low_conf = 1 if (coverage_review is not None and coverage_review < LOW_CONFIDENCE_COVERAGE) else 0

        denom = (pos_w + neg_w)
        dominance_ratio = (max(pos_w, neg_w) / denom) if denom > 0 else 0.0

        cur.execute(
            """
            INSERT OR REPLACE INTO review_vad_dominant_polarity
                (review_pk, valence, arousal, matched_tokens, total_tokens,
                 coverage_review, low_confidence, rating_original, rating_norm01, rating_polarity,
                 pos_weight, neg_weight, dominance_polarity, dominance_ratio, conflict_score, avg_expr_mult)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (pk, V, A, matched, total, coverage_review, low_conf,
             rating_orig, rating_norm01, polarity,
             pos_w, neg_w, dom, dominance_ratio, conflict, avg_expr),
        )

    conn.commit()

    # Print 3 reviews and breakdown
    pks = pick_three_review_pks(cur)
    print(f"\nPrinting breakdown for {len(pks)} reviews: {pks}")

    for pk in pks:
        cur.execute("SELECT content FROM reviews WHERE review_pk = ?", (pk,))
        content = cur.fetchone()[0]

        cur.execute(
            """
            SELECT rating_original, rating_norm01, rating_polarity,
                   pos_weight, neg_weight, conflict_score, dominance_polarity, avg_expr_mult
            FROM review_vad_dominant_polarity
            WHERE review_pk = ?
            """,
            (pk,),
        )
        rrow = cur.fetchone()
        if rrow:
            rating_original, rating_norm01, polarity, pos_w, neg_w, conflict, dom, avg_expr = rrow
        else:
            rating_original, rating_norm01, polarity, pos_w, neg_w, conflict, dom, avg_expr = (None, None, 0, 0.0, 0.0, 0.0, 0, 1.0)

        # recompute with full debug records (so printed breakdown matches logic)
        V, A, matched, total, seg_records, pos_w2, neg_w2, conflict2, dom2, avg_expr2 = compute_review_vad_dominant_polarity(
            content, lexicon, phrase_map, max_phrase_len, polarity
        )

        print_breakdown(
            pk, content, V, A, matched, total,
            rating_original, rating_norm01, polarity,
            seg_records,
            pos_w2, neg_w2, conflict2, dom2, avg_expr2
        )

    conn.close()


if __name__ == "__main__":
    main()
