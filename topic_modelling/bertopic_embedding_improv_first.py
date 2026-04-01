#!/usr/bin/env python3
"""
Domain-adapted BERTopic pipeline (startup-review domain adaptation).

Practical path implemented:
1) Prepare corpus (English-ish filter, dedupe, remove short/noisy)
2) Adapt embeddings to your domain (startup reviews) via contrastive fine-tuning
   - sentence-transformers
   - MultipleNegativesRankingLoss
   - Positives = (review, augmented(review))  (SimCSE-style)
   - Negatives = in-batch negatives (default behavior of MultipleNegativesRankingLoss)
3) Save adapted embedding model as: emb_startup_v1 (or your chosen name)
4) Plug adapted embeddings into BERTopic
5) Keep everything else the same:
   - print coherence(c_v)
   - save BERTopic model (safetensors)
   - output topics CSV + doc-topics CSV + summary.md

Outputs:
- topics_all_n<N>.csv      → topic_id, size, top_words, coherence_c_v
- doc_topics_all_n<N>.csv  → review_pk, topic_id, probability
- bertopic_all_n<N>.model  → saved BERTopic model
- summary.md               → short run summary

Install:
  pip install bertopic sentence-transformers umap-learn hdbscan gensim pandas numpy scikit-learn safetensors

Optional (better language filtering):
  pip install langdetect

Examples:
  # Train embeddings + run BERTopic, reduce to 30 for reporting
  python domain_adapt_bertopic.py --db ../db/reviews.sqlite --n 30 --train-embed --embed-out emb_startup_v1

  # Reuse existing adapted embeddings
  python domain_adapt_bertopic.py --db ../db/reviews.sqlite --n 30 --embed-model emb_startup_v1
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import random
import re
import sqlite3
import string
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader

from umap import UMAP
import hdbscan

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer,
    ENGLISH_STOP_WORDS,
)

# ----------------------- Load company names -----------------------
def load_company_stopwords(conn: sqlite3.Connection) -> set:
    """
    Load all startup names and generate stopword variants.
    Example:
        "OpenAI" → openai
        "Waymo AI" → waymo, ai, waymoai
    """
    df = pd.read_sql_query("SELECT name FROM startups WHERE name IS NOT NULL", conn)
    company_words = set()

    for name in df["name"].astype(str):
        name = name.strip().lower()
        if not name:
            continue

        company_words.add(name)

        parts = name.replace("-", " ").replace("_", " ").replace("/", " ").split()
        for p in parts:
            if len(p) >= 3:
                company_words.add(p)

        company_words.add("".join(parts))

    print(f"[INFO] Loaded {len(company_words)} company stopwords")
    return company_words

# ----------------------- Stopwords -----------------------
def build_stopwords(conn: sqlite3.Connection) -> set:
    company_stop = load_company_stopwords(conn)
    CUSTOM_STOP = set(ENGLISH_STOP_WORDS) | company_stop | {
        "app","apps","ai","ai-powered","update","version","issue","problem",
        "bug","fix","fixed","please","thanks","thank","ok","okay",
        "using","use","used","make","made","works","working",
        "really","thing","things","cant","cannot","didnt","doesnt","dont",
        "im","ive","youre","theyre","also","like","very",
        "get","got","good","great","nice","best","etc"
    }
    return CUSTOM_STOP

# ----------------------- Vectorizers -----------------------
def build_vectorizer(stopwords: set) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1,2),
        min_df=5
    )

def build_coherence_analyzer(stopwords: set):
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1,1)  # coherence uses unigram token lists
    )
    return vec.build_analyzer()

# ----------------------- DB loader -----------------------
def load_reviews(conn: sqlite3.Connection, min_len: int) -> pd.DataFrame:
    sql = """
    SELECT r.review_pk, r.content
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster IS NOT NULL
      AND r.content IS NOT NULL
      AND trim(r.content) <> ''
      AND length(r.content) >= ?
    ORDER BY r.review_date
    """
    return pd.read_sql_query(sql, conn, params=[min_len])

def load_reviews_with_startup(conn: sqlite3.Connection, min_len: int) -> pd.DataFrame:
    """
    For embedding adaptation, we optionally keep startup_id for potential future pairing strategies.
    Current training uses (text, augmented(text)) pairs, so startup_id isn't required,
    but keeping it makes it easy to extend later.
    """
    sql = """
    SELECT r.review_pk, r.startup_id, r.content
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster IS NOT NULL
      AND r.content IS NOT NULL
      AND trim(r.content) <> ''
      AND length(r.content) >= ?
    ORDER BY r.review_date
    """
    return pd.read_sql_query(sql, conn, params=[min_len])

# ----------------------- Topic reduction (BERTopic version-safe) -----------------------
def reduce_topics_compat(model: BERTopic, docs, topics, probs, target_k: int):
    try:
        model = model.reduce_topics(docs, topics=topics, probabilities=probs, nr_topics=target_k)
    except TypeError:
        try:
            out = model.reduce_topics(docs, nr_topics=target_k)
            if isinstance(out, tuple):
                model = out[0]
        except TypeError:
            model = model.reduce_topics(docs, topics, probs, target_k)

    topics, probs = model.transform(docs)
    return model, topics, probs

# ----------------------- Output helpers -----------------------
def clean_top_words(word_tuples, top_n: int, stopwords: set) -> str:
    out = []
    for pair in (word_tuples or []):
        if not isinstance(pair, (list, tuple)) or len(pair) < 1:
            continue
        w: Any = pair[0]
        if not isinstance(w, str):
            w = str(w)
        w = w.strip()
        if not w:
            continue
        if w.lower() in stopwords:
            continue
        out.append(w)
    return ", ".join(out[:top_n])

def compute_coherence(topic_model: BERTopic, docs: List[str], analyzer, top_n: int) -> float:
    texts_tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts_tokens)

    topic_ids = topic_model.get_topic_info()["Topic"].tolist()
    topic_words = []

    for t in topic_ids:
        if int(t) == -1:
            continue
        words = topic_model.get_topic(int(t)) or []
        toks = []
        for w, _ in words[:top_n]:
            s = str(w).strip().lower()
            if not s or " " in s:
                continue
            toks.append(s)
        if toks:
            topic_words.append(toks)

    if not topic_words:
        return float("nan")

    cm = CoherenceModel(
        topics=topic_words,
        texts=texts_tokens,
        dictionary=dictionary,
        coherence="c_v"
    )
    return float(cm.get_coherence())

# ----------------------- Corpus prep (dedupe + English-ish filter) -----------------------
_ws_re = re.compile(r"\s+")
_punct_tbl = str.maketrans({c: " " for c in string.punctuation})

def normalize_text_for_dedupe(t: str) -> str:
    t = (t or "").strip().lower()
    t = t.translate(_punct_tbl)
    t = _ws_re.sub(" ", t).strip()
    return t

def is_englishish_heuristic(t: str, min_alpha_ratio: float = 0.55) -> bool:
    """
    Lightweight filter when you don't want extra deps.
    Keeps texts with a decent ratio of [a-z] letters.
    """
    t = (t or "").strip()
    if not t:
        return False
    letters = sum(("a" <= ch.lower() <= "z") for ch in t)
    spaces = t.count(" ")
    denom = max(1, len(t) - spaces)
    return (letters / denom) >= min_alpha_ratio

def filter_english_only(texts: List[str], use_langdetect: bool = False) -> List[str]:
    if not use_langdetect:
        return [t for t in texts if is_englishish_heuristic(t)]

    try:
        from langdetect import detect  # type: ignore
    except Exception:
        print("[WARN] langdetect not available; falling back to heuristic English filter.")
        return [t for t in texts if is_englishish_heuristic(t)]

    out = []
    for t in texts:
        try:
            if detect(t) == "en":
                out.append(t)
        except Exception:
            # if detection fails, drop it
            continue
    return out

def dedupe_texts(df: pd.DataFrame, text_col: str = "content") -> pd.DataFrame:
    seen = set()
    keep_rows = []
    for i, row in df.iterrows():
        norm = normalize_text_for_dedupe(str(row[text_col]))
        if not norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        keep_rows.append(i)
    return df.loc[keep_rows].reset_index(drop=True)

# ----------------------- Text augmentation (for positive pairs) -----------------------
def augment_text_simple(text: str, drop_prob: float = 0.1, max_del_frac: float = 0.15) -> str:
    """
    Simple augmentation:
    - lower noise: random token dropout
    - light normalization of whitespace
    (Keeps semantics mostly intact; good enough for SimCSE-ish positives.)
    """
    text = (text or "").strip()
    if not text:
        return text

    # tokenize on whitespace
    toks = _ws_re.split(text)
    if len(toks) <= 4:
        return text

    out = []
    max_del = max(1, int(len(toks) * max_del_frac))
    deleted = 0
    for tok in toks:
        if deleted < max_del and random.random() < drop_prob:
            deleted += 1
            continue
        out.append(tok)

    if len(out) < 3:
        return text

    aug = " ".join(out)
    aug = _ws_re.sub(" ", aug).strip()
    return aug

# ----------------------- Embedding adaptation -----------------------
def build_training_examples(texts: List[str], seed: int, max_examples: int) -> List[InputExample]:
    random.seed(seed)
    examples: List[InputExample] = []

    # sample if needed for speed
    if max_examples > 0 and len(texts) > max_examples:
        texts = random.sample(texts, k=max_examples)

    for t in texts:
        a = augment_text_simple(t)
        if not a or a == t:
            # ensure not identical too often; still okay, but try again once
            a2 = augment_text_simple(t, drop_prob=0.2, max_del_frac=0.25)
            a = a2 if a2 and a2 != t else a

        examples.append(InputExample(texts=[t, a]))

    return examples

def fine_tune_embedding_model(
    base_model: str,
    corpus_texts: List[str],
    output_dir: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    warmup_ratio: float,
    max_train_examples: int,
    eval_split: float,
) -> str:
    """
    Contrastive fine-tuning with MultipleNegativesRankingLoss.
    Positives = (review, augmented(review)); negatives = in-batch.
    Saves to output_dir and returns that path.
    """
    os.makedirs(output_dir, exist_ok=True)

    model = SentenceTransformer(base_model)

    examples = build_training_examples(corpus_texts, seed=seed, max_examples=max_train_examples)
    if len(examples) < 100:
        raise RuntimeError(f"Too few training examples after filtering ({len(examples)}).")

    # split for a quick sanity eval
    rng = np.random.default_rng(seed)
    idx = np.arange(len(examples))
    rng.shuffle(idx)
    split = int(len(idx) * (1.0 - eval_split))
    train_idx = idx[:split]
    eval_idx = idx[split:] if split < len(idx) else idx[: min(200, len(idx))]

    train_samples = [examples[i] for i in train_idx]
    eval_samples = [examples[i] for i in eval_idx]

    train_loader = DataLoader(train_samples, shuffle=True, batch_size=batch_size, drop_last=True)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    evaluator = None
    # Build a small similarity evaluator (pair similarity should be high)
    try:
        s1 = [ex.texts[0] for ex in eval_samples[:1000]]
        s2 = [ex.texts[1] for ex in eval_samples[:1000]]
        scores = [1.0] * len(s1)
        evaluator = EmbeddingSimilarityEvaluator(s1, s2, scores, name="startup_simcse_eval")
    except Exception:
        evaluator = None

    warmup_steps = int(len(train_loader) * epochs * warmup_ratio)

    print("[INFO] Embedding fine-tuning")
    print(f"  base_model: {base_model}")
    print(f"  train_examples: {len(train_samples)}  eval_examples: {len(eval_samples)}")
    print(f"  epochs: {epochs}  batch_size: {batch_size}  lr: {lr}  warmup_steps: {warmup_steps}")
    print(f"  saving to: {output_dir}")

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        evaluator=evaluator,
        evaluation_steps=max(200, len(train_loader) // 2) if evaluator is not None else 0,
        output_path=output_dir,
        show_progress_bar=True,
    )

    return output_dir

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser()

    # data + outputs
    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--n", type=int, default=30, help="nr_topics after reduction/map for reporting (0 = no reduction)")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--out-root", default="bertopic_all_clusters")
    ap.add_argument("--top-n-words", type=int, default=12)

    # clustering (kept the same)
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=100)

    # embedding choices
    ap.add_argument(
        "--base-sent-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Base sentence model for domain adaptation (e.g., sentence-transformers/all-MiniLM-L6-v2 or BAAI/bge-small-en-v1.5)",
    )
    ap.add_argument(
        "--embed-model",
        default="emb_startup_v1",
        help="Embedding model to use for BERTopic. If --train-embed is set, this becomes the output dir for the adapted model.",
    )
    ap.add_argument("--train-embed", action="store_true", help="Fine-tune embeddings on the corpus before running BERTopic.")
    ap.add_argument("--embed-out", default=None, help="Optional explicit output dir for adapted embedding model (overrides --embed-model).")

    # corpus prep
    ap.add_argument("--english-only", action="store_true", help="Filter to English-only (heuristic unless --use-langdetect).")
    ap.add_argument("--use-langdetect", action="store_true", help="Use langdetect for English-only filtering (optional dep).")
    ap.add_argument("--dedupe", action="store_true", help="Deduplicate texts (exact after normalization).")

    # embedding training hyperparams
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-train-examples", type=int, default=20000, help="Cap training pairs for speed (0 = no cap).")
    ap.add_argument("--eval-split", type=float, default=0.02, help="Fraction reserved for quick eval sanity check.")

    args = ap.parse_args()

    # Output folder behavior (same spirit as before)
    if args.n > 0:
        out_dir = f"{args.out_root}_n{args.n}"
    else:
        out_dir = "bertopic_undefined_n_topics"
    os.makedirs(out_dir, exist_ok=True)

    conn = sqlite3.connect(args.db)

    # stopwords & vectorizers (same)
    stopwords = build_stopwords(conn)
    vectorizer_model = build_vectorizer(stopwords)
    analyzer = build_coherence_analyzer(stopwords)

    # --------- load corpus ----------
    df = load_reviews_with_startup(conn, args.min_len)
    print(f"[INFO] Loaded {len(df)} reviews (raw)")

    if args.dedupe:
        before = len(df)
        df = dedupe_texts(df, text_col="content")
        print(f"[INFO] Dedupe: {before} -> {len(df)}")

    docs = df["content"].astype(str).tolist()

    if args.english_only:
        before = len(docs)
        docs = filter_english_only(docs, use_langdetect=args.use_langdetect)
        print(f"[INFO] English-only: {before} -> {len(docs)}")

        # keep df aligned with docs by filtering df too (simple: re-filter by index via normalized set)
        # safer approach: rebuild df from docs
        df = df.iloc[:len(docs)].copy() if len(df) >= len(docs) else df.copy()
        df["content"] = docs

    if not docs:
        raise RuntimeError("No documents available after filtering.")

    # --------- domain adapt embeddings ----------
    adapted_embed_path = args.embed_out or args.embed_model

    if args.train_embed:
        adapted_embed_path = fine_tune_embedding_model(
            base_model=args.base_sent_model,
            corpus_texts=docs,
            output_dir=adapted_embed_path,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            max_train_examples=args.max_train_examples,
            eval_split=args.eval_split,
        )
        print(f"[INFO] Adapted embedding model saved: {adapted_embed_path}")

    # --------- BERTopic discovery (no forced K) ----------
    embedder = SentenceTransformer(adapted_embed_path)

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42
    )

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.hdbscan_min_cluster_size,
        min_samples=None,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True
    )

    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=args.top_n_words,
        calculate_probabilities=True,
        verbose=False
    )

    topics, probs = topic_model.fit_transform(docs)

    info_discovery = topic_model.get_topic_info()
    discovered_topic_ids = [int(t) for t in info_discovery["Topic"].tolist() if int(t) != -1]
    print(f"[INFO] Discovered topics (excluding -1): {len(discovered_topic_ids)}")

    # --------- Reduce/map to N for reporting ----------
    if args.n > 0:
        topic_model, topics, probs = reduce_topics_compat(topic_model, docs, topics, probs, args.n)

    info = topic_model.get_topic_info()
    topic_ids = [int(t) for t in info["Topic"].tolist() if int(t) != -1]
    print(f"[INFO] Reporting topics (excluding -1): {len(topic_ids)}")

    # --------- coherence ----------
    coherence = compute_coherence(topic_model, docs, analyzer, top_n=10)
    print(f"[INFO] coherence(c_v) = {coherence:.3f}")

    # --------- topics CSV ----------
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        size = int(r["Count"])
        top_words = clean_top_words(topic_model.get_topic(tid), args.top_n_words, stopwords)
        rows.append({"topic_id": tid, "size": size, "top_words": top_words})

    topics_df = pd.DataFrame(rows)
    topics_df["coherence_c_v"] = coherence
    topics_csv = os.path.join(out_dir, f"topics_all_n{args.n}.csv")
    topics_df.to_csv(topics_csv, index=False)

    # --------- doc-topics CSV ----------
    best = []
    for i, t in enumerate(topics):
        p = float(probs[i].max()) if probs is not None else 1.0
        best.append({
            "review_pk": int(df.iloc[i]["review_pk"]),
            "topic_id": int(t),
            "probability": p
        })
    doc_topics_csv = os.path.join(out_dir, f"doc_topics_all_n{args.n}.csv")
    pd.DataFrame(best).to_csv(doc_topics_csv, index=False)

    # --------- save model (keep same behavior: save embedding model path) ----------
    model_path = os.path.join(out_dir, f"bertopic_all_n{args.n}.model")
    topic_model.save(
        model_path,
        serialization="safetensors",
        save_embedding_model=adapted_embed_path
    )

    # --------- summary ----------
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(
            "# BERTopic — All Clusters (Domain Adapted)\n\n"
            f"- Reviews used (after filters): **{len(docs)}**\n"
            f"- Dedupe: **{bool(args.dedupe)}**\n"
            f"- English-only: **{bool(args.english_only)}** (langdetect={bool(args.use_langdetect)})\n"
            f"- Base embedding model: **{args.base_sent_model}**\n"
            f"- Adapted embedding used: **{adapted_embed_path}**\n"
            f"- Topics discovered (excl. -1): **{len(discovered_topic_ids)}**\n"
            f"- nr_topics (reduction/map for reporting): **{args.n}**\n"
            f"- Topics reported (excl. -1): **{len(topic_ids)}**\n"
            f"- coherence (c_v): **{coherence:.3f}**\n"
            f"- topics CSV: `{os.path.basename(topics_csv)}`\n"
            f"- doc-topics CSV: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model: `{os.path.basename(model_path)}`\n"
        )

    print(f"[DONE] Wrote outputs to: {out_dir}")

if __name__ == "__main__":
    main()