#!/usr/bin/env python3
"""
BERTopic + domain-adapted embeddings (startup reviews), Mac-safe.

What it does:
1) (Optional) Train a local SentenceTransformers embedding model on your corpus
   using MultipleNegativesRankingLoss (SimCSE-style positives via augmentation).
2) Run BERTopic discovery (no forced K during discovery),
   then optionally reduce/map to --n for reporting.
3) Print coherence(c_v)
4) Save:
   - output/topics.csv
   - output/doc_topics.csv
   - output/bertopic_model/   (BERTopic saved with safetensors)
   - summary.md

Key fixes vs your previous run:
- Adds --batch-size / --device / --max-seq-length to avoid MPS OOM
- Never tries to download a non-existent HF repo:
  Uses local adapted model folder if it exists; otherwise falls back to base model.

Typical usage:

# First run: train embeddings locally + run BERTopic
python bertopic_domain_adapt.py --train-embed --n 30 --batch-size 8 --max-seq-length 128

# Later runs: reuse adapted embeddings (no training)
python bertopic_domain_adapt.py --use-adapted --n 30

# Baseline run (no adapted embeddings)
python bertopic_domain_adapt.py --n 30
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import random
import re
import sqlite3
import string
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from bertopic import BERTopic
from umap import UMAP
import hdbscan

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS


# ============================================================
# Defaults
# ============================================================

BASE_MODEL_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"
ADAPTED_DIR_DEFAULT = "./emb_startup_v1"
OUTPUT_DIR_DEFAULT = "./output"


# ============================================================
# Text utils
# ============================================================

_ws_re = re.compile(r"\s+")
_punct_tbl = str.maketrans({c: " " for c in string.punctuation})


def normalize_for_dedupe(t: str) -> str:
    t = (t or "").strip().lower()
    t = t.translate(_punct_tbl)
    t = _ws_re.sub(" ", t).strip()
    return t


def augment_text_simple(text: str, drop_prob: float = 0.12, max_del_frac: float = 0.18) -> str:
    """Simple token dropout augmentation for SimCSE-ish positives."""
    text = (text or "").strip()
    if not text:
        return text
    toks = _ws_re.split(text)
    if len(toks) <= 5:
        return text

    max_del = max(1, int(len(toks) * max_del_frac))
    deleted = 0
    out = []
    for tok in toks:
        if deleted < max_del and random.random() < drop_prob:
            deleted += 1
            continue
        out.append(tok)

    if len(out) < 3:
        return text
    return " ".join(out).strip()


# ============================================================
# DB loading
# ============================================================

def load_reviews(db_path: str, min_len: int) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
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
    df = pd.read_sql_query(sql, conn, params=[min_len])
    conn.close()
    return df


def dedupe_df(df: pd.DataFrame, text_col: str = "content") -> pd.DataFrame:
    seen = set()
    keep = []
    for i, row in df.iterrows():
        norm = normalize_for_dedupe(str(row[text_col]))
        if not norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        keep.append(i)
    return df.loc[keep].reset_index(drop=True)


# ============================================================
# Stopwords / vectorizers (kept similar spirit)
# ============================================================

def load_company_stopwords(conn: sqlite3.Connection) -> set:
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


def build_stopwords(db_path: str) -> set:
    conn = sqlite3.connect(db_path)
    company_stop = load_company_stopwords(conn)
    conn.close()

    return set(ENGLISH_STOP_WORDS) | company_stop | {
        "app", "apps", "ai", "ai-powered", "update", "version", "issue", "problem",
        "bug", "fix", "fixed", "please", "thanks", "thank", "ok", "okay",
        "using", "use", "used", "make", "made", "works", "working",
        "really", "thing", "things", "cant", "cannot", "didnt", "doesnt", "dont",
        "im", "ive", "youre", "theyre", "also", "like", "very",
        "get", "got", "good", "great", "nice", "best", "etc"
    }


def build_vectorizer(stopwords: set) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=5,
    )


def build_coherence_analyzer(stopwords: set):
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
    )
    return vec.build_analyzer()


# ============================================================
# Coherence
# ============================================================

def compute_coherence(topic_model: BERTopic, docs: List[str], analyzer, top_n: int = 10) -> float:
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
        coherence="c_v",
    )
    return float(cm.get_coherence())


# ============================================================
# Embedding training
# ============================================================

def looks_like_local_st_model(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "modules.json"))


def train_embedding(
    docs: List[str],
    base_model: str,
    out_dir: str,
    device: str,
    batch_size: int,
    max_seq_length: int,
    epochs: int,
    seed: int,
    lr: float,
    warmup_ratio: float,
    max_train_examples: int,
) -> str:
    os.makedirs(out_dir, exist_ok=True)

    random.seed(seed)

    # Optionally cap examples for speed
    texts = docs
    if max_train_examples > 0 and len(texts) > max_train_examples:
        texts = random.sample(texts, k=max_train_examples)

    examples: List[InputExample] = []
    for t in texts:
        a = augment_text_simple(t)
        if a:
            examples.append(InputExample(texts=[t, a]))

    if len(examples) < 200:
        raise RuntimeError(f"Too few training examples ({len(examples)}). Increase corpus / reduce filters.")

    print("[INFO] Training domain-adapted embedding model")
    print(f"  base_model: {base_model}")
    print(f"  device: {device}  batch_size: {batch_size}  max_seq_length: {max_seq_length}")
    print(f"  epochs: {epochs}  lr: {lr}")
    print(f"  examples: {len(examples)}")
    print(f"  saving to: {out_dir}")

    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = max_seq_length

    train_loader = DataLoader(examples, shuffle=True, batch_size=batch_size, drop_last=True)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    warmup_steps = int(len(train_loader) * epochs * warmup_ratio)

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        output_path=out_dir,
        show_progress_bar=True,
    )

    print(f"[INFO] Saved adapted embedding model to: {out_dir}")
    return out_dir


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--n", type=int, default=30)

    ap.add_argument("--train-embed", action="store_true", help="Train and save adapted embeddings locally.")
    ap.add_argument("--use-adapted", action="store_true", help="Use existing local adapted embedding model folder.")

    ap.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    ap.add_argument("--adapted-dir", default=ADAPTED_DIR_DEFAULT)
    ap.add_argument("--output-dir", default=OUTPUT_DIR_DEFAULT)

    # Mac/MPS safety knobs
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seq-length", type=int, default=128)

    # Training hyperparams
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-train-examples", type=int, default=20000, help="0 = no cap")

    # Optional corpus cleanup
    ap.add_argument("--dedupe", action="store_true")

    # Keep your current clustering settings
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=100)

    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load docs
    df = load_reviews(args.db, args.min_len)
    print(f"[INFO] Loaded {len(df)} reviews (raw)")

    if args.dedupe:
        before = len(df)
        df = dedupe_df(df, "content")
        print(f"[INFO] Dedupe: {before} -> {len(df)}")

    docs = df["content"].astype(str).tolist()
    if not docs:
        raise RuntimeError("No docs after filtering.")

    # Stopwords / vectorizers
    stopwords = build_stopwords(args.db)
    vectorizer_model = build_vectorizer(stopwords)
    analyzer = build_coherence_analyzer(stopwords)

    # Train embeddings if requested
    if args.train_embed:
        train_embedding(
            docs=docs,
            base_model=args.base_model,
            out_dir=args.adapted_dir,
            device=args.device,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            max_train_examples=args.max_train_examples,
        )

    # Choose embedder
    if args.use_adapted:
        if not looks_like_local_st_model(args.adapted_dir):
            raise RuntimeError(
                f"Adapted model folder not found or invalid: {args.adapted_dir}\n"
                f"Run with --train-embed first."
            )
        embedder = SentenceTransformer(args.adapted_dir, device=args.device)
        embedder.max_seq_length = args.max_seq_length
        embed_ref_for_save = args.adapted_dir
        print(f"[INFO] Using adapted embeddings from: {args.adapted_dir}")
    else:
        embedder = SentenceTransformer(args.base_model, device=args.device)
        embedder.max_seq_length = args.max_seq_length
        embed_ref_for_save = args.base_model
        print(f"[INFO] Using base embeddings: {args.base_model}")

    # BERTopic discovery (no forced K)
    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42),
        hdbscan_model=hdbscan.HDBSCAN(
            min_cluster_size=args.hdbscan_min_cluster_size,
            min_samples=None,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        ),
        vectorizer_model=vectorizer_model,
        top_n_words=12,
        calculate_probabilities=True,
        verbose=False,
    )

    topics, probs = topic_model.fit_transform(docs)

    info_discovery = topic_model.get_topic_info()
    discovered = [int(t) for t in info_discovery["Topic"].tolist() if int(t) != -1]
    print(f"[INFO] Discovered topics (excluding -1): {len(discovered)}")

    # Reduce/map to N for reporting
    if args.n > 0:
        try:
            topic_model = topic_model.reduce_topics(docs, nr_topics=args.n)
        except TypeError:
            # Older versions compatibility
            topic_model.reduce_topics(docs, nr_topics=args.n)

        topics, probs = topic_model.transform(docs)

    info = topic_model.get_topic_info()
    reported = [int(t) for t in info["Topic"].tolist() if int(t) != -1]
    print(f"[INFO] Reporting topics (excluding -1): {len(reported)}")

    # Coherence
    coherence = compute_coherence(topic_model, docs, analyzer, top_n=10)
    print(f"[INFO] coherence(c_v) = {coherence:.3f}")

    # Save topics CSV
    topics_csv = os.path.join(args.output_dir, "topics.csv")
    info.to_csv(topics_csv, index=False)

    # Save doc-topics CSV
    probs_max = [float(p.max()) for p in probs] if probs is not None else [1.0] * len(topics)
    doc_topics_df = pd.DataFrame({
        "review_pk": df["review_pk"].astype(int).tolist(),
        "topic_id": [int(t) for t in topics],
        "probability": probs_max,
    })
    doc_topics_csv = os.path.join(args.output_dir, "doc_topics.csv")
    doc_topics_df.to_csv(doc_topics_csv, index=False)

    # Save BERTopic model
    model_dir = os.path.join(args.output_dir, "bertopic_model")
    topic_model.save(
        model_dir,
        serialization="safetensors",
        save_embedding_model=embed_ref_for_save,
    )

    # Summary
    summary_path = os.path.join(args.output_dir, "summary.md")
    with open(summary_path, "w") as f:
        f.write(
            "# BERTopic — Domain Adapted\n\n"
            f"- Reviews used: **{len(df)}**\n"
            f"- Dedupe: **{bool(args.dedupe)}**\n"
            f"- Base model: **{args.base_model}**\n"
            f"- Adapted dir: **{args.adapted_dir}**\n"
            f"- Using adapted: **{bool(args.use_adapted)}**\n"
            f"- Device: **{args.device}**\n"
            f"- Batch size (train): **{args.batch_size}**\n"
            f"- Max seq length: **{args.max_seq_length}**\n"
            f"- Topics discovered (excl. -1): **{len(discovered)}**\n"
            f"- Topics reported (excl. -1): **{len(reported)}**\n"
            f"- nr_topics (reporting): **{args.n}**\n"
            f"- coherence (c_v): **{coherence:.3f}**\n"
            f"- topics CSV: `{os.path.basename(topics_csv)}`\n"
            f"- doc-topics CSV: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model dir: `{os.path.basename(model_dir)}`\n"
        )

    print(f"[DONE] Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()