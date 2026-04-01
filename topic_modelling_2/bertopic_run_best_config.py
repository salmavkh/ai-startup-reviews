#!/usr/bin/env python3
"""
Run BERTopic with the current best config from search.

Default best config:
- UMAP n_neighbors=10
- HDBSCAN min_cluster_size=20
- HDBSCAN cluster_selection_method="eom"

Outputs:
- topic_info.csv
- doc_topics.csv
- final_bertopic.model
- summary.md
"""

import argparse
import os
import re
import sqlite3
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache")
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
import hdbscan
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP


HEADER_PREFIX_RE = re.compile(
    r"^\s*(from|subject|organization|lines|writes|article)\s*:",
    re.IGNORECASE,
)
MULTI_SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?]) +")


def clean_for_embedding(text: str, max_sentences: int) -> str:
    lines = text.split("\n")
    lines = [line for line in lines if not line.strip().startswith(">")]
    lines = [line for line in lines if not HEADER_PREFIX_RE.match(line)]
    text = " ".join(lines)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    text = re.sub(r"[!?]{3,}", "", text)

    sentences = SENTENCE_SPLIT_RE.split(text)
    sentences = [
        s.strip()
        for s in sentences
        if len(s.strip()) > 15 and not s.strip().isupper()
    ]
    return " ".join(sentences[:max_sentences]).strip()


def is_englishish(text: str, min_alpha_ratio: float = 0.55) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    letters = sum(("a" <= ch.lower() <= "z") for ch in text)
    spaces = text.count(" ")
    denom = max(1, len(text) - spaces)
    return (letters / denom) >= min_alpha_ratio


def load_reviews(db_path: str, min_len: int, limit: int) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT r.review_pk, r.startup_id, s.cluster, r.content
            FROM reviews r
            JOIN startups s ON s.startup_id = r.startup_id
            WHERE s.cluster IS NOT NULL
              AND r.content IS NOT NULL
              AND trim(r.content) <> ''
              AND length(r.content) >= ?
            ORDER BY r.review_date
            """,
            conn,
            params=[min_len],
        )
    finally:
        conn.close()

    if limit > 0 and len(df) > limit:
        df = df.sample(n=limit, random_state=42).sort_index()
    return df.reset_index(drop=True)


def prepare_docs(
    df: pd.DataFrame,
    max_sentences: int,
    english_only: bool,
) -> Tuple[List[str], List[int], List[int], List[int]]:
    docs: List[str] = []
    review_pks: List[int] = []
    startup_ids: List[int] = []
    clusters: List[int] = []

    for _, row in df.iterrows():
        text = clean_for_embedding(str(row["content"]), max_sentences=max_sentences)
        if not text:
            continue
        if english_only and not is_englishish(text):
            continue
        docs.append(text)
        review_pks.append(int(row["review_pk"]))
        startup_ids.append(int(row["startup_id"]))
        clusters.append(int(row["cluster"]))

    return docs, review_pks, startup_ids, clusters


def ensure_embeddings(
    docs: Sequence[str],
    embed_model: SentenceTransformer,
    cache_path: str,
    batch_size: int,
) -> np.ndarray:
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape[0] == len(docs):
            return arr
        print("[WARN] Existing embedding cache size mismatch, recomputing.")

    emb = embed_model.encode(list(docs), batch_size=batch_size, show_progress_bar=True)
    emb = np.asarray(emb)
    np.save(cache_path, emb)
    return emb


def coherence_cv_safe(model: BERTopic, docs: Sequence[str], top_k: int = 10) -> float:
    analyzer = CountVectorizer(stop_words="english", ngram_range=(1, 3)).build_analyzer()
    texts = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts)
    vocab = set(dictionary.token2id.keys())

    topic_ids = [int(t) for t in model.get_topic_info()["Topic"].tolist() if int(t) != -1]
    topic_words: List[List[str]] = []
    for tid in topic_ids:
        toks: List[str] = []
        for w, _ in (model.get_topic(tid) or [])[:top_k]:
            term = str(w).strip().lower()
            if not term:
                continue
            if term in vocab:
                toks.append(term)
            elif " " in term:
                parts = [p for p in term.split() if p in vocab]
                toks.extend(parts)

        if toks:
            # unique order-preserving
            seen = set()
            uniq = []
            for t in toks:
                if t not in seen:
                    seen.add(t)
                    uniq.append(t)
            topic_words.append(uniq)

    if not topic_words:
        return 0.0

    try:
        cm = CoherenceModel(
            topics=topic_words,
            texts=texts,
            dictionary=dictionary,
            coherence="c_v",
        )
        score = float(cm.get_coherence())
        if np.isnan(score):
            return 0.0
        return score
    except Exception:
        return 0.0


def topic_diversity(model: BERTopic, top_k: int = 10) -> float:
    topic_ids = [int(t) for t in model.get_topic_info()["Topic"].tolist() if int(t) != -1]
    terms: List[str] = []
    for tid in topic_ids:
        for w, _ in (model.get_topic(tid) or [])[:top_k]:
            s = str(w).strip().lower()
            if s:
                terms.append(s)
    if not terms:
        return 0.0
    return float(len(set(terms)) / len(terms))


def avg_max_probability(probs: np.ndarray | None) -> float:
    if probs is None:
        return 1.0
    if probs.ndim == 1:
        return float(np.mean(probs))
    return float(np.mean(np.max(probs, axis=1)))


def make_top_words(model: BERTopic, topic_id: int, top_n: int) -> str:
    words = model.get_topic(topic_id) or []
    out = [str(w).strip() for w, _ in words[:top_n] if str(w).strip()]
    return ", ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--out-dir", default="topic_modelling_2/best_config_output")
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="0 means use all rows")
    ap.add_argument("--max-sentences", type=int, default=5)
    ap.add_argument("--english-only", action="store_true")

    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--embedding-cache", default="")
    ap.add_argument("--embedding-batch-size", type=int, default=64)

    # Best config defaults from your search.
    ap.add_argument("--n-neighbors", type=int, default=10)
    ap.add_argument("--min-cluster-size", type=int, default=20)
    ap.add_argument("--cluster-method", choices=["eom", "leaf"], default="eom")
    ap.add_argument("--top-n-words", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("[INFO] Loading reviews...")
    df = load_reviews(args.db, min_len=args.min_len, limit=args.limit)
    print(f"[INFO] Loaded {len(df)} rows")

    docs, review_pks, startup_ids, clusters = prepare_docs(
        df=df,
        max_sentences=args.max_sentences,
        english_only=args.english_only,
    )
    print(f"[INFO] Docs after cleaning/filtering: {len(docs)}")
    if not docs:
        raise RuntimeError("No documents after cleaning/filtering.")

    print("[INFO] Loading embedding model...")
    try:
        embed_model = SentenceTransformer(
            args.embed_model,
            local_files_only=args.local_files_only,
        )
    except TypeError:
        embed_model = SentenceTransformer(args.embed_model)

    cache_path = args.embedding_cache.strip()
    if not cache_path:
        cache_path = os.path.join(args.out_dir, "embeddings.npy")
    cache_path = os.path.abspath(cache_path)
    print(f"[INFO] Building/loading embeddings -> {cache_path}")
    embeddings = ensure_embeddings(
        docs=docs,
        embed_model=embed_model,
        cache_path=cache_path,
        batch_size=args.embedding_batch_size,
    )
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    umap_model = UMAP(
        n_neighbors=args.n_neighbors,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        metric="euclidean",
        cluster_selection_method=args.cluster_method,
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 3),
    )

    topic_model = BERTopic(
        embedding_model=embed_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ClassTfidfTransformer(),
        representation_model=KeyBERTInspired(),
        top_n_words=args.top_n_words,
        calculate_probabilities=True,
        verbose=False,
    )

    print("[INFO] Fitting BERTopic with best config...")
    topics, probs = topic_model.fit_transform(docs, embeddings=embeddings)

    topic_count = len({int(t) for t in topics if int(t) != -1})
    outlier_rate = float(np.mean(np.array(topics) == -1))
    avg_prob = avg_max_probability(probs)
    diversity = topic_diversity(topic_model, top_k=10)
    coherence = coherence_cv_safe(topic_model, docs=docs, top_k=10)

    print(
        "[METRICS] "
        f"coherence_c_v={coherence:.3f} | "
        f"topic_diversity={diversity:.3f} | "
        f"outlier_rate={outlier_rate:.1%} | "
        f"avg_max_prob={avg_prob:.3f} | "
        f"topics={topic_count}"
    )

    info = topic_model.get_topic_info().copy()
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        rows.append(
            {
                "topic_id": tid,
                "size": int(r["Count"]),
                "top_words": make_top_words(topic_model, tid, args.top_n_words),
            }
        )
    topic_info_df = pd.DataFrame(rows)
    topic_info_csv = os.path.join(args.out_dir, "topic_info.csv")
    topic_info_df.to_csv(topic_info_csv, index=False)

    doc_rows = []
    for i, t in enumerate(topics):
        max_prob = float(np.max(probs[i])) if probs is not None and probs.ndim == 2 else 1.0
        doc_rows.append(
            {
                "review_pk": review_pks[i],
                "startup_id": startup_ids[i],
                "cluster": clusters[i],
                "topic_id": int(t),
                "max_probability": max_prob,
                "clean_text": docs[i],
            }
        )
    doc_topics_csv = os.path.join(args.out_dir, "doc_topics.csv")
    pd.DataFrame(doc_rows).to_csv(doc_topics_csv, index=False)

    model_path = os.path.join(args.out_dir, "final_bertopic.model")
    topic_model.save(
        model_path,
        serialization="safetensors",
        save_embedding_model=args.embed_model,
    )

    summary_path = os.path.join(args.out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(
            "# BERTopic Best Config Run\n\n"
            f"- reviews_used: **{len(docs)}**\n"
            f"- n_neighbors: **{args.n_neighbors}**\n"
            f"- min_cluster_size: **{args.min_cluster_size}**\n"
            f"- cluster_selection_method: **{args.cluster_method}**\n"
            f"- topic_count (excluding -1): **{topic_count}**\n"
            f"- coherence_c_v: **{coherence:.3f}**\n"
            f"- topic_diversity: **{diversity:.3f}**\n"
            f"- outlier_rate: **{outlier_rate:.1%}**\n"
            f"- avg_max_prob: **{avg_prob:.3f}**\n"
            f"- topic_info_csv: `{os.path.basename(topic_info_csv)}`\n"
            f"- doc_topics_csv: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model: `{os.path.basename(model_path)}`\n"
        )

    print(f"[INFO] topic_info -> {topic_info_csv}")
    print(f"[INFO] doc_topics -> {doc_topics_csv}")
    print(f"[INFO] model -> {model_path}")
    print(f"[INFO] summary -> {summary_path}")


if __name__ == "__main__":
    main()
