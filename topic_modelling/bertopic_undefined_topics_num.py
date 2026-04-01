#!/usr/bin/env python3
"""
BERTopic on ALL reviews across ALL clusters, excluding company names automatically.

Adds outputs (like your earlier scripts):
- topics_all_n<N>.csv      → topic_id, size, top_words, coherence_c_v
- doc_topics_all_n<N>.csv  → review_pk, topic_id, probability
- bertopic_all_n<N>.model  → saved BERTopic model
- summary.md               → short run summary

Key behavior:
- Do NOT force N during discovery.
- Discover many topics first, then (optionally) reduce/map to N for reporting.
  If you force N early, you suppress emerging themes.

Output folder:
- If --n > 0:   ./bertopic_all_clusters_n<N>/
- If --n == 0:  ./bertopic_undefined_n_topics/   (created if missing)

Install:
  pip install bertopic sentence-transformers umap-learn hdbscan gensim pandas numpy scikit-learn safetensors
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import sqlite3
from typing import Any, List
import pandas as pd

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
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

        # full name
        company_words.add(name)

        # split tokens
        parts = name.replace("-", " ").replace("_", " ").replace("/", " ").split()
        for p in parts:
            if len(p) >= 3:
                company_words.add(p)

        # concatenated
        company_words.add("".join(parts))

    print(f"[INFO] Loaded {len(company_words)} company stopwords")
    return company_words

# ----------------------- Build stopwords -----------------------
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

# ----------------------- Reduce topics (BERTopic version-safe) -----------------------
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

# ----------------------- Helpers for clean output -----------------------
def clean_top_words(word_tuples, top_n: int, stopwords: set) -> str:
    """
    Convert BERTopic topic tuples -> comma-separated words.
    Drops stopwords and empty tokens; keeps order; keeps bigrams (since ngram_range=(1,2)).
    """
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
    """
    Overall c_v coherence (excluding outlier topic -1).
    Uses unigram tokens from analyzer(docs).
    """
    texts_tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts_tokens)

    topic_ids = topic_model.get_topic_info()["Topic"].tolist()
    topic_words = []

    for t in topic_ids:
        if int(t) == -1:
            continue
        words = topic_model.get_topic(int(t)) or []
        # for coherence, use only unigrams (filter any "a b" bigrams)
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

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--n", type=int, default=10, help="nr_topics after reduction/map for reporting (0 = no reduction)")
    ap.add_argument("--min-len", type=int, default=5)

    # default updated to what you want to save as well
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")

    ap.add_argument("--out-root", default="bertopic_all_clusters")
    ap.add_argument("--top-n-words", type=int, default=12)

    # keep your current clustering settings
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=100)
    args = ap.parse_args()

    # If n==0 (no reduction), use the "undefined topic count" folder name
    if args.n > 0:
        out_dir = f"{args.out_root}_n{args.n}"
    else:
        out_dir = "bertopic_undefined_n_topics"
    os.makedirs(out_dir, exist_ok=True)

    conn = sqlite3.connect(args.db)

    stopwords = build_stopwords(conn)
    vectorizer_model = build_vectorizer(stopwords)
    analyzer = build_coherence_analyzer(stopwords)

    df = load_reviews(conn, args.min_len)
    docs = df["content"].astype(str).tolist()
    print(f"[INFO] Loaded {len(docs)} reviews")

    embedder = SentenceTransformer(args.embed_model)

    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.hdbscan_min_cluster_size,
        min_samples=None,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True
    )

    # IMPORTANT: do NOT force a fixed number of topics during discovery.
    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=args.top_n_words,
        calculate_probabilities=True,
        verbose=False
    )

    # --------- DISCOVERY (no forced K) ----------
    topics, probs = topic_model.fit_transform(docs)

    info_discovery = topic_model.get_topic_info()
    discovered_topic_ids = [int(t) for t in info_discovery["Topic"].tolist() if int(t) != -1]
    print(f"[INFO] Discovered topics (excluding -1): {len(discovered_topic_ids)}")

    # --------- REDUCE/MAP FOR REPORTING ----------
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
        best.append({"review_pk": int(df.iloc[i]["review_pk"]), "topic_id": int(t), "probability": p})
    doc_topics_csv = os.path.join(out_dir, f"doc_topics_all_n{args.n}.csv")
    pd.DataFrame(best).to_csv(doc_topics_csv, index=False)

    # --------- save model ----------
    model_path = os.path.join(out_dir, f"bertopic_all_n{args.n}.model")
    topic_model.save(
        model_path,
        serialization="safetensors",
        save_embedding_model=args.embed_model  # <- per your request
    )

    # --------- summary ----------
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(
            "# BERTopic — All Clusters\n\n"
            f"- Reviews used: **{len(df)}**\n"
            f"- Topics discovered (excl. -1): **{len(discovered_topic_ids)}**\n"
            f"- nr_topics (reduction/map for reporting): **{args.n}**\n"
            f"- Topics reported (excl. -1): **{len(topic_ids)}**\n"
            f"- coherence (c_v): **{coherence:.3f}**\n"
            f"- embed model saved: **{args.embed_model}**\n"
            f"- topics CSV: `{os.path.basename(topics_csv)}`\n"
            f"- doc-topics CSV: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model: `{os.path.basename(model_path)}`\n"
        )

    print(f"[DONE] Wrote outputs to: {out_dir}")

if __name__ == "__main__":
    main()