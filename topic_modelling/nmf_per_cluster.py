#!/usr/bin/env python3
"""
NMF topic extraction per *cluster* from your reviews DB, with c_v coherence.

Pipeline (per cluster):
  reviews -> TF-IDF -> NMF (n_components = n_topics)
  -> top words per topic -> coherence (c_v) overall + per-topic
  -> save topics CSV, signatures, Jaccard, summary.md

Examples
--------
python nmf_per_cluster.py
python nmf_per_cluster.py --clusters 1 2 3 --n-topics 12 --ngrams --max-df 0.6 --min-df 5
python nmf_per_cluster.py --beta-loss kullback-leibler --solver mu --max-iter 500
"""

import argparse, os, sqlite3
from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

# ----------------------- DB helpers -----------------------
def get_clusters(conn: sqlite3.Connection, only: Optional[List[int]] = None) -> List[int]:
    if only:
        return sorted(list(set(int(x) for x in only)))
    df = pd.read_sql_query(
        "SELECT DISTINCT cluster FROM startups WHERE cluster IS NOT NULL ORDER BY cluster", conn
    )
    return df["cluster"].astype(int).tolist()

def load_reviews_for_cluster(conn: sqlite3.Connection,
                             cluster: int,
                             lang: Optional[str],
                             min_len: int) -> pd.DataFrame:
    """
    lang:
      - None -> no language filter
      - 'en' or 'en%' -> prefix match
    """
    sql = """
    SELECT r.review_pk, r.startup_id, r.platform_id, r.review_date, r.content, r.language
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster = ?
      AND r.content IS NOT NULL AND trim(r.content) <> ''
      AND length(r.content) >= ?
    """
    params = [cluster, min_len]
    if lang is not None and str(lang).strip() != "":
        sql += " AND lower(coalesce(r.language,'')) LIKE ?"
        like = lang.lower()
        if not like.endswith("%"):
            like += "%"
        params.append(like)
    sql += " ORDER BY r.review_date"
    return pd.read_sql_query(sql, conn, params=params)

# ----------------------- Text / NMF helpers -----------------------
def build_vectorizer(ngrams: bool, max_df: float, min_df: int, max_features: Optional[int]) -> TfidfVectorizer:
    token_pattern = r"(?u)\b[a-zA-Z][a-zA-Z']{2,}\b"  # words 3+ letters, keep contractions
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_df=max_df,
        min_df=min_df,
        ngram_range=(1, 2) if ngrams else (1, 1),
        token_pattern=token_pattern,
        max_features=max_features,
        norm="l2"
    )

def top_terms_from_components(components: np.ndarray, feature_names: np.ndarray, topn: int) -> List[List[str]]:
    """
    For each topic (row in components), return top-N terms by weight.
    components shape: (n_topics, n_terms)
    """
    topics = []
    for k in range(components.shape[0]):
        idx = np.argsort(components[k])[::-1][:topn]
        topics.append([feature_names[i] for i in idx])
    return topics

def cluster_signature_from_topics(topic_words: List[List[str]], take_each: int = 8) -> List[str]:
    """
    Pool top-N words from each topic, deduplicate preserving order.
    """
    seen, sig = set(), []
    for words in topic_words:
        for w in words[:take_each]:
            if w not in seen:
                seen.add(w)
                sig.append(w)
    return sig

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser(description="NMF per cluster + coherence + cross-cluster summary")
    # data / filters
    ap.add_argument("--db", default="../db/reviews.sqlite", help="Path to SQLite DB (default: ../db/reviews.sqlite)")
    ap.add_argument("--clusters", nargs="*", type=int, help="Optional list of clusters to run (default: all)")
    ap.add_argument("--lang", default=None, help="Language prefix (e.g., en, en%, en-US). None = all.")
    ap.add_argument("--min-len", type=int, default=5, help="Min review length in characters (default 5)")
    ap.add_argument("--sample-per-cluster", type=int, default=0, help="If >0, cap docs per cluster (head).")

    # vectorizer / model params
    ap.add_argument("--ngrams", action="store_true", help="Use uni+bi-grams in TF-IDF")
    ap.add_argument("--max-df", type=float, default=0.5, help="Ignore terms in > this fraction of docs (default 0.5)")
    ap.add_argument("--min-df", type=int, default=5, help="Ignore terms in < this many docs (default 5)")
    ap.add_argument("--max-features", type=int, default=None, help="Limit vocab size (e.g., 200000)")
    ap.add_argument("--n-topics", type=int, default=10, help="Number of NMF topics (default 10)")
    ap.add_argument("--topn", type=int, default=12, help="Top-N words per topic (default 12)")

    # NMF knobs
    ap.add_argument("--init", default="nndsvda", choices=["nndsvda","nndsvd","nndsvdar","random"], help="NMF init")
    ap.add_argument("--solver", default="cd", choices=["cd","mu"], help="NMF solver")
    ap.add_argument("--beta-loss", default="frobenius", choices=["frobenius","kullback-leibler"], help="NMF beta loss")
    ap.add_argument("--alpha", type=float, default=0.0, help="L1/L2 regularization strength (see l1_ratio)")
    ap.add_argument("--l1-ratio", type=float, default=0.0, help="0=L2, 1=L1 (elastic-net mix)")
    ap.add_argument("--max-iter", type=int, default=400, help="Max iterations")
    ap.add_argument("--random-state", type=int, default=42, help="Random seed")

    # output
    ap.add_argument("--out-dir", default="nmf_by_cluster", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)

    clusters = get_clusters(conn, args.clusters)
    if not clusters:
        print("[WARN] No clusters found.")
        return

    summaries: Dict[int, Dict] = {}

    for c in clusters:
        df = load_reviews_for_cluster(conn, c, lang=args.lang, min_len=args.min_len)
        total = len(df)
        if total == 0:
            print(f"[WARN] Cluster {c}: 0 reviews after filters (lang={args.lang}, min_len={args.min_len}). Skipping.")
            continue

        if args.sample_per_cluster and total > args.sample_per_cluster:
            df = df.iloc[:args.sample_per_cluster].copy()
            print(f"[INFO] Cluster {c}: sampled {len(df)}/{total} reviews (cap={args.sample_per_cluster}).")
        else:
            print(f"[INFO] Cluster {c}: using {len(df)} reviews (after filters; total available={total}).")

        docs = df["content"].astype(str).tolist()

        # === TF-IDF ===
        vectorizer = build_vectorizer(args.ngrams, args.max_df, args.min_df, args.max_features)
        X = vectorizer.fit_transform(docs)  # CSR sparse, non-negative
        if X.shape[1] < 5 or X.shape[0] < 2:
            print(f"[WARN] Cluster {c}: not enough terms/docs after vectorization. Skipping.")
            continue

        feature_names = np.array(vectorizer.get_feature_names_out())

        # Cap n_topics to data size (not strictly required for NMF, but sensible)
        n_comp = min(args.n_topics, max(2, X.shape[1] - 1))
        if n_comp < args.n_topics:
            print(f"[INFO] Cluster {c}: reducing n_topics from {args.n_topics} -> {n_comp} due to vocab size.")

        # === NMF ===
        nmf = NMF(
            n_components=n_comp,
            init=args.init,
            solver=args.solver,
            beta_loss=args.beta_loss,
            alpha_W=args.alpha,
            alpha_H=args.alpha,
            l1_ratio=args.l1_ratio,
            max_iter=args.max_iter,
            random_state=args.random_state
        )
        W = nmf.fit_transform(X)
        H = nmf.components_

        topic_words = top_terms_from_components(H, feature_names, topn=args.topn)

        # === Coherence (c_v) ===
        analyzer = vectorizer.build_analyzer()
        texts_tokens = [analyzer(d) for d in docs]
        dictionary = Dictionary(texts_tokens)
        cm_overall = CoherenceModel(
            topics=topic_words, texts=texts_tokens, dictionary=dictionary, coherence="c_v"
        )
        coh_overall = float(cm_overall.get_coherence())
        per_topic_cv = cm_overall.get_coherence_per_topic()

        # Save per-cluster topics (+ per-topic coherence)
        label = f"cluster_{c}"
        topics_df = pd.DataFrame({
            "topic_id": list(range(len(topic_words))),
            "top_words": [", ".join(ws) for ws in topic_words],
            "topic_coherence_cv": [float(x) for x in per_topic_cv]
        })
        topics_df.to_csv(os.path.join(args.out_dir, f"topics_{label}.csv"), index=False)

        # Signature for cross-cluster comparison
        signature = cluster_signature_from_topics(topic_words, take_each=8)
        summaries[c] = {
            "n_reviews": int(len(df)),
            "n_topics": int(len(topic_words)),
            "coherence_c_v": coh_overall,
            "signature": signature,
            "topics_csv": f"topics_{label}.csv"
        }
        print(f"[INFO] Cluster {c}: topics={len(topic_words)}, coherence(c_v)={coh_overall:.3f}, signature_terms={len(signature)}")

    if not summaries:
        print("[WARN] Nothing to summarize.")
        return

    # Signatures table
    sig_rows = []
    for c in sorted(summaries.keys()):
        s = summaries[c]
        sig_rows.append({
            "cluster": c,
            "n_reviews": s["n_reviews"],
            "n_topics": s["n_topics"],
            "coherence_c_v": s["coherence_c_v"],
            "signature_keywords": ", ".join(s["signature"])
        })
    sig_df = pd.DataFrame(sig_rows).sort_values("cluster")
    sig_df.to_csv(os.path.join(args.out_dir, "cluster_signatures.csv"), index=False)

    # Jaccard matrix
    clusters_sorted = sorted(summaries.keys())
    mat = []
    for ci in clusters_sorted:
        Ai = set(summaries[ci]["signature"])
        row = []
        for cj in clusters_sorted:
            Aj = set(summaries[cj]["signature"])
            row.append(jaccard(Ai, Aj))
        mat.append(row)
    jacc_df = pd.DataFrame(mat, index=[f"C{c}" for c in clusters_sorted],
                           columns=[f"C{c}" for c in clusters_sorted])
    jacc_df.to_csv(os.path.join(args.out_dir, "cluster_jaccard.csv"))

    # Human summary
    lines = ["# NMF per Cluster — Summary\n"]
    for c in clusters_sorted:
        s = summaries[c]
        lines.append(
            f"## Cluster {c}\n"
            f"- Reviews used: **{s['n_reviews']}**\n"
            f"- Topics: **{s['n_topics']}**\n"
            f"- Coherence (c_v): **{s['coherence_c_v']:.3f}**\n"
            f"- Topics file: `{s['topics_csv']}`\n"
            f"- Signature (pooled top words):\n  - "
            + ", ".join(s["signature"][:40]) + (" ..." if len(s['signature'])>40 else "") + "\n"
        )
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))

    print(f"[DONE] Wrote outputs to: {args.out_dir}")

if __name__ == "__main__":
    main()
