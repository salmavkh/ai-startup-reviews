#!/usr/bin/env python3
"""
BERTopic topic modeling per *cluster* for AI-startup reviews (SQLite) with c_v coherence.

Outputs per cluster:
  - topics_cluster_<C>.csv         → topic_id, size, top_words, coherence_c_v
  - doc_topics_cluster_<C>.csv     → review_pk, topic_id, probability
  - bertopic_cluster_<C>.model     → saved BERTopic model (serialize=True)
Across clusters:
  - cluster_signatures.csv         → pooled signature keywords per cluster (+ coherence)
  - cluster_jaccard.csv            → pairwise Jaccard similarity between clusters' signatures
  - summary.md                     → human-readable overview (includes coherence per cluster)

Examples
--------
python bertopic_per_cluster.py
python bertopic_per_cluster.py --clusters 1 2 3 --lang en --min-topic-size 25
python bertopic_per_cluster.py --embed-model all-mpnet-base-v2 --reduce-to 10
python bertopic_per_cluster.py --umap-n-neighbors 15 --hdbscan-min-cluster-size 20
python bertopic_per_cluster.py --sample-per-cluster 4000
"""
import argparse
import os
import sqlite3
from typing import List, Dict, Optional
import pandas as pd

# BERTopic + deps
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
import hdbscan

# For coherence
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.feature_extraction.text import TfidfVectorizer


# ----------------------- DB helpers -----------------------
def get_clusters(conn: sqlite3.Connection, only: Optional[List[int]] = None) -> List[int]:
    if only:
        return sorted(list(set(int(x) for x in only)))
    df = pd.read_sql_query(
        "SELECT DISTINCT cluster FROM startups WHERE cluster IS NOT NULL ORDER BY cluster",
        conn
    )
    return df["cluster"].astype(int).tolist()


def load_reviews_for_cluster(conn: sqlite3.Connection,
                             cluster: int,
                             lang: Optional[str],
                             min_len: int) -> pd.DataFrame:
    """
    lang:
      - '' or None -> no language filter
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


# ----------------------- Signatures / Similarity -----------------------
def cluster_signature_from_topics(topics_df: pd.DataFrame,
                                  take_each: int = 10) -> List[str]:
    """
    Build a 'signature' for a cluster by pooling the top-N words from each topic (deduplicated).
    Excludes empty words; includes topic -1 too, but that's fine since we dedupe.
    """
    seen, sig = set(), []
    for _, row in topics_df.iterrows():
        words = [w.strip() for w in str(row["top_words"]).split(",")]
        for w in words[:take_each]:
            if w and w not in seen:
                seen.add(w)
                sig.append(w)
    return sig


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


# ----------------------- Tokenizer for coherence -----------------------
def _build_analyzer():
    """
    Unicode-safe analyzer aligned with scikit-learn tokenization + English stopwords.
    """
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b\w\w+\b"  # words len >= 2, unicode-friendly
    )
    return vec.build_analyzer()

# for reducing number of topics
def _reduce_topics_compat(model, docs, topics, probs, target_k):
    """
    Call BERTopic.reduce_topics across versions.
    Returns: (model, topics, probs) after reduction
    """
    try:
        # Newer BERTopic (accepts topics/probabilities kwargs)
        model = model.reduce_topics(docs, topics=topics, probabilities=probs, nr_topics=target_k)
    except TypeError:
        # Older BERTopic: try (docs, nr_topics) only
        try:
            out = model.reduce_topics(docs, nr_topics=target_k)
            # Some versions return the model directly, some return (model, mapping)
            if isinstance(out, tuple):
                model = out[0]
        except TypeError:
            # Old-old fallback: positional args (docs, topics, probs, nr_topics)
            model = model.reduce_topics(docs, topics, probs, target_k)
    # After reduction, recompute assignments with the updated model
    topics, probs = model.transform(docs)
    return model, topics, probs



# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser(description="BERTopic per cluster + coherence + cross-cluster comparison")

    # data / filters
    ap.add_argument("--db", default="../db/reviews.sqlite",
                    help="Path to SQLite DB (default: ../db/reviews.sqlite)")
    ap.add_argument("--clusters", nargs="*", type=int,
                    help="Optional list of clusters to run (default: all)")
    ap.add_argument("--lang", default="en",
                    help="Language prefix filter (e.g., en, en%, en-US). Empty '' = include all.")
    ap.add_argument("--min-len", type=int, default=5,
                    help="Min review char length (default 5)")
    ap.add_argument("--sample-per-cluster", type=int, default=0,
                    help="If >0, cap number of reviews per cluster (head sample).")

    # model knobs
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2",
                    help="Sentence-Transformer model name (default: all-MiniLM-L6-v2)")
    ap.add_argument("--min-topic-size", type=int, default=15,
                    help="HDBSCAN cluster minimum size (default 15)")
    ap.add_argument("--top-n-words", type=int, default=12,
                    help="Top-N words to show per topic (default 12)")
    ap.add_argument("--reduce-to", type=int, default=5,
                    help="If >0, reduce topics to this number (merge similar topics).")

    # UMAP/HDBSCAN exposed params (sensible defaults)
    ap.add_argument("--umap-n-neighbors", type=int, default=15)
    ap.add_argument("--umap-n-components", type=int, default=5)
    ap.add_argument("--umap-min-dist", type=float, default=0.0)
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=15)
    ap.add_argument("--hdbscan-min-samples", type=int, default=None)
    ap.add_argument("--hdbscan-metric", default="euclidean")

    # output
    ap.add_argument("--out-dir", default="bertopic_by_cluster",
                    help="Output directory (default: bertopic_by_cluster)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)

    clusters = get_clusters(conn, args.clusters)
    if not clusters:
        print("[WARN] No clusters found.")
        return

    # Build shared embedding + dimensionality reducers
    embedder = SentenceTransformer(args.embed_model)
    umap_model = UMAP(
        n_neighbors=args.umap_n_neighbors,
        n_components=args.umap_n_components,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.hdbscan_min_cluster_size,
        min_samples=args.hdbscan_min_samples,
        metric=args.hdbscan_metric,
        cluster_selection_method="eom",
        prediction_data=True,
    )

    summaries: Dict[int, Dict] = {}

    for c in clusters:
        df = load_reviews_for_cluster(conn, c, lang=args.lang, min_len=args.min_len)
        total = len(df)
        if total == 0:
            print(f"[WARN] Cluster {c}: 0 reviews after filters (lang='{args.lang}', min_len={args.min_len}). Skipping.")
            continue

        if args.sample_per_cluster and total > args.sample_per_cluster:
            df = df.iloc[:args.sample_per_cluster].copy()
            print(f"[INFO] Cluster {c}: sampled {len(df)}/{total} reviews (cap={args.sample_per_cluster}).")
        else:
            print(f"[INFO] Cluster {c}: using {len(df)} reviews (after filters; total available={total}).")

        docs = df["content"].astype(str).tolist()

        topic_model = BERTopic(
            embedding_model=embedder,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            top_n_words=args.top_n_words,
            min_topic_size=args.min_topic_size,
            calculate_probabilities=True,
            verbose=False,
        )

        topics, probs = topic_model.fit_transform(docs)

        # Optional topic reduction (merge similar topics to target number)
        if args.reduce_to and args.reduce_to > 0:
            topic_model, topics, probs = _reduce_topics_compat(topic_model, docs, topics, probs, args.reduce_to)

        # Build per-cluster topics dataframe
        info = topic_model.get_topic_info().rename(columns={"Name": "topic_label"})
        # Build a simple "top_words" column for readability
        rows = []
        for topic_id in info["Topic"].tolist():
            words = topic_model.get_topic(topic_id)
            if words is None:
                top_words = ""
            else:
                top_words = ", ".join([w for (w, _) in words[:args.top_n_words]])
            size = int(info.loc[info["Topic"] == topic_id, "Count"].values[0])
            rows.append({"topic_id": int(topic_id), "size": size, "top_words": top_words})
        topics_df = pd.DataFrame(rows).sort_values(["topic_id", "size"]).reset_index(drop=True)

        # ---- Coherence (c_v): overall + per-topic (exclude outlier -1 for overall) ----
        analyzer = _build_analyzer()
        texts_tokens = [analyzer(d) for d in docs]
        dictionary = Dictionary(texts_tokens)

        # topics as lists of words, in a fixed order of valid (non -1) topic_ids
        valid = [int(t) for t in topics_df["topic_id"].tolist() if int(t) != -1]
        topic_word_lists = []
        for t in valid:
            wts = topic_model.get_topic(t)
            terms = [w for (w, _) in wts[:args.top_n_words]] if wts else []
            topic_word_lists.append(terms)

        if topic_word_lists:
            cm = CoherenceModel(
                topics=topic_word_lists,
                texts=texts_tokens,
                dictionary=dictionary,
                coherence="c_v"
            )
            coh_overall = float(cm.get_coherence())
            coh_per_topic = cm.get_coherence_per_topic()  # same order as `valid`

            # attach per-topic coherence back into topics_df (NaN for -1/outliers)
            cv_map = {tid: float(cv) for tid, cv in zip(valid, coh_per_topic)}
            topics_df["coherence_c_v"] = topics_df["topic_id"].apply(lambda tid: cv_map.get(int(tid), float("nan")))

            print(f"[INFO] Cluster {c}: coherence(c_v)={coh_overall:.3f}")
        else:
            coh_overall = float("nan")
            topics_df["coherence_c_v"] = float("nan")

        label = f"cluster_{c}"
        topics_csv = os.path.join(args.out_dir, f"topics_{label}.csv")
        topics_df.to_csv(topics_csv, index=False)

        # Doc-topic assignments (best topic + probability)
        best = []
        for i, t in enumerate(topics):
            p = float(probs[i].max()) if probs is not None else 1.0
            best.append({"review_pk": int(df.iloc[i]["review_pk"]), "topic_id": int(t), "probability": p})
        pd.DataFrame(best).to_csv(os.path.join(args.out_dir, f"doc_topics_{label}.csv"), index=False)

        # Save model
        topic_model.save(
            os.path.join(args.out_dir, f"bertopic_{label}.model"),
            serialization="safetensors",
            save_embedding_model=False
        )

        # Signature for cross-cluster comparison
        signature = cluster_signature_from_topics(topics_df, take_each=10)
        summaries[c] = {
            "n_reviews": int(len(df)),
            "n_topics": int((topics_df["topic_id"] != -1).sum()),
            "coherence_c_v": float(coh_overall),
            "signature": signature,
            "topics_csv": os.path.basename(topics_csv),
        }
        print(f"[INFO] Cluster {c}: topics={summaries[c]['n_topics']} (excl. -1), signature_terms={len(signature)}")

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
            "n_topics_excl_outliers": s["n_topics"],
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
    lines = ["# BERTopic per Cluster — Summary\n"]
    for c in clusters_sorted:
        s = summaries[c]
        lines.append(
            f"## Cluster {c}\n"
            f"- Reviews used: **{s['n_reviews']}**\n"
            f"- Topics (excl. outliers -1): **{s['n_topics']}**\n"
            f"- Coherence (c_v): **{s['coherence_c_v']:.3f}**\n"
            f"- Topics file: `{s['topics_csv']}`\n"
            f"- Signature (pooled top keywords):\n  - "
            + ", ".join(s["signature"][:40]) + (" ..." if len(s['signature'])>40 else "") + "\n"
        )
    lines.append("\nSee `cluster_signatures.csv` and `cluster_jaccard.csv` for comparison.\n")
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))

    print(f"[DONE] Wrote outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
