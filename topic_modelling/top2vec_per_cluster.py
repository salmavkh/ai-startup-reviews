#!/usr/bin/env python3
import argparse
import os
import sqlite3
import sys
from typing import List, Optional, Dict, Any

import pandas as pd
from top2vec import Top2Vec
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary


# ----------------------------
# Data loading
# ----------------------------
def load_reviews_per_cluster(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    query = """
        SELECT s.cluster, r.content
        FROM reviews r
        JOIN startups s ON s.startup_id = r.startup_id
        WHERE r.content IS NOT NULL
          AND trim(r.content) <> ''
          AND length(r.content) >= 20;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


# ----------------------------
# Minimal preprocessing for coherence (tokenization)
# ----------------------------
def simple_tokenize(docs: List[str]) -> List[List[str]]:
    # Very light tokenization; replace with your own preprocessor if desired
    return [d.lower().split() for d in docs]


# ----------------------------
# One cluster run
# ----------------------------
def run_top2vec_for_cluster(
    cluster_id: Any,
    docs: List[str],
    out_dir: str,
    top_n_words: int = 10,
    target_topics: int = 10,
    model_name: str = "universal-sentence-encoder",
    workers: int = 4,
    min_docs: int = 20,
) -> Optional[Dict[str, Any]]:
    print(f"\n=== Cluster {cluster_id}: {len(docs)} reviews ===")
    if len(docs) < min_docs:
        print(f"[WARN] Cluster {cluster_id}: too few reviews (<{min_docs}), skipping.")
        return None

    cluster_dir = os.path.join(out_dir, f"cluster_{cluster_id}")
    os.makedirs(cluster_dir, exist_ok=True)

    # Train Top2Vec
    model = Top2Vec(
        documents=docs,
        embedding_model=model_name,
        speed="learn",
        workers=workers
    )

    # Try to force the number of topics to `target_topics` (can only reduce)
    try:
        initial_topics = model.get_num_topics()
        if initial_topics > target_topics:
            model.hierarchical_topic_reduction(num_topics=target_topics)
            print(f"[INFO] Reduced topics {initial_topics} → {target_topics}")
        elif initial_topics < target_topics:
            print(f"[INFO] Model found {initial_topics} topics (< {target_topics}); "
                  f"cannot increase topics. Keeping {initial_topics}.")
        else:
            print(f"[INFO] Model already has {initial_topics} topics.")
    except Exception as e:
        print(f"[WARN] Topic reduction step failed: {e}")

    # Extract topics after (possible) reduction
    topic_words, word_scores, topic_nums = model.get_topics()
    actual_topics = len(topic_nums)

    # Save topics (top-N words per topic)
    topics_df = pd.DataFrame({
        "topic_num": topic_nums,
        "keywords": [", ".join(words[:top_n_words]) for words in topic_words]
    })
    topics_path = os.path.join(cluster_dir, "topics.csv")
    topics_df.to_csv(topics_path, index=False)
    print(f"[INFO] Saved topics to {topics_path}")

    # Compute coherence (c_v) using gensim
    coherence = None
    try:
        tokenized_docs = simple_tokenize(docs)
        dictionary = Dictionary(tokenized_docs)

        cm = CoherenceModel(
            topics=[words[:top_n_words] for words in topic_words],  # top-N words per topic
            texts=tokenized_docs,
            dictionary=dictionary,
            coherence='c_v'
        )
        coherence = cm.get_coherence()
        print(f"[INFO] Cluster {cluster_id} coherence (c_v): {coherence:.3f}")

        with open(os.path.join(cluster_dir, "coherence.txt"), "w") as f:
            f.write(f"Coherence (c_v): {coherence:.6f}\n")
            f.write(f"Num Reviews: {len(docs)}\n")
            f.write(f"Num Topics (actual): {actual_topics}\n")
            f.write(f"Target Topics: {target_topics}\n")
            f.write(f"Top-N Words Used: {top_n_words}\n")
    except Exception as e:
        print(f"[WARN] Coherence calculation failed for cluster {cluster_id}: {e}")

    # Optional: topic wordclouds
    try:
        model.generate_topic_wordcloud(topic_nums=list(range(actual_topics)))
    except Exception as e:
        print(f"[WARN] Wordcloud generation failed for cluster {cluster_id}: {e}")

    # Return a summary row for aggregation
    return {
        "cluster": cluster_id,
        "num_reviews": len(docs),
        "num_topics_actual": actual_topics,
        "num_topics_target": target_topics,
        "coherence_c_v": coherence,
        "top_n_words": top_n_words
    }


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="../db/reviews.sqlite", help="Path to SQLite database")
    ap.add_argument("--out", default="topic2vec_results", help="Output directory")
    ap.add_argument("--embed-model", default="universal-sentence-encoder",
                    help="Embedding model for Top2Vec (e.g., 'universal-sentence-encoder', 'all-MiniLM-L6-v2')")
    ap.add_argument("--topn", type=int, default=5,
                    help="Top-N words per topic to save and use for coherence (default 10)")
    ap.add_argument("--num-topics", type=int, default=5,
                    help="Desired number of topics per cluster (can only reduce; default 10)")
    ap.add_argument("--min-docs", type=int, default=20, help="Minimum reviews per cluster to run")
    ap.add_argument("--workers", type=int, default=4, help="Workers for Top2Vec")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Load and enumerate clusters
    df = load_reviews_per_cluster(args.db)
    clusters = sorted(df["cluster"].dropna().unique())
    print(f"Found clusters: {clusters}")

    # Run per cluster and aggregate summary
    summary_rows = []
    for cluster_id in clusters:
        sub_df = df[df["cluster"] == cluster_id]
        docs = sub_df["content"].tolist()
        res = run_top2vec_for_cluster(
            cluster_id=cluster_id,
            docs=docs,
            out_dir=args.out,
            top_n_words=args.topn,
            target_topics=args.num_topics,
            model_name=args.embed_model,
            workers=args.workers,
            min_docs=args.min_docs,
        )
        if res is not None:
            summary_rows.append(res)

    # Save overall summary
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(args.out, "summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[INFO] Wrote summary to {summary_path}")
        print(summary_df.to_string(index=False))
    else:
        print("\n[INFO] No clusters processed (insufficient docs or errors).")

    print("\n✅ Done! All clusters processed.")


if __name__ == "__main__":
    # Quick dependency hint
    try:
        import gensim  # noqa: F401
    except Exception:
        print("[WARN] gensim is required for coherence computation. Install with: pip install gensim", file=sys.stderr)
    main()
