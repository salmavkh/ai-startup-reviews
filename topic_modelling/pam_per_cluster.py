#!/usr/bin/env python3
import argparse, os, sqlite3
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
import tomotopy as tp
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

# ----------------------- DB helpers -----------------------
def get_clusters(conn: sqlite3.Connection, only: Optional[List[int]] = None) -> List[int]:
    if only: return sorted(list(set(int(x) for x in only)))
    df = pd.read_sql_query("SELECT DISTINCT cluster FROM startups WHERE cluster IS NOT NULL ORDER BY cluster", conn)
    return df["cluster"].astype(int).tolist()

def load_reviews_for_cluster(conn: sqlite3.Connection, cluster: int, lang: Optional[str], min_len: int) -> pd.DataFrame:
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
        if not like.endswith("%"): like += "%"
        params.append(like)
    sql += " ORDER BY r.review_date"
    return pd.read_sql_query(sql, conn, params=params)

# ----------------------- Tokenization -----------------------
def build_analyzer() -> callable:
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",           # keep this; it’s robust
        token_pattern=r"(?u)\b\w\w+\b"  # unicode words len>=2 (keeps diacritics)
    )
    return vec.build_analyzer()

def tokenize_docs(docs: List[str]) -> List[List[str]]:
    analyzer = build_analyzer()
    tokens = [analyzer(d) for d in docs]
    # drop empties
    tokens = [t for t in tokens if t]
    return tokens

# ----------------------- Helpers -----------------------
def cluster_signature_from_topics(topic_words: List[List[str]], take_each: int = 8) -> List[str]:
    seen, sig = set(), []
    for words in topic_words:
        for w in words[:take_each]:
            if w not in seen:
                seen.add(w); sig.append(w)
    return sig

def jaccard(a: set, b: set) -> float:
    if not a and not b: return 0.0
    return len(a & b) / max(1, len(a | b))

def build_pamodel(tokens_per_doc: List[List[str]], k1: int, k2: int, alpha: float, eta: float, rm_top: int = 0) -> tp.PAModel:
    mdl = tp.PAModel(k1=k1, k2=k2, alpha=alpha, eta=eta, rm_top=rm_top, seed=42)
    for toks in tokens_per_doc:
        mdl.add_doc(list(map(str, toks)))  # ensure pure py str
    return mdl

def train_model(mdl: tp.PAModel, iters: int, workers: int = 0, step: int = 50) -> None:
    remaining = iters
    while remaining > 0:
        n = min(step, remaining)
        mdl.train(n, workers=workers)
        remaining -= n

def extract_topics(mdl: tp.PAModel, topn: int) -> Tuple[List[Tuple[int,int,List[str]]], List[List[str]]]:
    rows, sub_only = [], []
    for s in range(mdl.k1):
        for sub_id, _p in mdl.get_sub_topics(s, top_n=mdl.k2):
            words = [w for (w, _prob) in mdl.get_topic_words(sub_id, top_n=topn)]
            rows.append((s, sub_id, words))
            sub_only.append(words)
    return rows, sub_only

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser(description="PAM per cluster (debug-safe) + coherence + cross-cluster summary")
    # data / filters
    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--clusters", nargs="*", type=int)
    ap.add_argument("--lang", default="", help="Language prefix (default 'en'). Use '' for all.")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--sample-per-cluster", type=int, default=0)

    # PAM knobs
    ap.add_argument("--k1", type=int, default=6)
    ap.add_argument("--k2", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--rm-top", type=int, default=0)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--topn", type=int, default=12)

    # output
    ap.add_argument("--out-dir", default="pam_by_cluster")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)

    clusters = get_clusters(conn, args.clusters)
    if not clusters:
        print("[WARN] No clusters found."); return

    summaries: Dict[int, Dict] = {}

    for c in clusters:
        df = load_reviews_for_cluster(conn, c, lang=args.lang, min_len=args.min_len)
        total = len(df)
        if total == 0:
            print(f"[WARN] Cluster {c}: 0 reviews after filters. Skipping."); continue

        if args.sample_per_cluster and total > args.sample_per_cluster:
            df = df.iloc[:args.sample_per_cluster].copy()
            print(f"[INFO] Cluster {c}: sampled {len(df)}/{total} (cap={args.sample_per_cluster}).")
        else:
            print(f"[INFO] Cluster {c}: using {len(df)} reviews (after filters; total available={total}).")

        docs = df["content"].astype(str).tolist()

        # --- tokenize
        tokens = tokenize_docs(docs)
        vocab = set(w for doc in tokens for w in doc)
        print(f"[DEBUG] Cluster {c}: tokenized_docs={len(tokens)}, vocab_size={len(vocab)}")
        if len(tokens) < 10 or len(vocab) < 100:
            print(f"[WARN] Cluster {c}: not enough usable tokens (docs={len(tokens)}, vocab={len(vocab)}). "
                  f"Try --lang '' (all) or lower --min-len, or remove stop_words.")
            continue

        # --- build model
        mdl = build_pamodel(tokens, k1=args.k1, k2=args.k2, alpha=args.alpha, eta=args.eta, rm_top=args.rm_top)

        # warm-up so internal vocab is built before we log it
        mdl.train(1)
        print(f"[DEBUG] Cluster {c}: tomotopy docs={len(mdl.docs)}, vocabs={mdl.num_vocabs}")

        # --- train proper
        train_model(mdl, args.iters, workers=0, step=50)

        # --- extract topics
        rows, sub_only = extract_topics(mdl, topn=args.topn)
        if not sub_only:
            print(f"[WARN] Cluster {c}: no sub-topics extracted. Skipping."); continue

        # --- coherence
        dictionary = Dictionary(tokens)
        cm = CoherenceModel(topics=sub_only, texts=tokens, dictionary=dictionary, coherence="c_v")
        coh_overall = float(cm.get_coherence())
        per_topic_cv = list(map(float, cm.get_coherence_per_topic()))

        label = f"cluster_{c}"
        topics_df = pd.DataFrame([{
            "topic_idx": i,
            "super_topic_id": s_id,
            "sub_topic_id": sub_id,
            "top_words": ", ".join(words),
            "topic_coherence_cv": per_topic_cv[i] if i < len(per_topic_cv) else np.nan
        } for i, (s_id, sub_id, words) in enumerate(rows)])
        topics_df.to_csv(os.path.join(args.out_dir, f"topics_{label}.csv"), index=False)

        # signature + summary
        signature = cluster_signature_from_topics(sub_only, take_each=8)
        summaries[c] = {
            "n_reviews": int(len(df)),
            "n_subtopics": int(len(sub_only)),
            "coherence_c_v": coh_overall,
            "signature": signature,
            "topics_csv": f"topics_{label}.csv"
        }
        print(f"[INFO] Cluster {c}: sub-topics={len(sub_only)}, coherence(c_v)={coh_overall:.3f}, signature_terms={len(signature)}")

        # optional: save model
        mdl.save(os.path.join(args.out_dir, f"pam_cluster_{c}.bin"))

    if not summaries:
        print("[WARN] Nothing to summarize."); return

    # signatures file
    pd.DataFrame([{
        "cluster": c,
        "n_reviews": s["n_reviews"],
        "n_subtopics": s["n_subtopics"],
        "coherence_c_v": s["coherence_c_v"],
        "signature_keywords": ", ".join(s["signature"])
    } for c, s in sorted(summaries.items())]).to_csv(
        os.path.join(args.out_dir, "cluster_signatures.csv"), index=False
    )

    # jaccard matrix
    clusters_sorted = sorted(summaries.keys())
    mat = []
    for ci in clusters_sorted:
        Ai = set(summaries[ci]["signature"])
        row = []
        for cj in clusters_sorted:
            Aj = set(summaries[cj]["signature"])
            row.append(jaccard(Ai, Aj))
        mat.append(row)
    pd.DataFrame(mat, index=[f"C{c}" for c in clusters_sorted],
                 columns=[f"C{c}" for c in clusters_sorted]).to_csv(
        os.path.join(args.out_dir, "cluster_jaccard.csv")
    )

    # summary markdown
    lines = ["# PAM per Cluster — Summary\n"]
    for c in clusters_sorted:
        s = summaries[c]
        lines.append(
            f"## Cluster {c}\n"
            f"- Reviews used: **{s['n_reviews']}**\n"
            f"- Sub-topics (k2): **{s['n_subtopics']}**\n"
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
