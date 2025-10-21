#!/usr/bin/env python3
"""
BERTopic topic modeling per *cluster* for AI-startup reviews (SQLite)
with clean keywords + version-safe reduction + c_v coherence.

Outputs per cluster:
  - topics_cluster_<C>.csv         → topic_id, size, top_words, coherence_c_v
  - doc_topics_cluster_<C>.csv     → review_pk, topic_id, probability
  - bertopic_cluster_<C>.model     → saved BERTopic model (serialize=True)
Across clusters:
  - cluster_signatures.csv         → pooled signature keywords per cluster (+ coherence)
  - cluster_jaccard.csv            → pairwise Jaccard similarity between clusters' signatures
  - summary.md                     → human-readable overview (includes coherence per cluster)

Install:
  pip install bertopic sentence-transformers umap-learn hdbscan gensim pandas numpy scikit-learn
"""
# ---- set BEFORE importing sentence_transformers / tokenizers to avoid fork warning ----
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse, sqlite3, math
from typing import List, Dict, Optional, Tuple, Any
import pandas as pd

# BERTopic + deps
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
import hdbscan

# Coherence + tokenization
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS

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
    seen, sig = set(), []
    for _, row in topics_df.iterrows():
        words = [w.strip() for w in str(row["top_words"]).split(",")]
        for w in words[:take_each]:
            if w and w not in seen:
                seen.add(w); sig.append(w)
    return sig

def jaccard(a: set, b: set) -> float:
    if not a and not b: return 0.0
    return len(a & b) / max(1, len(a | b))

# ----------------------- Stopwords / Vectorizers -----------------------
CUSTOM_STOP = set(ENGLISH_STOP_WORDS) | {
    "app","apps","ai","ai-powered","update","version","issue","problem","bug","fix","fixed",
    "please","thanks","thank","thankyou","ok","okay",
    "using","use","used","make","made","works","working",
    "one","two","really","etc","thing","things",
    "cant","cannot","didnt","doesnt","dont","im","ive","youre","theyre","also","like","very",
    "get","got","good","bad","best","great","nice","hai","metabase","lightdash"
}

def build_ctfidf_vectorizer(min_df=1, max_df=1.0, ngram_range=(1,2)) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        stop_words=list(CUSTOM_STOP),   # must be list/None/'english', not set
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df
    )

def build_coherence_analyzer():
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words=list(CUSTOM_STOP),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1)
    )
    return vec.build_analyzer()

def clean_terms(term_tuples, top_n: int) -> str:
    """Filter terms with CUSTOM_STOP and short tokens, keep top_n."""
    words = [w for (w, _) in (term_tuples or [])]
    words = [w for w in words if w and isinstance(w, str) and w.lower() not in CUSTOM_STOP and len(w) >= 2]
    return ", ".join(words[:top_n])

# ----------------------- Safe topic extraction for coherence -----------------------
def _extract_topic_unigrams(topic_model: BERTopic,
                            topic_id: int,
                            top_n: int,
                            debug: bool = False) -> List[str]:
    """
    Return a clean List[str] of top-N **unigrams** for a given topic_id.
    Forces strings, strips whitespace, drops empties/stopwords/non-strings/NaNs, removes spaces (bigrams).
    """
    raw = topic_model.get_topic(topic_id) or []  # list of (term, weight)
    terms: List[str] = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) == 0:
            continue
        w: Any = pair[0]
        # cast to string safely; ignore weird types like float nan
        try:
            s = str(w)
        except Exception:
            continue
        s = s.strip()
        if not s:
            continue
        # drop 'nan'/'None' strings and bytes markers
        low = s.lower()
        if low in {"nan", "none", "null"}:
            continue
        # enforce unigrams for coherence (dictionary is built on unigrams)
        if " " in s:
            continue
        if low in CUSTOM_STOP:
            continue
        terms.append(s)
    # dedupe while preserving order
    seen = set()
    uniq = []
    for t in terms:
        if t not in seen:
            seen.add(t); uniq.append(t)
    if debug and not uniq:
        print(f"[DEBUG] Topic {topic_id} produced no usable unigrams. Raw={raw[:3]}")
    return uniq[:top_n]

def _validate_topics_for_gensim(topics: List[List[str]], debug: bool = False) -> Tuple[bool, Optional[str]]:
    if not isinstance(topics, list):
        return False, f"topics is {type(topics)}"
    for i, tl in enumerate(topics):
        if not isinstance(tl, list):
            return False, f"topic[{i}] is {type(tl)}"
        if not tl:
            # empty is allowed for our pre-check, but gensim fails later; we filter empties before passing
            return False, f"topic[{i}] is empty"
        for j, tok in enumerate(tl):
            if not isinstance(tok, str):
                return False, f"topic[{i}][{j}] is {type(tok)} -> {repr(tok)}"
            if not tok.strip():
                return False, f"topic[{i}][{j}] is blank string"
    return True, None

# ----------------------- BERTopic version-compat reduce helper -----------------------
def _reduce_topics_compat(model: BERTopic, docs, topics, probs, target_k: int):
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

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser(description="BERTopic per cluster + clean labels + coherence + cross-cluster comparison")
    # data / filters
    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--clusters", nargs="*", type=int)
    ap.add_argument("--lang", default="", help="Language prefix (e.g., en, en%). Empty '' = include all.")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--sample-per-cluster", type=int, default=0)
    # model knobs
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--min-topic-size", type=int, default=15)
    ap.add_argument("--top-n-words", type=int, default=12)
    ap.add_argument("--reduce-to", type=int, default=10, help="If >0, reduce topics to this number.")
    # UMAP/HDBSCAN
    ap.add_argument("--umap-n-neighbors", type=int, default=15)
    ap.add_argument("--umap-n-components", type=int, default=5)
    ap.add_argument("--umap-min-dist", type=float, default=0.0)
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=15)
    ap.add_argument("--hdbscan-min-samples", type=int, default=None)
    ap.add_argument("--hdbscan-metric", default="euclidean")
    # output / debug
    ap.add_argument("--out-dir", default="bertopic_by_cluster")
    ap.add_argument("--debug-coherence", action="store_true", help="Print details if a topic fails validation.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)

    clusters = get_clusters(conn, args.clusters)
    if not clusters:
        print("[WARN] No clusters found."); return

    # Shared components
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
    vectorizer_model = build_ctfidf_vectorizer(min_df=1, max_df=1.0, ngram_range=(1,2))

    # Optional nicer labels if available
    try:
        from bertopic.representation import KeyBERTInspired
        rep_model = KeyBERTInspired()
    except Exception:
        rep_model = None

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
            vectorizer_model=vectorizer_model,
            top_n_words=args.top_n_words,
            min_topic_size=args.min_topic_size,
            calculate_probabilities=True,
            verbose=False,
        )

        topics, probs = topic_model.fit_transform(docs)

        # Optional reduction
        if args.reduce_to and args.reduce_to > 0:
            topic_model, topics, probs = _reduce_topics_compat(
                topic_model, docs, topics, probs, args.reduce_to
            )

        # Refresh/clean labels after (possible) reduction
        topic_model.update_topics(
            docs,
            vectorizer_model=vectorizer_model,
            representation_model=rep_model,
            top_n_words=args.top_n_words
        )

        # Build per-cluster topics dataframe
        info = topic_model.get_topic_info().rename(columns={"Name": "topic_label"})
        rows = []
        for topic_id in info["Topic"].tolist():
            wts = topic_model.get_topic(topic_id)
            top_words = clean_terms(wts, args.top_n_words)
            size = int(info.loc[info["Topic"] == topic_id, "Count"].values[0])
            rows.append({"topic_id": int(topic_id), "size": size, "top_words": top_words})
        topics_df = pd.DataFrame(rows).sort_values(["topic_id", "size"]).reset_index(drop=True)

        # ---- Coherence (c_v): overall + per-topic (exclude outlier -1 for overall) ----
        analyzer = build_coherence_analyzer()
        texts_tokens = [analyzer(d) for d in docs]  # List[List[str]]
        dictionary = Dictionary(texts_tokens)

        # Only real topics (exclude -1)
        valid_topic_ids = [int(t) for t in topics_df["topic_id"].tolist() if int(t) != -1]

        # Build List[List[str]]: strictly unigrams, strings only, no empties
        topic_word_lists: List[List[str]] = []
        topic_ids_nonempty: List[int] = []
        for t in valid_topic_ids:
            toks = _extract_topic_unigrams(topic_model, t, top_n=args.top_n_words, debug=args.debug_coherence)
            if toks:
                topic_word_lists.append(toks)
                topic_ids_nonempty.append(t)

        # Validate and possibly debug-print
        ok, why = _validate_topics_for_gensim(topic_word_lists, debug=args.debug_coherence)
        if not ok:
            if args.debug_coherence:
                print(f"[DEBUG] Invalid topics for gensim coherence: {why}")
                # print first problematic topic for inspection
                for idx, tl in enumerate(topic_word_lists):
                    if not isinstance(tl, list) or not tl or not all(isinstance(x, str) and x.strip() for x in tl):
                        print(f"[DEBUG] topic[{idx}] -> {repr(tl)}")
                        break
            # If still invalid, skip coherence to avoid crash
            coh_overall = float("nan")
            topics_df["coherence_c_v"] = float("nan")
            print(f"[INFO] Cluster {c}: coherence(c_v)=nan (topics failed validation)")
        elif not topic_word_lists:
            coh_overall = float("nan")
            topics_df["coherence_c_v"] = float("nan")
            print(f"[INFO] Cluster {c}: coherence(c_v)=nan (no valid topic words)")
        else:
            cm = CoherenceModel(
                topics=topic_word_lists,   # List[List[str]]
                texts=texts_tokens,        # List[List[str]]
                dictionary=dictionary,
                coherence="c_v"
            )
            coh_overall = float(cm.get_coherence())
            coh_per_topic = cm.get_coherence_per_topic()
            cv_map = {tid: float(cv) for tid, cv in zip(topic_ids_nonempty, coh_per_topic)}
            topics_df["coherence_c_v"] = topics_df["topic_id"].apply(
                lambda tid: cv_map.get(int(tid), float("nan"))
            )
            print(f"[INFO] Cluster {c}: coherence(c_v)={coh_overall:.3f}")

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
        print("[WARN] Nothing to summarize."); return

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
    pd.DataFrame(sig_rows).sort_values("cluster").to_csv(
        os.path.join(args.out_dir, "cluster_signatures.csv"), index=False
    )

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
    pd.DataFrame(mat, index=[f"C{c}" for c in clusters_sorted],
                 columns=[f"C{c}" for c in clusters_sorted]).to_csv(
        os.path.join(args.out_dir, "cluster_jaccard.csv")
    )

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
