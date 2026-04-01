#!/usr/bin/env python3
"""
Automatic BERTopic parameter search on a stratified sample that includes all 4 clusters.

What it does:
1) Load + clean reviews from DB
2) Build a stratified sample across clusters (1..4)
3) Cache embeddings once
4) Run a BERTopic grid search (no LLM)
5) Print ranked metrics in terminal
6) Save full results to CSV

Primary metric: coherence (c_v)
Also reports: topic diversity, outlier rate, avg max probability, topic count.
"""

import argparse
import itertools
import os
import random
import re
import sqlite3
import time
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

# Avoid cache-path issues in some local environments.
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
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from umap import UMAP


HEADER_PREFIX_RE = re.compile(
    r"^\s*(from|subject|organization|lines|writes|article)\s*:",
    re.IGNORECASE,
)
MULTI_SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?]) +")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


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


def load_reviews(db_path: str, min_len: int) -> pd.DataFrame:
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
    return df


def load_company_stopwords(db_path: str) -> set[str]:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT name FROM startups WHERE name IS NOT NULL",
            conn,
        )
    finally:
        conn.close()

    words: set[str] = set()
    for name in df["name"].astype(str):
        name = name.strip().lower()
        if not name:
            continue
        words.add(name)
        parts = name.replace("-", " ").replace("_", " ").replace("/", " ").split()
        for p in parts:
            if len(p) >= 3:
                words.add(p)
        if parts:
            words.add("".join(parts))
    return words


def build_stopwords(db_path: str) -> set[str]:
    company_stop = load_company_stopwords(db_path)
    return set(ENGLISH_STOP_WORDS) | company_stop | {
        "app",
        "apps",
        "ai",
        "ai-powered",
        "update",
        "version",
        "issue",
        "problem",
        "bug",
        "fix",
        "fixed",
        "please",
        "thanks",
        "thank",
        "ok",
        "okay",
        "using",
        "use",
        "used",
        "make",
        "made",
        "works",
        "working",
        "really",
        "thing",
        "things",
        "cant",
        "cannot",
        "didnt",
        "doesnt",
        "dont",
        "im",
        "ive",
        "youre",
        "theyre",
        "also",
        "like",
        "very",
        "get",
        "got",
        "good",
        "great",
        "nice",
        "best",
        "etc",
    }


def stratified_sample_four_clusters(
    df: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    clusters = sorted(df["cluster"].dropna().astype(int).unique().tolist())
    if len(clusters) < 4:
        raise RuntimeError(
            f"Expected at least 4 clusters, found {len(clusters)}: {clusters}"
        )

    # We guarantee representation from the first 4 numeric clusters.
    target_clusters = clusters[:4]
    per_cluster = sample_size // len(target_clusters)
    remainder = sample_size % len(target_clusters)

    sampled_parts: List[pd.DataFrame] = []
    rng = np.random.default_rng(seed)

    for i, c in enumerate(target_clusters):
        part = df[df["cluster"].astype(int) == c]
        need = per_cluster + (1 if i < remainder else 0)
        if len(part) == 0:
            raise RuntimeError(f"No rows found for required cluster {c}.")
        take = min(len(part), need)
        idx = rng.choice(part.index.to_numpy(), size=take, replace=False)
        sampled_parts.append(part.loc[idx])

    sampled = pd.concat(sampled_parts, axis=0).copy()

    # If any cluster was small and we undershot sample_size, fill from remaining rows.
    if len(sampled) < sample_size:
        remaining = df.loc[~df.index.isin(sampled.index)]
        extra_n = min(sample_size - len(sampled), len(remaining))
        if extra_n > 0:
            extra_idx = rng.choice(remaining.index.to_numpy(), size=extra_n, replace=False)
            sampled = pd.concat([sampled, remaining.loc[extra_idx]], axis=0)

    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled


def prepare_docs(
    df: pd.DataFrame,
    max_sentences: int,
    english_only: bool,
) -> Tuple[List[str], List[int], List[int]]:
    docs: List[str] = []
    clusters: List[int] = []
    review_pks: List[int] = []

    for _, row in df.iterrows():
        cleaned = clean_for_embedding(str(row["content"]), max_sentences=max_sentences)
        if not cleaned:
            continue
        if english_only and not is_englishish(cleaned):
            continue
        docs.append(cleaned)
        clusters.append(int(row["cluster"]))
        review_pks.append(int(row["review_pk"]))

    return docs, clusters, review_pks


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


def build_model(
    embed_model: SentenceTransformer,
    stopwords: set[str],
    n_neighbors: int,
    min_cluster_size: int,
    cluster_selection_method: str,
    min_df: int,
    top_n_words: int,
    random_state: int,
) -> BERTopic:
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=min_df,
    )
    return BERTopic(
        embedding_model=embed_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ClassTfidfTransformer(),
        representation_model=KeyBERTInspired(),
        top_n_words=top_n_words,
        calculate_probabilities=True,
        verbose=False,
    )


def reduce_topics_compat(
    model: BERTopic,
    docs: Sequence[str],
    topics: Sequence[int],
    probs: np.ndarray | None,
    target_k: int,
) -> Tuple[BERTopic, Sequence[int], np.ndarray | None]:
    try:
        model = model.reduce_topics(
            docs,
            topics=topics,
            probabilities=probs,
            nr_topics=target_k,
        )
    except TypeError:
        try:
            out = model.reduce_topics(docs, nr_topics=target_k)
            if isinstance(out, tuple):
                model = out[0]
        except TypeError:
            model = model.reduce_topics(docs, topics, probs, target_k)

    new_topics, new_probs = model.transform(docs)
    return model, new_topics, new_probs


def topic_diversity(model: BERTopic, top_k: int = 10) -> float:
    tids = [int(t) for t in model.get_topic_info()["Topic"].tolist() if int(t) != -1]
    terms: List[str] = []
    for tid in tids:
        for w, _ in (model.get_topic(tid) or [])[:top_k]:
            s = str(w).strip().lower()
            if s:
                terms.append(s)
    if not terms:
        return 0.0
    return float(len(set(terms)) / len(terms))


def coherence_cv_safe(
    model: BERTopic,
    docs: Sequence[str],
    stopwords: set[str],
    top_k: int = 10,
) -> float:
    # Keep analyzer close to pasted script while still supporting n-gram terms.
    analyzer = CountVectorizer(
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
    ).build_analyzer()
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
                # Fallback: if phrase token is missing, fall back to constituent unigrams.
                parts = [p for p in term.split() if p in vocab]
                toks.extend(parts)
        # Keep unique order-preserving
        seen = set()
        uniq = []
        for t in toks:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
        if uniq:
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


def avg_max_probability(probs: np.ndarray | None) -> float:
    if probs is None:
        return 1.0
    if probs.ndim == 1:
        return float(np.mean(probs))
    return float(np.mean(np.max(probs, axis=1)))


def add_constraint_columns(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()
    out["pass_outlier"] = out["outlier_rate"] <= args.max_outlier_rate
    out["pass_confidence"] = out["avg_max_prob"] >= args.min_avg_max_prob
    out["pass_topic_count"] = (
        (out["topic_count"] >= args.min_topic_count)
        & (out["topic_count"] <= args.max_topic_count)
    )
    out["passes_constraints"] = (
        out["pass_outlier"] & out["pass_confidence"] & out["pass_topic_count"]
    )

    # Soft penalties for fallback selection when no row satisfies hard constraints.
    outlier_penalty = np.clip(out["outlier_rate"] - args.max_outlier_rate, 0.0, None)
    conf_penalty = np.clip(args.min_avg_max_prob - out["avg_max_prob"], 0.0, None)
    below_topic = np.clip(args.min_topic_count - out["topic_count"], 0.0, None)
    above_topic = np.clip(out["topic_count"] - args.max_topic_count, 0.0, None)
    topic_penalty = (below_topic + above_topic) / max(1.0, float(args.max_topic_count))

    out["penalty_score"] = (
        (2.0 * outlier_penalty)
        + (2.0 * conf_penalty)
        + (1.0 * topic_penalty)
    )
    out["selection_score"] = (
        out["coherence_c_v"]
        + (0.15 * out["topic_diversity"])
        + (0.10 * out["avg_max_prob"])
        - out["penalty_score"]
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--out-dir", default="topic_modelling_2/search_output")
    ap.add_argument("--sample-size", type=int, default=4000)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--max-sentences", type=int, default=5)
    ap.add_argument("--english-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--embedding-cache", default="")

    # Defaults now near pasted-script regime.
    ap.add_argument("--n-neighbors", default="10,15,20")
    ap.add_argument("--min-cluster-sizes", default="60,80,100")
    ap.add_argument("--cluster-methods", default="eom")
    ap.add_argument("--min-df-values", default="5")
    ap.add_argument(
        "--reduce-to-n-values",
        default="30",
        help="Comma list. 0 means no reduction.",
    )
    ap.add_argument("--top-n-words", type=int, default=10)
    ap.add_argument("--max-outlier-rate", type=float, default=0.50)
    ap.add_argument("--min-avg-max-prob", type=float, default=0.30)
    ap.add_argument("--min-topic-count", type=int, default=40)
    ap.add_argument("--max-topic-count", type=int, default=120)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("[INFO] Loading reviews...")
    df_all = load_reviews(args.db, min_len=args.min_len)
    print(f"[INFO] Loaded {len(df_all)} rows")
    stopwords = build_stopwords(args.db)
    print(f"[INFO] Loaded {len(stopwords)} stopwords (includes company names)")

    print("[INFO] Building stratified sample across 4 clusters...")
    df_sample = stratified_sample_four_clusters(
        df_all,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    cluster_counts = (
        df_sample["cluster"].astype(int).value_counts().sort_index().to_dict()
    )
    print(f"[INFO] Sample size={len(df_sample)}")
    print(f"[INFO] Sample cluster counts={cluster_counts}")

    docs, clusters, review_pks = prepare_docs(
        df_sample,
        max_sentences=args.max_sentences,
        english_only=args.english_only,
    )
    if not docs:
        raise RuntimeError("No docs after cleaning.")

    # Ensure all 4 clusters are still represented after cleaning.
    present_after_clean = sorted(set(clusters))
    if len(present_after_clean) < 4:
        raise RuntimeError(
            f"After cleaning, fewer than 4 clusters remain: {present_after_clean}. "
            "Increase sample size or relax cleaning."
        )
    print(f"[INFO] Docs after cleaning={len(docs)}; clusters={present_after_clean}")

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
        cache_path = os.path.join(args.out_dir, "sample_embeddings.npy")
    cache_path = os.path.abspath(cache_path)
    print(f"[INFO] Building/loading embeddings -> {cache_path}")
    embeddings = ensure_embeddings(
        docs=docs,
        embed_model=embed_model,
        cache_path=cache_path,
        batch_size=args.embedding_batch_size,
    )
    print(f"[INFO] Embeddings shape={embeddings.shape}")

    grid_n = parse_int_list(args.n_neighbors)
    grid_m = parse_int_list(args.min_cluster_sizes)
    grid_c = parse_str_list(args.cluster_methods)
    grid_min_df = parse_int_list(args.min_df_values)
    grid_reduce_n = parse_int_list(args.reduce_to_n_values)
    combos = list(itertools.product(grid_n, grid_m, grid_c, grid_min_df, grid_reduce_n))
    print(f"[INFO] Running {len(combos)} search trials")

    rows = []
    for idx, (n_neighbors, min_cluster_size, method, min_df, reduce_n) in enumerate(combos, start=1):
        t0 = time.time()
        print(
            f"[RUN {idx}/{len(combos)}] "
            f"n_neighbors={n_neighbors}, min_cluster_size={min_cluster_size}, "
            f"method={method}, min_df={min_df}, reduce_n={reduce_n}"
        )

        model = build_model(
            embed_model=embed_model,
            stopwords=stopwords,
            n_neighbors=n_neighbors,
            min_cluster_size=min_cluster_size,
            cluster_selection_method=method,
            min_df=min_df,
            top_n_words=args.top_n_words,
            random_state=args.seed,
        )

        used_min_df = min_df
        min_df_fallback = False
        try:
            topics, probs = model.fit_transform(docs, embeddings=embeddings)
        except ValueError as exc:
            if "max_df corresponds to < documents than min_df" not in str(exc):
                raise
            print(
                "  [WARN] min_df too high for this trial's topic-document count; "
                "retrying with min_df=1"
            )
            min_df_fallback = True
            used_min_df = 1
            model = build_model(
                embed_model=embed_model,
                stopwords=stopwords,
                n_neighbors=n_neighbors,
                min_cluster_size=min_cluster_size,
                cluster_selection_method=method,
                min_df=used_min_df,
                top_n_words=args.top_n_words,
                random_state=args.seed,
            )
            topics, probs = model.fit_transform(docs, embeddings=embeddings)

        if reduce_n > 0:
            model, topics, probs = reduce_topics_compat(
                model=model,
                docs=docs,
                topics=topics,
                probs=probs,
                target_k=reduce_n,
            )

        topic_count = len({int(t) for t in topics if int(t) != -1})
        outlier_rate = float(np.mean(np.array(topics) == -1))
        avg_prob = avg_max_probability(probs)
        diversity = topic_diversity(model, top_k=10)
        coherence = coherence_cv_safe(model, docs=docs, stopwords=stopwords, top_k=10)
        sec = time.time() - t0

        row = {
            "n_neighbors": n_neighbors,
            "min_cluster_size": min_cluster_size,
            "cluster_selection_method": method,
            "min_df": min_df,
            "effective_min_df": used_min_df,
            "min_df_fallback": min_df_fallback,
            "reduce_to_n": reduce_n,
            "topic_count": topic_count,
            "outlier_rate": outlier_rate,
            "avg_max_prob": avg_prob,
            "topic_diversity": diversity,
            "coherence_c_v": coherence,
            "runtime_sec": sec,
        }
        rows.append(row)

        print(
            "  -> "
            f"coherence_c_v={coherence:.3f} | diversity={diversity:.3f} | "
            f"outlier_rate={outlier_rate:.1%} | avg_max_prob={avg_prob:.3f} | "
            f"topics={topic_count} | runtime={sec:.1f}s"
        )

    raw_results = pd.DataFrame(rows)
    results = raw_results.sort_values(
        by=["coherence_c_v", "topic_diversity", "avg_max_prob"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    constrained_results = add_constraint_columns(raw_results, args)
    feasible = constrained_results[constrained_results["passes_constraints"]]

    if len(feasible) > 0:
        constrained_ranked = feasible.sort_values(
            by=["coherence_c_v", "topic_diversity", "avg_max_prob"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        best = constrained_ranked.iloc[0]
        best_reason = "best among configs that satisfy all constraints"
    else:
        constrained_ranked = constrained_results.sort_values(
            by=["selection_score", "coherence_c_v", "topic_diversity"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        best = constrained_ranked.iloc[0]
        best_reason = (
            "no config satisfied all constraints; selected by highest penalty-adjusted score"
        )

    csv_path = os.path.join(args.out_dir, "search_results.csv")
    constrained_results.sort_values(
        by=["passes_constraints", "selection_score", "coherence_c_v"],
        ascending=[False, False, False],
    ).to_csv(csv_path, index=False)

    print(
        "[INFO] Constraints: "
        f"outlier_rate<={args.max_outlier_rate:.0%}, "
        f"avg_max_prob>={args.min_avg_max_prob:.2f}, "
        f"{args.min_topic_count}<=topic_count<={args.max_topic_count}"
    )
    print(
        "[INFO] Feasible configs: "
        f"{len(feasible)}/{len(constrained_results)}"
    )

    print("\n=== TOP RESULTS ===")
    print(results.head(10).to_string(index=False))
    print("\n=== TOP CONSTRAINED RESULTS ===")
    print(constrained_ranked.head(10).to_string(index=False))
    print("\n=== BEST CONFIG ===")
    print(best.to_string())
    print(f"[INFO] Selection reason: {best_reason}")
    print(f"\n[INFO] Saved search results -> {csv_path}")


if __name__ == "__main__":
    main()
