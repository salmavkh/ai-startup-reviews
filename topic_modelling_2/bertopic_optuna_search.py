#!/usr/bin/env python3
"""
Optuna-based BERTopic hyperparameter search.

Key features:
- Stratified sample that includes all 4 clusters
- Company-name exclusion via stopwords
- Constraint-aware objective (coherence/diversity/confidence with penalties)
"""

import argparse
import os
import random
import re
import sqlite3
from dataclasses import dataclass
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
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from umap import UMAP

try:
    import optuna
except Exception as exc:
    raise RuntimeError(
        "optuna is required. Install with: python -m pip install optuna"
    ) from exc


HEADER_PREFIX_RE = re.compile(
    r"^\s*(from|subject|organization|lines|writes|article)\s*:",
    re.IGNORECASE,
)
MULTI_SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?]) +")


@dataclass
class SearchConfig:
    max_outlier_rate: float
    min_avg_max_prob: float
    min_topic_count: int
    max_topic_count: int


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

    target_clusters = clusters[:4]
    per_cluster = sample_size // len(target_clusters)
    remainder = sample_size % len(target_clusters)
    rng = np.random.default_rng(seed)

    sampled_parts: List[pd.DataFrame] = []
    for i, c in enumerate(target_clusters):
        part = df[df["cluster"].astype(int) == c]
        need = per_cluster + (1 if i < remainder else 0)
        if len(part) == 0:
            raise RuntimeError(f"No rows found for required cluster {c}.")
        take = min(len(part), need)
        idx = rng.choice(part.index.to_numpy(), size=take, replace=False)
        sampled_parts.append(part.loc[idx])

    sampled = pd.concat(sampled_parts, axis=0).copy()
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
                toks.extend([p for p in term.split() if p in vocab])
        if toks:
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
        score = float(
            CoherenceModel(
                topics=topic_words,
                texts=texts,
                dictionary=dictionary,
                coherence="c_v",
            ).get_coherence()
        )
        return 0.0 if np.isnan(score) else score
    except Exception:
        return 0.0


def avg_max_probability(probs: np.ndarray | None) -> float:
    if probs is None:
        return 1.0
    if probs.ndim == 1:
        return float(np.mean(probs))
    return float(np.mean(np.max(probs, axis=1)))


def compute_selection(
    coherence: float,
    diversity: float,
    avg_prob: float,
    outlier_rate: float,
    topic_count: int,
    cfg: SearchConfig,
) -> Tuple[float, float, bool]:
    pass_outlier = outlier_rate <= cfg.max_outlier_rate
    pass_conf = avg_prob >= cfg.min_avg_max_prob
    pass_topic_count = cfg.min_topic_count <= topic_count <= cfg.max_topic_count
    passes = bool(pass_outlier and pass_conf and pass_topic_count)

    outlier_pen = max(0.0, outlier_rate - cfg.max_outlier_rate)
    conf_pen = max(0.0, cfg.min_avg_max_prob - avg_prob)
    below = max(0, cfg.min_topic_count - topic_count)
    above = max(0, topic_count - cfg.max_topic_count)
    topic_pen = (below + above) / max(1.0, float(cfg.max_topic_count))
    penalty = (2.0 * outlier_pen) + (2.0 * conf_pen) + (1.0 * topic_pen)

    score = coherence + (0.15 * diversity) + (0.10 * avg_prob) - penalty
    return score, penalty, passes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--out-dir", default="topic_modelling_2/optuna_search_output")
    ap.add_argument("--sample-size", type=int, default=6000)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--max-sentences", type=int, default=5)
    ap.add_argument("--english-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--embedding-cache", default="")

    # Search space (pasted-style-ish defaults)
    ap.add_argument("--n-neighbors-values", default="10,15,20")
    ap.add_argument("--min-cluster-size-values", default="60,80,100")
    ap.add_argument("--cluster-method-values", default="eom,leaf")
    ap.add_argument("--min-df-values", default="5")
    ap.add_argument("--reduce-to-n-values", default="0,30")
    ap.add_argument("--top-n-words", type=int, default=10)

    # Constraints / scoring
    ap.add_argument("--max-outlier-rate", type=float, default=0.35)
    ap.add_argument("--min-avg-max-prob", type=float, default=0.35)
    ap.add_argument("--min-topic-count", type=int, default=20)
    ap.add_argument("--max-topic-count", type=int, default=60)

    # Optuna runtime
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--timeout-seconds", type=int, default=0, help="0 = no timeout")
    ap.add_argument("--study-name", default="bertopic_optuna")
    ap.add_argument("--storage", default="", help="Optional Optuna storage URL (e.g., sqlite:///optuna.db)")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = SearchConfig(
        max_outlier_rate=args.max_outlier_rate,
        min_avg_max_prob=args.min_avg_max_prob,
        min_topic_count=args.min_topic_count,
        max_topic_count=args.max_topic_count,
    )

    print("[INFO] Loading reviews...")
    df_all = load_reviews(args.db, min_len=args.min_len)
    print(f"[INFO] Loaded {len(df_all)} rows")
    stopwords = build_stopwords(args.db)
    print(f"[INFO] Stopwords size (incl company names): {len(stopwords)}")

    print("[INFO] Building stratified sample across 4 clusters...")
    df_sample = stratified_sample_four_clusters(df_all, sample_size=args.sample_size, seed=args.seed)
    cluster_counts = df_sample["cluster"].astype(int).value_counts().sort_index().to_dict()
    print(f"[INFO] Sample size={len(df_sample)}")
    print(f"[INFO] Sample cluster counts={cluster_counts}")

    docs, clusters, _ = prepare_docs(
        df_sample,
        max_sentences=args.max_sentences,
        english_only=args.english_only,
    )
    present_clusters = sorted(set(clusters))
    if len(present_clusters) < 4:
        raise RuntimeError(f"After cleaning, fewer than 4 clusters remain: {present_clusters}")
    print(f"[INFO] Docs after cleaning={len(docs)}; clusters={present_clusters}")

    print("[INFO] Loading embedding model...")
    try:
        embed_model = SentenceTransformer(args.embed_model, local_files_only=args.local_files_only)
    except TypeError:
        embed_model = SentenceTransformer(args.embed_model)

    cache_path = args.embedding_cache.strip() or os.path.join(args.out_dir, "sample_embeddings.npy")
    cache_path = os.path.abspath(cache_path)
    print(f"[INFO] Building/loading embeddings -> {cache_path}")
    embeddings = ensure_embeddings(
        docs=docs,
        embed_model=embed_model,
        cache_path=cache_path,
        batch_size=args.embedding_batch_size,
    )
    print(f"[INFO] Embeddings shape={embeddings.shape}")

    n_neighbors_values = parse_int_list(args.n_neighbors_values)
    min_cluster_values = parse_int_list(args.min_cluster_size_values)
    cluster_method_values = parse_str_list(args.cluster_method_values)
    min_df_values = parse_int_list(args.min_df_values)
    reduce_n_values = parse_int_list(args.reduce_to_n_values)

    def objective(trial: optuna.trial.Trial) -> float:
        n_neighbors = trial.suggest_categorical("n_neighbors", n_neighbors_values)
        min_cluster_size = trial.suggest_categorical("min_cluster_size", min_cluster_values)
        cluster_method = trial.suggest_categorical("cluster_selection_method", cluster_method_values)
        min_df = trial.suggest_categorical("min_df", min_df_values)
        reduce_to_n = trial.suggest_categorical("reduce_to_n", reduce_n_values)

        model = build_model(
            embed_model=embed_model,
            stopwords=stopwords,
            n_neighbors=n_neighbors,
            min_cluster_size=min_cluster_size,
            cluster_selection_method=cluster_method,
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
            min_df_fallback = True
            used_min_df = 1
            model = build_model(
                embed_model=embed_model,
                stopwords=stopwords,
                n_neighbors=n_neighbors,
                min_cluster_size=min_cluster_size,
                cluster_selection_method=cluster_method,
                min_df=used_min_df,
                top_n_words=args.top_n_words,
                random_state=args.seed,
            )
            topics, probs = model.fit_transform(docs, embeddings=embeddings)

        if reduce_to_n > 0:
            model, topics, probs = reduce_topics_compat(
                model=model,
                docs=docs,
                topics=topics,
                probs=probs,
                target_k=reduce_to_n,
            )

        topic_count = len({int(t) for t in topics if int(t) != -1})
        outlier_rate = float(np.mean(np.array(topics) == -1))
        avg_prob = avg_max_probability(probs)
        diversity = topic_diversity(model, top_k=10)
        coherence = coherence_cv_safe(model, docs=docs, stopwords=stopwords, top_k=10)
        score, penalty, passes = compute_selection(
            coherence=coherence,
            diversity=diversity,
            avg_prob=avg_prob,
            outlier_rate=outlier_rate,
            topic_count=topic_count,
            cfg=cfg,
        )

        trial.set_user_attr("coherence_c_v", coherence)
        trial.set_user_attr("topic_diversity", diversity)
        trial.set_user_attr("outlier_rate", outlier_rate)
        trial.set_user_attr("avg_max_prob", avg_prob)
        trial.set_user_attr("topic_count", topic_count)
        trial.set_user_attr("penalty_score", penalty)
        trial.set_user_attr("passes_constraints", passes)
        trial.set_user_attr("effective_min_df", used_min_df)
        trial.set_user_attr("min_df_fallback", min_df_fallback)

        print(
            f"[TRIAL {trial.number}] "
            f"score={score:.4f} | coh={coherence:.3f} | div={diversity:.3f} | "
            f"outlier={outlier_rate:.1%} | avg_prob={avg_prob:.3f} | topics={topic_count} | "
            f"pass={passes} | params=(nn={n_neighbors},mcs={min_cluster_size},"
            f"method={cluster_method},min_df={used_min_df},n={reduce_to_n})"
        )
        return score

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    timeout = None if args.timeout_seconds <= 0 else args.timeout_seconds
    storage = args.storage.strip() or None

    if storage:
        study = optuna.create_study(
            study_name=args.study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )
    else:
        study = optuna.create_study(
            study_name=args.study_name,
            direction="maximize",
            sampler=sampler,
        )

    print(
        "[INFO] Starting Optuna search "
        f"(n_trials={args.n_trials}, timeout={timeout})"
    )
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=timeout,
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No completed Optuna trials.")

    rows = []
    for t in completed:
        row = {"trial_number": t.number, "selection_score": t.value}
        row.update(t.params)
        row.update(t.user_attrs)
        rows.append(row)
    results = pd.DataFrame(rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    results_csv = os.path.join(args.out_dir, "optuna_results.csv")
    results.to_csv(results_csv, index=False)

    best = study.best_trial
    print("\n=== BEST TRIAL ===")
    print(f"trial_number: {best.number}")
    print(f"selection_score: {best.value:.6f}")
    for k, v in best.params.items():
        print(f"{k}: {v}")
    for k in ["coherence_c_v", "topic_diversity", "outlier_rate", "avg_max_prob", "topic_count", "passes_constraints"]:
        print(f"{k}: {best.user_attrs.get(k)}")

    print("\n=== TOP 10 TRIALS ===")
    print(results.head(10).to_string(index=False))
    print(f"\n[INFO] Saved Optuna results -> {results_csv}")


if __name__ == "__main__":
    main()
