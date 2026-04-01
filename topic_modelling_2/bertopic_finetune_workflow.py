#!/usr/bin/env python3
"""
Fine-tune BERTopic workflow based on:
"Fine-Tune Your Topic Modeling Workflow with BERTopic" (Towards Data Science).

Pipeline stages:
1) Load + clean review text
2) Fit baseline BERTopic
3) Fit tuned BERTopic (UMAP/HDBSCAN changes)
4) Improve topic representations with n-grams
5) Optional: POS-filter tokenizer refinement
6) Optional: LLM-based topic representation

Outputs are written to --out-dir:
- baseline_topic_info.csv
- baseline_doc_topics.csv
- tuned_topic_info.csv
- tuned_doc_topics.csv
- tuned_ngrams_topic_info.csv
- tuned_ngrams_doc_topics.csv
- (optional) tuned_pos_topic_info.csv
- (optional) tuned_llm_topic_info.csv
- final_bertopic.model
- summary.md

Example:
python topic_modelling_2/bertopic_finetune_workflow.py \
  --db db/reviews.sqlite \
  --out-dir topic_modelling_2/output \
  --limit 500 \
  --use-pos-tokenizer
"""

import argparse
import json
import os
import random
import re
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Prevent numba/umap cache issues in restricted environments.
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
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

import hdbscan
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel


HEADER_PREFIX_RE = re.compile(
    r"^\s*(from|subject|organization|lines|writes|article)\s*:",
    re.IGNORECASE,
)
MULTI_SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?]) +")


@dataclass
class StageResult:
    name: str
    topic_count: int
    outlier_count: int
    outlier_rate: float
    avg_max_probability: float
    coherence_c_v: float
    topic_diversity: float
    topic_info_csv: str
    doc_topics_csv: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def resolve_db_path(db_arg: str) -> str:
    if os.path.exists(db_arg):
        return db_arg

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "..", db_arg),
        os.path.join(script_dir, "..", "db", "reviews.sqlite"),
    ]

    for c in candidates:
        c_abs = os.path.abspath(c)
        if os.path.exists(c_abs):
            return c_abs

    raise FileNotFoundError(
        f"Could not find SQLite DB at '{db_arg}'. "
        "Try --db db/reviews.sqlite from project root."
    )


def load_reviews(
    db_path: str,
    min_len: int,
    limit: int,
    seed: int,
) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT r.review_pk, r.startup_id, r.content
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
        df = df.sample(n=limit, random_state=seed).sort_index()

    return df.reset_index(drop=True)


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


def prepare_docs(
    df: pd.DataFrame,
    max_sentences: int,
    english_only: bool,
) -> Tuple[List[str], List[int], List[int]]:
    review_pks: List[int] = []
    startup_ids: List[int] = []
    docs_clean: List[str] = []

    for _, row in df.iterrows():
        raw = str(row["content"])
        cleaned = clean_for_embedding(raw, max_sentences=max_sentences)
        if not cleaned:
            continue
        if english_only and not is_englishish(cleaned):
            continue

        review_pks.append(int(row["review_pk"]))
        startup_ids.append(int(row["startup_id"]))
        docs_clean.append(cleaned)

    return docs_clean, review_pks, startup_ids


def build_topic_model(
    embedding_model: SentenceTransformer,
    n_neighbors: int,
    min_cluster_size: int,
    cluster_selection_method: str,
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

    vectorizer_model = CountVectorizer(stop_words="english")
    ctfidf_model = ClassTfidfTransformer()
    representation_model = KeyBERTInspired()

    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        top_n_words=top_n_words,
        calculate_probabilities=True,
        verbose=False,
    )


def ensure_embeddings(
    docs: Sequence[str],
    embedding_model: SentenceTransformer,
    cache_path: str,
    batch_size: int,
) -> np.ndarray:
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape[0] == len(docs):
            return arr
        print(
            "[WARN] Existing embedding cache has different number of rows. "
            "Recomputing embeddings."
        )

    emb = embedding_model.encode(
        list(docs),
        batch_size=batch_size,
        show_progress_bar=True,
    )
    emb = np.asarray(emb)
    np.save(cache_path, emb)
    return emb


def load_embedding_model(model_name: str, local_files_only: bool) -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name, local_files_only=local_files_only)
    except TypeError:
        # Older sentence-transformers versions may not support local_files_only.
        return SentenceTransformer(model_name)
    except Exception as exc:
        if local_files_only:
            raise RuntimeError(
                f"Could not load embedding model '{model_name}' from local files only. "
                "Download it once with internet access, then rerun with --local-files-only."
            ) from exc
        raise


def _max_prob_for_doc(probs: Optional[np.ndarray], idx: int) -> float:
    if probs is None:
        return 1.0

    if isinstance(probs, np.ndarray):
        if probs.ndim == 2:
            return float(np.max(probs[idx]))
        if probs.ndim == 1:
            return float(probs[idx])

    return 1.0


def compute_topic_diversity(model: BERTopic, top_k: int = 10) -> float:
    topic_info = model.get_topic_info()
    topic_ids = [int(t) for t in topic_info["Topic"].tolist() if int(t) != -1]

    all_terms: List[str] = []
    for tid in topic_ids:
        words = model.get_topic(tid) or []
        for w, _ in words[:top_k]:
            term = str(w).strip().lower()
            if term:
                all_terms.append(term)

    if not all_terms:
        return float("nan")
    return float(len(set(all_terms)) / len(all_terms))


def compute_coherence_cv(
    model: BERTopic,
    docs: Sequence[str],
    top_k: int = 10,
) -> float:
    analyzer = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 1),
    ).build_analyzer()

    texts_tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts_tokens)

    topic_info = model.get_topic_info()
    topic_ids = [int(t) for t in topic_info["Topic"].tolist() if int(t) != -1]

    topic_words: List[List[str]] = []
    for tid in topic_ids:
        words = model.get_topic(tid) or []
        toks: List[str] = []
        for w, _ in words[:top_k]:
            s = str(w).strip().lower()
            # Coherence tokens should align with unigram analyzer output.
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


def format_float(v: float) -> str:
    if isinstance(v, float) and np.isnan(v):
        return "nan"
    return f"{v:.3f}"


def save_stage_outputs(
    model: BERTopic,
    stage_name: str,
    docs: Sequence[str],
    review_pks: Sequence[int],
    startup_ids: Sequence[int],
    topics: Sequence[int],
    probs: Optional[np.ndarray],
    out_dir: str,
) -> StageResult:
    info = model.get_topic_info().copy()
    topic_info_csv = os.path.join(out_dir, f"{stage_name}_topic_info.csv")
    info.to_csv(topic_info_csv, index=False)

    rows = []
    for i, topic_id in enumerate(topics):
        rows.append(
            {
                "doc_index": i,
                "review_pk": int(review_pks[i]),
                "startup_id": int(startup_ids[i]),
                "topic_id": int(topic_id),
                "max_probability": _max_prob_for_doc(probs, i),
                "clean_text": docs[i],
            }
        )
    doc_df = pd.DataFrame(rows)
    doc_topics_csv = os.path.join(out_dir, f"{stage_name}_doc_topics.csv")
    doc_df.to_csv(doc_topics_csv, index=False)

    topic_ids = [int(t) for t in topics]
    outlier_count = sum(t == -1 for t in topic_ids)
    valid_topic_count = len({t for t in topic_ids if t != -1})
    avg_prob = float(np.mean(doc_df["max_probability"].to_numpy()))
    outlier_rate = outlier_count / max(1, len(topic_ids))
    coherence_c_v = compute_coherence_cv(model=model, docs=docs, top_k=10)
    topic_diversity = compute_topic_diversity(model=model, top_k=10)

    return StageResult(
        name=stage_name,
        topic_count=valid_topic_count,
        outlier_count=outlier_count,
        outlier_rate=outlier_rate,
        avg_max_probability=avg_prob,
        coherence_c_v=coherence_c_v,
        topic_diversity=topic_diversity,
        topic_info_csv=topic_info_csv,
        doc_topics_csv=doc_topics_csv,
    )


def print_stage_metrics(stage: StageResult) -> None:
    print(
        "[METRICS] "
        f"{stage.name}: "
        f"coherence_c_v={format_float(stage.coherence_c_v)} | "
        f"topic_diversity={format_float(stage.topic_diversity)} | "
        f"outlier_rate={stage.outlier_rate:.1%} | "
        f"avg_max_prob={stage.avg_max_probability:.3f}"
    )
    print(
        "[CHECK] "
        f"{stage.name}: review "
        f"`{os.path.basename(stage.topic_info_csv)}` and "
        f"`{os.path.basename(stage.doc_topics_csv)}` for manual validation."
    )


def fit_and_save_stage(
    model: BERTopic,
    stage_name: str,
    docs: Sequence[str],
    review_pks: Sequence[int],
    startup_ids: Sequence[int],
    embeddings: np.ndarray,
    out_dir: str,
) -> Tuple[BERTopic, Sequence[int], Optional[np.ndarray], StageResult]:
    topics, probs = model.fit_transform(list(docs), embeddings=embeddings)
    result = save_stage_outputs(
        model=model,
        stage_name=stage_name,
        docs=docs,
        review_pks=review_pks,
        startup_ids=startup_ids,
        topics=topics,
        probs=probs,
        out_dir=out_dir,
    )
    return model, topics, probs, result


def apply_ngram_representation(
    model: BERTopic,
    docs: Sequence[str],
) -> None:
    model.update_topics(
        docs=list(docs),
        vectorizer_model=CountVectorizer(
            stop_words="english",
            ngram_range=(2, 3),
        ),
    )


def apply_pos_tokenizer_representation(
    model: BERTopic,
    docs: Sequence[str],
) -> None:
    try:
        import spacy
    except Exception as exc:
        raise RuntimeError(
            "spaCy is not installed. Install with: pip install spacy"
        ) from exc

    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except Exception as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is missing. "
            "Install with: python -m spacy download en_core_web_sm"
        ) from exc

    meaningful_bigrams = {
        ("ADJ", "NOUN"),
        ("NOUN", "NOUN"),
        ("VERB", "NOUN"),
    }

    class ImprovedTokenizer:
        def __call__(self, text: str) -> List[str]:
            doc = nlp(text[:3000])
            tokens = [
                (tok.lemma_.lower(), tok.pos_)
                for tok in doc
                if tok.is_alpha
            ]
            out: List[str] = []
            for i in range(len(tokens) - 1):
                lemma1, pos1 = tokens[i]
                lemma2, pos2 = tokens[i + 1]
                if (pos1, pos2) in meaningful_bigrams:
                    out.append(f"{lemma1} {lemma2}")
            return out

    model.update_topics(
        docs=list(docs),
        vectorizer_model=CountVectorizer(
            tokenizer=ImprovedTokenizer(),
            token_pattern=None,
            lowercase=True,
        ),
    )


def apply_llm_representation(
    model: BERTopic,
    docs: Sequence[str],
    llm_model: str,
    delay_seconds: int,
) -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set; cannot run LLM representation."
        )

    try:
        from openai import OpenAI as OpenAIClient
        from bertopic.representation import OpenAI as BERTopicOpenAI
    except Exception as exc:
        raise RuntimeError(
            "OpenAI dependencies unavailable. Install/upgrade openai + bertopic."
        ) from exc

    client = OpenAIClient(api_key=api_key)
    rep_model = BERTopicOpenAI(
        client=client,
        model=llm_model,
        delay_in_seconds=delay_seconds,
    )
    model.update_topics(docs=list(docs), representation_model=rep_model)


def _parse_title_summary(raw: str) -> Tuple[str, str]:
    raw = (raw or "").strip()
    if not raw:
        return "Untitled Topic", ""

    # Preferred format: strict JSON.
    try:
        obj = json.loads(raw)
        title = str(obj.get("title", "")).strip()
        summary = str(obj.get("summary", "")).strip()
        if title:
            return title, summary
    except Exception:
        pass

    # Fallback: line-based parsing.
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return "Untitled Topic", ""

    title = lines[0]
    title = title.removeprefix("Title:").strip()
    summary = " ".join(lines[1:]).removeprefix("Summary:").strip()
    return title or "Untitled Topic", summary


def generate_openai_topic_summaries(
    model: BERTopic,
    docs: Sequence[str],
    llm_model: str,
    out_dir: str,
) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set; cannot generate OpenAI topic summaries."
        )

    try:
        from openai import OpenAI as OpenAIClient
    except Exception as exc:
        raise RuntimeError("openai package is required for topic summaries.") from exc

    client = OpenAIClient(api_key=api_key)
    info = model.get_topic_info()
    topic_ids = [int(t) for t in info["Topic"].tolist() if int(t) != -1]

    rows = []
    label_map: dict[int, str] = {}

    for topic_id in topic_ids:
        doc_idxs = [i for i, t in enumerate(model.topics_) if int(t) == topic_id]
        sample_docs = [docs[i] for i in doc_idxs[:3]]
        if not sample_docs:
            continue

        joined = "\n\n---\n\n".join(sample_docs)
        if len(joined) > 5000:
            joined = joined[:5000]

        prompt = (
            "You summarize topic clusters.\n"
            "Given sample documents from one cluster, return strict JSON with keys "
            '"title" and "summary".\n'
            "Rules:\n"
            "- title: 2-6 words\n"
            "- summary: 1-2 sentences, concrete and neutral\n"
            "- no markdown, no extra keys\n\n"
            f"Documents:\n{joined}"
        )

        resp = client.chat.completions.create(
            model=llm_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "You are a precise topic summarizer."},
                {"role": "user", "content": prompt},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        title, summary = _parse_title_summary(raw)
        label_map[topic_id] = title

        rows.append(
            {
                "topic_id": topic_id,
                "title": title,
                "summary": summary,
                "sample_docs_used": len(sample_docs),
            }
        )

    if label_map:
        model.set_topic_labels(label_map)

    out_csv = os.path.join(out_dir, "tuned_llm_topic_summaries.csv")
    pd.DataFrame(rows).sort_values("topic_id").to_csv(out_csv, index=False)
    return out_csv


def write_summary(
    out_dir: str,
    args: argparse.Namespace,
    rows_used: int,
    stages: List[StageResult],
    cache_path: str,
    final_model_path: str,
) -> None:
    lines = [
        "# BERTopic Fine-Tune Workflow",
        "",
        "## Run Settings",
        f"- db: `{args.db}`",
        f"- out_dir: `{out_dir}`",
        f"- rows_used: **{rows_used}**",
        f"- min_len: **{args.min_len}**",
        f"- limit: **{args.limit}**",
        f"- english_only: **{args.english_only}**",
        f"- embed_model: `{args.embed_model}`",
        f"- embedding_cache: `{cache_path}`",
        "",
        "## Stage Metrics",
    ]

    for s in stages:
        lines.extend(
            [
                f"### {s.name}",
                f"- topics (excl. -1): **{s.topic_count}**",
                f"- outliers: **{s.outlier_count}** ({s.outlier_rate:.1%})",
                f"- avg max_probability: **{s.avg_max_probability:.3f}**",
                f"- coherence (c_v): **{format_float(s.coherence_c_v)}**",
                f"- topic diversity: **{format_float(s.topic_diversity)}**",
                f"- topic_info_csv: `{os.path.basename(s.topic_info_csv)}`",
                f"- doc_topics_csv: `{os.path.basename(s.doc_topics_csv)}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Artifacts",
            f"- final_model: `{final_model_path}`",
            "",
        ]
    )

    summary_path = os.path.join(out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--out-dir", default="topic_modelling_2/output")
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--limit", type=int, default=500, help="0 means use all rows")
    ap.add_argument("--max-sentences", type=int, default=5)
    ap.add_argument("--english-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load sentence-transformer from local cache only (offline mode).",
    )
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--embedding-cache", default="")

    ap.add_argument("--top-n-words", type=int, default=10)

    ap.add_argument("--baseline-n-neighbors", type=int, default=10)
    ap.add_argument("--baseline-min-cluster-size", type=int, default=15)
    ap.add_argument(
        "--baseline-cluster-selection",
        choices=["eom", "leaf"],
        default="eom",
    )

    ap.add_argument("--tuned-n-neighbors", type=int, default=5)
    ap.add_argument("--tuned-min-cluster-size", type=int, default=5)
    ap.add_argument(
        "--tuned-cluster-selection",
        choices=["eom", "leaf"],
        default="leaf",
    )

    ap.add_argument("--use-pos-tokenizer", action="store_true")
    ap.add_argument("--use-llm-representation", action="store_true")
    ap.add_argument(
        "--use-openai-topic-summaries",
        action="store_true",
        help="Generate OpenAI title/summary per topic and save to CSV.",
    )
    ap.add_argument("--llm-model", default="gpt-4o-mini")
    ap.add_argument("--llm-delay-seconds", type=int, default=5)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    db_path = resolve_db_path(args.db)
    args.db = db_path

    print("[INFO] Loading reviews...")
    df = load_reviews(
        db_path=db_path,
        min_len=args.min_len,
        limit=args.limit,
        seed=args.seed,
    )
    print(f"[INFO] Loaded {len(df)} rows from DB")

    docs, review_pks, startup_ids = prepare_docs(
        df=df,
        max_sentences=args.max_sentences,
        english_only=args.english_only,
    )
    if not docs:
        raise RuntimeError("No documents left after cleaning/filtering.")
    print(f"[INFO] Documents after cleaning/filtering: {len(docs)}")

    embedding_model = load_embedding_model(
        model_name=args.embed_model,
        local_files_only=args.local_files_only,
    )
    cache_path = args.embedding_cache.strip()
    if not cache_path:
        cache_path = os.path.join(out_dir, "embeddings.npy")
    cache_path = os.path.abspath(cache_path)

    print("[INFO] Building/loading embeddings...")
    embeddings = ensure_embeddings(
        docs=docs,
        embedding_model=embedding_model,
        cache_path=cache_path,
        batch_size=args.embedding_batch_size,
    )
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    stages: List[StageResult] = []

    print("[INFO] Fitting baseline BERTopic...")
    baseline_model = build_topic_model(
        embedding_model=embedding_model,
        n_neighbors=args.baseline_n_neighbors,
        min_cluster_size=args.baseline_min_cluster_size,
        cluster_selection_method=args.baseline_cluster_selection,
        top_n_words=args.top_n_words,
        random_state=args.seed,
    )
    baseline_model, _, _, baseline_stage = fit_and_save_stage(
        model=baseline_model,
        stage_name="baseline",
        docs=docs,
        review_pks=review_pks,
        startup_ids=startup_ids,
        embeddings=embeddings,
        out_dir=out_dir,
    )
    stages.append(baseline_stage)
    print_stage_metrics(baseline_stage)

    print("[INFO] Fitting tuned BERTopic...")
    tuned_model = build_topic_model(
        embedding_model=embedding_model,
        n_neighbors=args.tuned_n_neighbors,
        min_cluster_size=args.tuned_min_cluster_size,
        cluster_selection_method=args.tuned_cluster_selection,
        top_n_words=args.top_n_words,
        random_state=args.seed,
    )
    tuned_model, tuned_topics, tuned_probs, tuned_stage = fit_and_save_stage(
        model=tuned_model,
        stage_name="tuned",
        docs=docs,
        review_pks=review_pks,
        startup_ids=startup_ids,
        embeddings=embeddings,
        out_dir=out_dir,
    )
    stages.append(tuned_stage)
    print_stage_metrics(tuned_stage)

    print("[INFO] Updating tuned model with n-gram representation...")
    apply_ngram_representation(tuned_model, docs=docs)
    ngram_stage = save_stage_outputs(
        model=tuned_model,
        stage_name="tuned_ngrams",
        docs=docs,
        review_pks=review_pks,
        startup_ids=startup_ids,
        topics=tuned_topics,
        probs=tuned_probs,
        out_dir=out_dir,
    )
    stages.append(ngram_stage)
    print_stage_metrics(ngram_stage)

    if args.use_pos_tokenizer:
        print("[INFO] Updating tuned model with POS-filter tokenizer...")
        apply_pos_tokenizer_representation(tuned_model, docs=docs)
        pos_stage = save_stage_outputs(
            model=tuned_model,
            stage_name="tuned_pos",
            docs=docs,
            review_pks=review_pks,
            startup_ids=startup_ids,
            topics=tuned_topics,
            probs=tuned_probs,
            out_dir=out_dir,
        )
        stages.append(pos_stage)
        print_stage_metrics(pos_stage)

    if args.use_llm_representation:
        print("[INFO] Updating tuned model with LLM representation...")
        apply_llm_representation(
            model=tuned_model,
            docs=docs,
            llm_model=args.llm_model,
            delay_seconds=args.llm_delay_seconds,
        )
        llm_stage = save_stage_outputs(
            model=tuned_model,
            stage_name="tuned_llm",
            docs=docs,
            review_pks=review_pks,
            startup_ids=startup_ids,
            topics=tuned_topics,
            probs=tuned_probs,
            out_dir=out_dir,
        )
        stages.append(llm_stage)
        print_stage_metrics(llm_stage)

    if args.use_openai_topic_summaries:
        print("[INFO] Generating OpenAI topic titles/summaries...")
        llm_summary_csv = generate_openai_topic_summaries(
            model=tuned_model,
            docs=docs,
            llm_model=args.llm_model,
            out_dir=out_dir,
        )
        print(f"[INFO] Topic summaries -> {llm_summary_csv}")

    final_model_path = os.path.join(out_dir, "final_bertopic.model")
    tuned_model.save(
        final_model_path,
        serialization="safetensors",
        # Save pointer so BERTopic can reconstruct embeddings on reload.
        save_embedding_model=args.embed_model,
    )
    print(f"[INFO] Saved model -> {final_model_path}")

    write_summary(
        out_dir=out_dir,
        args=args,
        rows_used=len(docs),
        stages=stages,
        cache_path=cache_path,
        final_model_path=final_model_path,
    )
    print(f"[INFO] Summary -> {os.path.join(out_dir, 'summary.md')}")


if __name__ == "__main__":
    main()
