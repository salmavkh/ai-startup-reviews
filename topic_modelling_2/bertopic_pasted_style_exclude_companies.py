#!/usr/bin/env python3
"""
BERTopic run based on pasted-script style, with company-name exclusion.

Requested defaults:
- min_cluster_size = 80
- min_df = 5
- n = 30

Workflow mapping (from BERTopic article):
1) Embeddings
2) UMAP dimensionality reduction
3) HDBSCAN clustering
3b) Optional BERTopic outlier reduction
4) Topic representation (optional n-gram update)
5) Optional LLM-based representation + topic summaries
"""

import argparse
import json
import os
import re
import sqlite3
from typing import Any, List, Sequence, Tuple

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
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
import hdbscan
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from umap import UMAP


def load_dotenv_if_present(dotenv_path: str = ".env") -> None:
    """
    Minimal .env loader so API keys work without shell `source`.
    Supports lines like:
      OPENAI_API_KEY=...
      export OPENAI_API_KEY=...
    """
    if not os.path.exists(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        # Non-fatal: if .env is malformed we fall back to regular env vars.
        return


def parse_int_pair(s: str) -> Tuple[int, int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated integers, got: {s}")
    a, b = int(parts[0]), int(parts[1])
    if a <= 0 or b <= 0 or a > b:
        raise ValueError(f"Invalid ngram range: {s}")
    return a, b


def load_company_stopwords(conn: sqlite3.Connection) -> set[str]:
    df = pd.read_sql_query("SELECT name FROM startups WHERE name IS NOT NULL", conn)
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
    print(f"[INFO] Loaded {len(words)} company stopwords")
    return words


def build_stopwords(conn: sqlite3.Connection) -> set[str]:
    return set(ENGLISH_STOP_WORDS) | load_company_stopwords(conn) | {
        "app", "apps", "ai", "ai-powered", "update", "version", "issue", "problem",
        "bug", "fix", "fixed", "please", "thanks", "thank", "ok", "okay",
        "using", "use", "used", "make", "made", "works", "working",
        "really", "thing", "things", "cant", "cannot", "didnt", "doesnt", "dont",
        "im", "ive", "youre", "theyre", "also", "like", "very",
        "get", "got", "good", "great", "nice", "best", "etc",
    }


def build_vectorizer(stopwords: set[str], min_df: int) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=min_df,
    )


def build_coherence_analyzer(stopwords: set[str]):
    return TfidfVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
    ).build_analyzer()


def load_reviews(conn: sqlite3.Connection, min_len: int, limit: int) -> pd.DataFrame:
    df = pd.read_sql_query(
        """
        SELECT r.review_pk, r.content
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
    if limit > 0 and len(df) > limit:
        df = df.sample(n=limit, random_state=42).sort_index()
    return df.reset_index(drop=True)


def load_embedder(model_name: str, local_files_only: bool) -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name, local_files_only=local_files_only)
    except TypeError:
        return SentenceTransformer(model_name)


def ensure_embeddings(
    docs: Sequence[str],
    embedder: SentenceTransformer,
    cache_path: str,
    batch_size: int,
) -> np.ndarray:
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape[0] == len(docs):
            return arr
        print("[WARN] Embedding cache size mismatch, recomputing.")

    emb = embedder.encode(list(docs), batch_size=batch_size, show_progress_bar=True)
    emb = np.asarray(emb)
    np.save(cache_path, emb)
    return emb


def reduce_topics_compat(
    model: BERTopic,
    docs: Sequence[str],
    topics: Sequence[int],
    probs: np.ndarray | None,
    target_k: int,
) -> Tuple[BERTopic, Sequence[int], np.ndarray | None]:
    try:
        model = model.reduce_topics(docs, topics=topics, probabilities=probs, nr_topics=target_k)
    except TypeError:
        try:
            out = model.reduce_topics(docs, nr_topics=target_k)
            if isinstance(out, tuple):
                model = out[0]
        except TypeError:
            model = model.reduce_topics(docs, topics, probs, target_k)
    new_topics, new_probs = model.transform(docs)
    return model, new_topics, new_probs


def clean_top_words(word_tuples, top_n: int, stopwords: set[str]) -> str:
    out: List[str] = []
    for pair in (word_tuples or []):
        if not isinstance(pair, (list, tuple)) or len(pair) < 1:
            continue
        w: Any = pair[0]
        s = str(w).strip()
        if not s or s.lower() in stopwords:
            continue
        out.append(s)
    return ", ".join(out[:top_n])


def compute_coherence(topic_model: BERTopic, docs: List[str], analyzer, top_n: int) -> float:
    texts_tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts_tokens)
    topic_words: List[List[str]] = []
    for t in topic_model.get_topic_info()["Topic"].tolist():
        if int(t) == -1:
            continue
        toks: List[str] = []
        for w, _ in (topic_model.get_topic(int(t)) or [])[:top_n]:
            s = str(w).strip().lower()
            if not s:
                continue
            if s in dictionary.token2id:
                toks.append(s)
            elif " " in s:
                toks.extend([p for p in s.split() if p in dictionary.token2id])
        if toks:
            seen = set()
            uniq = []
            for tok in toks:
                if tok not in seen:
                    seen.add(tok)
                    uniq.append(tok)
            topic_words.append(uniq)
    if not topic_words:
        return 0.0
    try:
        score = float(
            CoherenceModel(
                topics=topic_words,
                texts=texts_tokens,
                dictionary=dictionary,
                coherence="c_v",
            ).get_coherence()
        )
        return 0.0 if np.isnan(score) else score
    except Exception:
        return 0.0


def compute_topic_diversity(topic_model: BERTopic, top_k: int = 10) -> float:
    terms: List[str] = []
    for t in topic_model.get_topic_info()["Topic"].tolist():
        if int(t) == -1:
            continue
        for w, _ in (topic_model.get_topic(int(t)) or [])[:top_k]:
            s = str(w).strip().lower()
            if s:
                terms.append(s)
    if not terms:
        return 0.0
    return float(len(set(terms)) / len(terms))


def extract_topic_terms(topic_model: BERTopic, top_k: int = 10) -> List[str]:
    terms: List[str] = []
    for t in topic_model.get_topic_info()["Topic"].tolist():
        if int(t) == -1:
            continue
        for w, _ in (topic_model.get_topic(int(t)) or [])[:top_k]:
            s = str(w).strip().lower()
            if s:
                terms.append(s)
    return terms


def topic_diversity_from_terms(terms: Sequence[str]) -> float:
    if not terms:
        return 0.0
    return float(len(set(terms)) / len(terms))


def avg_max_prob(probs: np.ndarray | None) -> float:
    if probs is None:
        return 1.0
    if probs.ndim == 1:
        return float(np.mean(probs))
    return float(np.mean(np.max(probs, axis=1)))


def reduce_outliers_compat(
    model: BERTopic,
    docs: Sequence[str],
    topics: Sequence[int],
    strategy: str,
    threshold: float,
    probs: np.ndarray | None,
    embeddings: np.ndarray | None,
) -> List[int]:
    docs_list = list(docs)
    topics_list = [int(t) for t in topics]

    kwargs = {"strategy": strategy, "threshold": threshold}
    if probs is not None and strategy in {"probabilities", "distributions"}:
        kwargs["probabilities"] = probs
    if embeddings is not None and strategy == "embeddings":
        kwargs["embeddings"] = embeddings

    try:
        return [int(t) for t in model.reduce_outliers(docs_list, topics_list, **kwargs)]
    except TypeError:
        kwargs.pop("threshold", None)
        try:
            return [int(t) for t in model.reduce_outliers(docs_list, topics_list, **kwargs)]
        except TypeError:
            # Older BERTopic versions may only accept docs + topics + strategy.
            return [int(t) for t in model.reduce_outliers(docs_list, topics_list, strategy=strategy)]


def redact_company_terms(text: str, company_terms: set[str]) -> str:
    s = (text or "").lower()
    if not s:
        return s

    phrase_terms = sorted([t for t in company_terms if " " in t], key=len, reverse=True)
    for p in phrase_terms:
        pat = re.compile(rf"\b{re.escape(p)}\b")
        s = pat.sub(" ", s)

    token_terms = {t for t in company_terms if " " not in t}
    toks = re.findall(r"[a-z0-9_]+", s)
    toks = [t for t in toks if t not in token_terms]
    return " ".join(toks)


def sanitize_llm_topic_text(text: str, company_terms: set[str]) -> str:
    """
    Remove company/app references from generated LLM text.
    """
    s = str(text or "").strip()
    if not s:
        return ""

    banned = set(company_terms) | {
        "app", "apps", "application", "applications",
        "company", "companies", "startup", "startups",
    }

    phrase_terms = sorted([t for t in banned if " " in t], key=len, reverse=True)
    for p in phrase_terms:
        if len(p) < 3:
            continue
        s = re.sub(rf"\b{re.escape(p)}\b", " ", s, flags=re.IGNORECASE)

    token_terms = sorted([t for t in banned if " " not in t], key=len, reverse=True)
    for t in token_terms:
        if len(t) < 3:
            continue
        s = re.sub(rf"\b{re.escape(t)}\b", " ", s, flags=re.IGNORECASE)

    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-")
    return s


def build_llm_docs_without_companies(
    docs: Sequence[str],
    company_terms: set[str],
) -> List[str]:
    cleaned: List[str] = []
    for d in docs:
        r = redact_company_terms(d, company_terms)
        cleaned.append(r if r.strip() else "review text redacted for company names")
    return cleaned


def apply_llm_representation(topic_model: BERTopic, docs: Sequence[str], llm_model: str, delay_seconds: int) -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot run --use-llm-representation.")

    try:
        from openai import OpenAI as OpenAIClient
        from bertopic.representation import OpenAI as BERTopicOpenAI
    except Exception as exc:
        raise RuntimeError("OpenAI dependencies unavailable. Install/upgrade openai + bertopic.") from exc

    client = OpenAIClient(api_key=api_key)
    rep_model = BERTopicOpenAI(client=client, model=llm_model, delay_in_seconds=delay_seconds)
    topic_model.update_topics(docs=list(docs), representation_model=rep_model)


def _parse_title_summary(raw: str) -> Tuple[str, str]:
    raw = (raw or "").strip()
    if not raw:
        return "Untitled Topic", ""
    try:
        obj = json.loads(raw)
        title = str(obj.get("title", "")).strip()
        summary = str(obj.get("summary", "")).strip()
        if title:
            return title, summary
    except Exception:
        pass
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return "Untitled Topic", ""
    title = lines[0].removeprefix("Title:").strip() or "Untitled Topic"
    summary = " ".join(lines[1:]).removeprefix("Summary:").strip()
    return title, summary


def looks_bad_title(title: str) -> bool:
    s = str(title or "").strip().lower()
    if not s:
        return True
    if s in {"untitled topic", "topic", "n/a", "na", "none"}:
        return True
    if s.startswith("{") or s.startswith("["):
        return True
    if len(s.split()) > 12:
        return True
    return False


def generate_openai_topic_summaries(
    topic_model: BERTopic,
    docs: Sequence[str],
    llm_model: str,
    out_dir: str,
    company_terms: set[str],
    stopwords: set[str],
) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot run --use-openai-topic-summaries.")

    try:
        from openai import OpenAI as OpenAIClient
    except Exception as exc:
        raise RuntimeError("openai package is required for topic summaries.") from exc

    client = OpenAIClient(api_key=api_key)
    topic_ids = [int(t) for t in topic_model.get_topic_info()["Topic"].tolist() if int(t) != -1]

    rows = []
    label_map: dict[int, str] = {}
    for topic_id in topic_ids:
        doc_idxs = [i for i, t in enumerate(topic_model.topics_) if int(t) == topic_id]
        sample_docs = [docs[i] for i in doc_idxs[:3]]
        if not sample_docs:
            continue
        joined = "\n\n---\n\n".join(sample_docs)
        if len(joined) > 5000:
            joined = joined[:5000]

        prompt = (
            "You summarize topic clusters.\n"
            "Return strict JSON with keys title and summary.\n"
            "title: 2-6 words; summary: 1-2 concise sentences.\n\n"
            "Hard constraints:\n"
            "- Do NOT mention any brand, company, product, or startup names.\n"
            "- Do NOT use the words: app, apps, company, companies, startup, startups.\n"
            "- Keep wording generic and theme-focused.\n\n"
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
        title = sanitize_llm_topic_text(title, company_terms)
        summary = sanitize_llm_topic_text(summary, company_terms)
        if not title or looks_bad_title(title):
            fallback = clean_top_words(topic_model.get_topic(topic_id), top_n=4, stopwords=stopwords)
            title = sanitize_llm_topic_text(fallback, company_terms) or f"Topic {topic_id}"
        if not summary:
            summary = f"Theme around {title.lower()}."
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
        topic_model.set_topic_labels(label_map)

    out_csv = os.path.join(out_dir, "openai_topic_summaries.csv")
    pd.DataFrame(rows).sort_values("topic_id").to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    load_dotenv_if_present(".env")

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--n", type=int, default=30, help="target topics after reduction (0 = no reduction)")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="0 means use all rows")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--embedding-cache", default="")
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--out-root", default="topic_modelling_2/bertopic_pasted_style")
    ap.add_argument("--top-n-words", type=int, default=12)
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=80)
    ap.add_argument("--cluster-selection-method", choices=["eom", "leaf"], default="eom")
    ap.add_argument("--umap-n-neighbors", type=int, default=15)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--apply-outlier-reduction", action="store_true")
    ap.add_argument(
        "--outlier-strategy",
        choices=["probabilities", "distributions", "c-tf-idf", "embeddings"],
        default="distributions",
    )
    ap.add_argument(
        "--outlier-threshold",
        type=float,
        default=0.0,
        help="Passed to BERTopic.reduce_outliers (higher = stricter reassignment).",
    )
    ap.add_argument("--apply-ngram-update", action="store_true")
    ap.add_argument(
        "--ngram-range",
        default="2,3",
        help="Used only with --apply-ngram-update. Format: start,end (e.g. 2,3)",
    )
    ap.add_argument("--use-llm-representation", action="store_true")
    ap.add_argument("--use-openai-topic-summaries", action="store_true")
    ap.add_argument("--llm-model", default="gpt-4o-mini")
    ap.add_argument("--llm-delay-seconds", type=int, default=5)
    args = ap.parse_args()

    out_dir = f"{args.out_root}_n{args.n}"
    os.makedirs(out_dir, exist_ok=True)

    conn = sqlite3.connect(args.db)
    try:
        company_stop = load_company_stopwords(conn)
        stopwords = set(ENGLISH_STOP_WORDS) | company_stop | {
            "app", "apps", "ai", "ai-powered", "update", "version", "issue", "problem",
            "bug", "fix", "fixed", "please", "thanks", "thank", "ok", "okay",
            "using", "use", "used", "make", "made", "works", "working",
            "really", "thing", "things", "cant", "cannot", "didnt", "doesnt", "dont",
            "im", "ive", "youre", "theyre", "also", "like", "very",
            "get", "got", "good", "great", "nice", "best", "etc",
        }
        vectorizer_model = build_vectorizer(stopwords, args.min_df)
        analyzer = build_coherence_analyzer(stopwords)
        df = load_reviews(conn, args.min_len, args.limit)
    finally:
        conn.close()

    docs = df["content"].astype(str).tolist()
    print(f"[INFO] Loaded {len(docs)} reviews")
    if not docs:
        raise RuntimeError("No reviews loaded.")

    print("[STEP 1] Embeddings")
    embedder = load_embedder(args.embed_model, args.local_files_only)
    cache_path = args.embedding_cache.strip() or os.path.join(out_dir, "embeddings.npy")
    cache_path = os.path.abspath(cache_path)
    print(f"[INFO] Building/loading embeddings -> {cache_path}")
    embeddings = ensure_embeddings(docs, embedder, cache_path, args.embedding_batch_size)
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    def make_topic_model(min_df_value: int) -> BERTopic:
        return BERTopic(
            embedding_model=embedder,
            # STEP 2: UMAP dimensionality reduction
            umap_model=UMAP(
                n_neighbors=args.umap_n_neighbors,
                n_components=5,
                min_dist=0.0,
                metric="cosine",
                random_state=42,
            ),
            # STEP 3: HDBSCAN clustering
            hdbscan_model=hdbscan.HDBSCAN(
                min_cluster_size=args.hdbscan_min_cluster_size,
                min_samples=None,
                metric="euclidean",
                cluster_selection_method=args.cluster_selection_method,
                prediction_data=True,
            ),
            vectorizer_model=build_vectorizer(stopwords, min_df_value),
            top_n_words=args.top_n_words,
            calculate_probabilities=True,
            verbose=False,
        )

    print("[STEP 2-3] UMAP + HDBSCAN fit")
    effective_min_df = args.min_df
    topic_model = make_topic_model(effective_min_df)
    try:
        topics, probs = topic_model.fit_transform(docs, embeddings=embeddings)
    except ValueError as exc:
        if "max_df corresponds to < documents than min_df" not in str(exc):
            raise
        print(
            "[WARN] min_df is too high for this run's topic-document count; "
            "retrying with min_df=1"
        )
        effective_min_df = 1
        topic_model = make_topic_model(effective_min_df)
        topics, probs = topic_model.fit_transform(docs, embeddings=embeddings)
    if args.n > 0:
        topic_model, topics, probs = reduce_topics_compat(topic_model, docs, topics, probs, args.n)

    topics_before_outlier = [int(t) for t in topics]
    outlier_rate_before = float(np.mean(np.array(topics_before_outlier) == -1))
    reassigned_outliers = 0
    changed_assignments = 0

    if args.apply_outlier_reduction:
        print(
            f"[STEP 3b] Reducing outliers with strategy={args.outlier_strategy} "
            f"(threshold={args.outlier_threshold})..."
        )
        reduced_topics = reduce_outliers_compat(
            model=topic_model,
            docs=docs,
            topics=topics_before_outlier,
            strategy=args.outlier_strategy,
            threshold=args.outlier_threshold,
            probs=probs,
            embeddings=embeddings,
        )
        before_arr = np.array(topics_before_outlier, dtype=int)
        after_arr = np.array(reduced_topics, dtype=int)
        reassigned_outliers = int(np.sum((before_arr == -1) & (after_arr != -1)))
        changed_assignments = int(np.sum(before_arr != after_arr))
        topics = reduced_topics
        topic_model.update_topics(docs=list(docs), topics=list(topics))
        print(
            f"[INFO] Outlier reduction changed {changed_assignments} assignments "
            f"(reassigned outliers={reassigned_outliers})"
        )

    # STEP 4: representation refinement via n-gram vectorizer (optional)
    if args.apply_ngram_update:
        ng_a, ng_b = parse_int_pair(args.ngram_range)
        print(f"[STEP 4] Updating topic representation with n-grams ({ng_a},{ng_b})...")
        topic_model.update_topics(
            docs=list(docs),
            vectorizer_model=CountVectorizer(
                lowercase=True,
                stop_words=list(stopwords),
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(ng_a, ng_b),
                min_df=max(1, effective_min_df),
            ),
        )

    # Snapshot raw topic terms BEFORE any LLM/OpenAI representation updates.
    raw_terms_for_diversity = extract_topic_terms(topic_model, top_k=10)

    # LLM steps use a de-branded view of docs to reduce company-name leakage in summaries/titles.
    llm_docs = build_llm_docs_without_companies(docs, company_stop)

    llm_summary_csv = ""
    if args.use_llm_representation:
        print("[STEP 5] Updating topic representation with OpenAI...")
        apply_llm_representation(
            topic_model=topic_model,
            docs=llm_docs,
            llm_model=args.llm_model,
            delay_seconds=args.llm_delay_seconds,
        )

    if args.use_openai_topic_summaries:
        print("[STEP 5] Generating OpenAI topic titles/summaries...")
        llm_summary_csv = generate_openai_topic_summaries(
            topic_model=topic_model,
            docs=llm_docs,
            llm_model=args.llm_model,
            out_dir=out_dir,
            company_terms=company_stop,
            stopwords=stopwords,
        )
        print(f"[INFO] OpenAI summaries -> {llm_summary_csv}")

    coherence = compute_coherence(topic_model, docs, analyzer, top_n=10)
    diversity = topic_diversity_from_terms(raw_terms_for_diversity)
    outlier_rate = float(np.mean(np.array(topics) == -1))
    confidence = avg_max_prob(probs)
    topic_count = len({int(t) for t in topics if int(t) != -1})
    print(
        "[METRICS] "
        f"coherence_c_v={coherence:.3f} | topic_diversity={diversity:.3f} | "
        f"outlier_rate={outlier_rate:.1%} (before={outlier_rate_before:.1%}) | "
        f"avg_max_prob={confidence:.3f} | "
        f"topics={topic_count}"
    )

    topic_rows = []
    for _, r in topic_model.get_topic_info().iterrows():
        tid = int(r["Topic"])
        topic_rows.append(
            {
                "topic_id": tid,
                "size": int(r["Count"]),
                "top_words": clean_top_words(topic_model.get_topic(tid), args.top_n_words, stopwords),
                "coherence_c_v": coherence,
                "topic_diversity": diversity,
            }
        )
    topics_csv = os.path.join(out_dir, f"topics_all_n{args.n}.csv")
    pd.DataFrame(topic_rows).to_csv(topics_csv, index=False)

    doc_rows = []
    for i, t in enumerate(topics):
        p = float(np.max(probs[i])) if probs is not None and probs.ndim == 2 else 1.0
        row = {
            "review_pk": int(df.iloc[i]["review_pk"]),
            "topic_id": int(t),
            "probability": p,
        }
        if args.apply_outlier_reduction:
            row["topic_id_before_outlier_reduction"] = int(topics_before_outlier[i])
        doc_rows.append(row)
    doc_topics_csv = os.path.join(out_dir, f"doc_topics_all_n{args.n}.csv")
    pd.DataFrame(doc_rows).to_csv(doc_topics_csv, index=False)

    model_path = os.path.join(out_dir, f"bertopic_all_n{args.n}.model")
    topic_model.save(model_path, serialization="safetensors", save_embedding_model=args.embed_model)

    summary_path = os.path.join(out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(
            "# BERTopic Pasted-Style (Company Exclusion)\n\n"
            f"- Reviews used: **{len(df)}**\n"
            f"- n (after reduction): **{args.n}**\n"
            f"- hdbscan_min_cluster_size: **{args.hdbscan_min_cluster_size}**\n"
            f"- cluster_selection_method: **{args.cluster_selection_method}**\n"
            f"- umap_n_neighbors: **{args.umap_n_neighbors}**\n"
            f"- vectorizer_min_df: **{args.min_df}**\n"
            f"- vectorizer_effective_min_df: **{effective_min_df}**\n"
            f"- apply_outlier_reduction: **{args.apply_outlier_reduction}**\n"
            f"- outlier_strategy: **{args.outlier_strategy}**\n"
            f"- outlier_threshold: **{args.outlier_threshold}**\n"
            f"- outlier_rate_before_reduction: **{outlier_rate_before:.1%}**\n"
            f"- reassigned_outliers: **{reassigned_outliers}**\n"
            f"- changed_assignments: **{changed_assignments}**\n"
            f"- apply_ngram_update: **{args.apply_ngram_update}**\n"
            f"- ngram_range: **{args.ngram_range}**\n"
            f"- coherence (c_v): **{coherence:.3f}**\n"
            f"- topic_diversity: **{diversity:.3f}**\n"
            f"- outlier_rate: **{outlier_rate:.1%}**\n"
            f"- avg_max_prob: **{confidence:.3f}**\n"
            f"- topics CSV: `{os.path.basename(topics_csv)}`\n"
            f"- doc-topics CSV: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model: `{os.path.basename(model_path)}`\n"
        )
        if llm_summary_csv:
            f.write(f"- OpenAI summaries CSV: `{os.path.basename(llm_summary_csv)}`\n")

    print(f"[DONE] Wrote outputs to: {out_dir}")
    print(f"[INFO] Summary -> {summary_path}")


if __name__ == "__main__":
    main()
