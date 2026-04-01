#!/usr/bin/env python3
"""
Revised domain-adapted BERTopic pipeline.

Steps:
1) Load and clean corpus (dedupe, optional English filter) while preserving review_pk alignment.
2) Fine-tune SentenceTransformer on in-domain review text (optional).
3) Fit BERTopic with that encoder.
4) Optionally reduce topics to N for reporting.
5) Export artifacts + CSVs + summary for inference.

Outputs in: <out-root>_n<n>/
- topics_all_n<n>.csv
- doc_topics_all_n<n>.csv
- bertopic_all_n<n>.model
- summary.md

                                   | 0/313 [00:12<?, ?it/s]
((venv) ) (base) salmavkh@Salmas-MacBook-Pro topic_modelling % PYTORCH_ENABLE_MPS_FALLBACK=1 python BERTOPIC_NEW_MAR16.py \
  --db ../db/reviews.sqlite \
  --n 30 \
  --train-embed \
  --english-only \
  --use-langdetect \
  --batch-size 8 \
  --max-train-examples 6000 \
  --epochs 1
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import random
import re
import sqlite3
import string
from typing import Any, List

import numpy as np
import pandas as pd

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from umap import UMAP
import hdbscan

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer,
    ENGLISH_STOP_WORDS,
)


# -----------------------
# Step 1: Corpus + stopwords
# -----------------------
def load_company_stopwords(conn: sqlite3.Connection) -> set[str]:
    df = pd.read_sql_query("SELECT name FROM startups WHERE name IS NOT NULL", conn)
    company_words: set[str] = set()

    for name in df["name"].astype(str):
        name = name.strip().lower()
        if not name:
            continue

        company_words.add(name)

        parts = name.replace("-", " ").replace("_", " ").replace("/", " ").split()
        for p in parts:
            if len(p) >= 3:
                company_words.add(p)

        if parts:
            company_words.add("".join(parts))

    print(f"[INFO] Loaded {len(company_words)} company stopwords")
    return company_words


def build_stopwords(conn: sqlite3.Connection) -> set[str]:
    company_stop = load_company_stopwords(conn)
    custom = set(ENGLISH_STOP_WORDS) | company_stop | {
        "app", "apps", "ai", "ai-powered", "update", "version", "issue", "problem",
        "bug", "fix", "fixed", "please", "thanks", "thank", "ok", "okay",
        "using", "use", "used", "make", "made", "works", "working",
        "really", "thing", "things", "cant", "cannot", "didnt", "doesnt", "dont",
        "im", "ive", "youre", "theyre", "also", "like", "very",
        "get", "got", "good", "great", "nice", "best", "etc"
    }
    return custom


def build_vectorizer(stopwords: set[str]) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=5,
    )


def build_coherence_analyzer(stopwords: set[str]):
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words=list(stopwords),
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
    )
    return vec.build_analyzer()


def load_reviews(conn: sqlite3.Connection, min_len: int) -> pd.DataFrame:
    sql = """
    SELECT r.review_pk, r.startup_id, r.content
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster IS NOT NULL
      AND r.content IS NOT NULL
      AND trim(r.content) <> ''
      AND length(r.content) >= ?
    ORDER BY r.review_date
    """
    return pd.read_sql_query(sql, conn, params=[min_len])


_ws_re = re.compile(r"\s+")
_punct_tbl = str.maketrans({c: " " for c in string.punctuation})


def normalize_text_for_dedupe(t: str) -> str:
    t = (t or "").strip().lower()
    t = t.translate(_punct_tbl)
    t = _ws_re.sub(" ", t).strip()
    return t


def dedupe_df(df: pd.DataFrame, text_col: str = "content") -> pd.DataFrame:
    seen = set()
    keep_idx = []
    for i, row in df.iterrows():
        norm = normalize_text_for_dedupe(str(row[text_col]))
        if not norm or norm in seen:
            continue
        seen.add(norm)
        keep_idx.append(i)
    return df.loc[keep_idx].reset_index(drop=True)


def is_englishish_heuristic(t: str, min_alpha_ratio: float = 0.55) -> bool:
    t = (t or "").strip()
    if not t:
        return False
    letters = sum(("a" <= ch.lower() <= "z") for ch in t)
    spaces = t.count(" ")
    denom = max(1, len(t) - spaces)
    return (letters / denom) >= min_alpha_ratio


def english_mask(texts: List[str], use_langdetect: bool = False) -> List[bool]:
    if not use_langdetect:
        return [is_englishish_heuristic(t) for t in texts]

    try:
        from langdetect import detect  # type: ignore
    except Exception:
        print("[WARN] langdetect not installed; using heuristic English filter.")
        return [is_englishish_heuristic(t) for t in texts]

    out = []
    for t in texts:
        try:
            out.append(detect(t) == "en")
        except Exception:
            out.append(False)
    return out


# -----------------------
# Step 2: Domain adaptation (optional)
# -----------------------
def augment_text_simple(text: str, drop_prob: float = 0.10, max_del_frac: float = 0.15) -> str:
    text = (text or "").strip()
    if not text:
        return text

    toks = _ws_re.split(text)
    if len(toks) <= 4:
        return text

    out = []
    max_del = max(1, int(len(toks) * max_del_frac))
    deleted = 0
    for tok in toks:
        if deleted < max_del and random.random() < drop_prob:
            deleted += 1
            continue
        out.append(tok)

    if len(out) < 3:
        return text

    aug = " ".join(out)
    return _ws_re.sub(" ", aug).strip()


def build_training_examples(texts: List[str], seed: int, max_examples: int) -> List[InputExample]:
    random.seed(seed)

    if max_examples > 0 and len(texts) > max_examples:
        texts = random.sample(texts, k=max_examples)

    examples: List[InputExample] = []
    for t in texts:
        a = augment_text_simple(t)
        if not a or a == t:
            a2 = augment_text_simple(t, drop_prob=0.20, max_del_frac=0.25)
            a = a2 if a2 and a2 != t else t
        examples.append(InputExample(texts=[t, a]))
    return examples


def fine_tune_embedding_model(
    base_model: str,
    texts: List[str],
    output_dir: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    warmup_ratio: float,
    max_train_examples: int,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)

    model = SentenceTransformer(base_model)

    examples = build_training_examples(texts, seed=seed, max_examples=max_train_examples)
    if len(examples) < 100:
        raise RuntimeError(f"Too few training examples after filtering: {len(examples)}")

    # drop_last=False avoids empty epoch if dataset < batch_size
    train_loader = DataLoader(examples, shuffle=True, batch_size=batch_size, drop_last=False)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    warmup_steps = int(len(train_loader) * max(1, epochs) * warmup_ratio)

    print("[INFO] Fine-tuning embedding model")
    print(f"  base: {base_model}")
    print(f"  examples: {len(examples)}")
    print(f"  epochs: {epochs}, batch_size: {batch_size}, lr: {lr}")
    print(f"  warmup_steps: {warmup_steps}")
    print(f"  output: {output_dir}")

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        output_path=output_dir,
        show_progress_bar=True,
    )
    return output_dir


# -----------------------
# Step 3+: BERTopic fit + reporting
# -----------------------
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


def clean_top_words(word_tuples, top_n: int, stopwords: set[str]) -> str:
    out = []
    for pair in (word_tuples or []):
        if not isinstance(pair, (list, tuple)) or len(pair) < 1:
            continue
        w: Any = pair[0]
        w = str(w).strip()
        if not w:
            continue
        if w.lower() in stopwords:
            continue
        out.append(w)
    return ", ".join(out[:top_n])


def compute_coherence(topic_model: BERTopic, docs: List[str], analyzer, top_n: int) -> float:
    texts_tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts_tokens)

    topic_ids = topic_model.get_topic_info()["Topic"].tolist()
    topic_words = []
    for t in topic_ids:
        t = int(t)
        if t == -1:
            continue
        words = topic_model.get_topic(t) or []
        toks = []
        for w, _ in words[:top_n]:
            s = str(w).strip().lower()
            if s and " " not in s:  # coherence uses unigrams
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


def max_prob_row(row: Any) -> float:
    if row is None:
        return 1.0
    try:
        if hasattr(row, "__len__") and not isinstance(row, (str, bytes)):
            vals = [float(x) for x in row]
            return float(max(vals)) if vals else 1.0
        return float(row)
    except Exception:
        return 1.0


def main():
    ap = argparse.ArgumentParser()

    # I/O
    ap.add_argument("--db", default="../db/reviews.sqlite")
    ap.add_argument("--out-root", default="bertopic_all_clusters")
    ap.add_argument("--n", type=int, default=30, help="Target nr_topics after reduction. Use 0 to skip reduction.")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--top-n-words", type=int, default=12)

    # corpus cleaning
    ap.add_argument("--dedupe", action="store_true")
    ap.add_argument("--english-only", action="store_true")
    ap.add_argument("--use-langdetect", action="store_true")

    # embedding models
    ap.add_argument("--base-sent-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument(
        "--embed-model",
        default="",
        help="Existing embedding model path/id to use (if not training). Empty -> base model.",
    )
    ap.add_argument("--train-embed", action="store_true")
    ap.add_argument("--embed-out", default="emb_startup_v1")

    # embedding fine-tuning hyperparams
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-train-examples", type=int, default=20000, help="0 means no cap")

    # BERTopic clustering params
    ap.add_argument("--hdbscan-min-cluster-size", type=int, default=100)

    args = ap.parse_args()

    # Output folder name
    out_dir = f"{args.out_root}_n{args.n}"
    os.makedirs(out_dir, exist_ok=True)

    conn = sqlite3.connect(args.db)

    stopwords = build_stopwords(conn)
    vectorizer_model = build_vectorizer(stopwords)
    analyzer = build_coherence_analyzer(stopwords)

    df = load_reviews(conn, min_len=args.min_len)
    print(f"[INFO] Loaded {len(df)} reviews (raw)")

    if args.dedupe:
        before = len(df)
        df = dedupe_df(df, text_col="content")
        print(f"[INFO] Dedupe: {before} -> {len(df)}")

    if args.english_only:
        before = len(df)
        mask = english_mask(df["content"].astype(str).tolist(), use_langdetect=args.use_langdetect)
        df = df.loc[mask].reset_index(drop=True)
        print(f"[INFO] English-only: {before} -> {len(df)}")

    if df.empty:
        raise RuntimeError("No documents left after filtering.")

    docs = df["content"].astype(str).tolist()

    # Step 2 output model selection
    if args.train_embed:
        embed_model_for_bertopic = fine_tune_embedding_model(
            base_model=args.base_sent_model,
            texts=docs,
            output_dir=args.embed_out,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            max_train_examples=args.max_train_examples,
        )
    else:
        embed_model_for_bertopic = args.embed_model.strip() or args.base_sent_model

    print(f"[INFO] Embedding model for BERTopic: {embed_model_for_bertopic}")
    embedder = SentenceTransformer(embed_model_for_bertopic)

    # Step 3: fit BERTopic
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=args.seed,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.hdbscan_min_cluster_size,
        min_samples=None,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=args.top_n_words,
        calculate_probabilities=True,
        verbose=False,
    )

    topics, probs = topic_model.fit_transform(docs)

    discovered = topic_model.get_topic_info()
    discovered_k = len([int(t) for t in discovered["Topic"].tolist() if int(t) != -1])
    print(f"[INFO] Discovered topics (excluding -1): {discovered_k}")

    # Step 4: optional reduction
    if args.n > 0:
        topic_model, topics, probs = reduce_topics_compat(topic_model, docs, topics, probs, args.n)

    info = topic_model.get_topic_info()
    reported_k = len([int(t) for t in info["Topic"].tolist() if int(t) != -1])
    print(f"[INFO] Reporting topics (excluding -1): {reported_k}")

    # Step 5: coherence + exports
    coherence = compute_coherence(topic_model, docs, analyzer, top_n=10)
    print(f"[INFO] coherence(c_v) = {coherence:.3f}")

    topics_rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        size = int(r["Count"])
        top_words = clean_top_words(topic_model.get_topic(tid), args.top_n_words, stopwords)
        topics_rows.append(
            {"topic_id": tid, "size": size, "top_words": top_words, "coherence_c_v": coherence}
        )
    topics_csv = os.path.join(out_dir, f"topics_all_n{args.n}.csv")
    pd.DataFrame(topics_rows).to_csv(topics_csv, index=False)

    doc_rows = []
    for i, t in enumerate(topics):
        doc_rows.append(
            {
                "review_pk": int(df.iloc[i]["review_pk"]),
                "topic_id": int(t),
                "probability": max_prob_row(probs[i]) if probs is not None else 1.0,
            }
        )
    doc_topics_csv = os.path.join(out_dir, f"doc_topics_all_n{args.n}.csv")
    pd.DataFrame(doc_rows).to_csv(doc_topics_csv, index=False)

    model_path = os.path.join(out_dir, f"bertopic_all_n{args.n}.model")
    topic_model.save(
        model_path,
        serialization="safetensors",
        save_embedding_model=embed_model_for_bertopic,  # keep inference reproducible
    )

    summary_path = os.path.join(out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(
            "# BERTopic — All Clusters (Domain Adapted)\n\n"
            f"- Reviews used: **{len(df)}**\n"
            f"- Dedupe: **{bool(args.dedupe)}**\n"
            f"- English-only: **{bool(args.english_only)}** (langdetect={bool(args.use_langdetect)})\n"
            f"- Base sentence model: **{args.base_sent_model}**\n"
            f"- Embedding model used for BERTopic: **{embed_model_for_bertopic}**\n"
            f"- Discovered topics (excl. -1): **{discovered_k}**\n"
            f"- Report reduction target n: **{args.n}**\n"
            f"- Reported topics (excl. -1): **{reported_k}**\n"
            f"- Coherence (c_v): **{coherence:.3f}**\n"
            f"- topics CSV: `{os.path.basename(topics_csv)}`\n"
            f"- doc-topics CSV: `{os.path.basename(doc_topics_csv)}`\n"
            f"- model: `{os.path.basename(model_path)}`\n"
        )

    print(f"[DONE] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
