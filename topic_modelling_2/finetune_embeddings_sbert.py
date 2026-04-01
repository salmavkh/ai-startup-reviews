#!/usr/bin/env python3
"""
Fine-tune a SentenceTransformer embedder on review text using weak supervision.

What this does:
1) Loads reviews from db/reviews.sqlite
2) Builds positive pairs from the same startup_id (weak labels)
3) Fine-tunes a base model with MultipleNegativesRankingLoss
4) Saves a local embedding model folder for BERTopic reuse

Example:
  python topic_modelling_2/finetune_embeddings_sbert.py \
    --db db/reviews.sqlite \
    --out-dir topic_modelling_2/models/review_embedder_v1 \
    --base-model sentence-transformers/all-MiniLM-L6-v2 \
    --limit 35000 \
    --max-train-pairs 80000 \
    --epochs 1 \
    --batch-size 64

%pip install -q --upgrade pip
%pip install -q \
  bertopic sentence-transformers umap-learn hdbscan \
  gensim scikit-learn pandas numpy scipy safetensors \
  openai python-dotenv optuna matplotlib seaborn venn

"""

import argparse
import json
import math
import os
import random
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader


MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass
class PairStats:
    groups_total: int
    groups_used: int
    train_pairs: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: str, max_chars: int) -> str:
    t = MULTI_SPACE_RE.sub(" ", str(text or "")).strip()
    if max_chars > 0 and len(t) > max_chars:
        return t[:max_chars].rstrip()
    return t


def load_reviews(db_path: str, min_len: int, limit: int, english_only: bool) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        sql = """
        SELECT
            r.review_pk,
            r.startup_id,
            s.cluster,
            r.content,
            r.language
        FROM reviews r
        JOIN startups s ON s.startup_id = r.startup_id
        WHERE s.cluster IS NOT NULL
          AND r.content IS NOT NULL
          AND trim(r.content) <> ''
          AND length(r.content) >= ?
        ORDER BY r.review_date
        """
        df = pd.read_sql_query(sql, conn, params=[min_len])
    finally:
        conn.close()

    if english_only:
        langs = df["language"].fillna("").str.lower()
        df = df[langs.isin({"en", "eng", "english"})].copy()

    if limit > 0 and len(df) > limit:
        df = df.sample(n=limit, random_state=42).sort_index()
    return df.reset_index(drop=True)


def sample_unique_pairs(indices: Sequence[int], max_pairs: int, rng: random.Random) -> List[Tuple[int, int]]:
    ids = list(indices)
    n = len(ids)
    if n < 2 or max_pairs <= 0:
        return []

    total_possible = n * (n - 1) // 2
    target = min(max_pairs, total_possible)
    seen = set()
    pairs: List[Tuple[int, int]] = []

    max_attempts = max(1000, target * 30)
    attempts = 0
    while len(pairs) < target and attempts < max_attempts:
        i, j = rng.sample(ids, 2)
        if i > j:
            i, j = j, i
        key = (i, j)
        if key not in seen:
            seen.add(key)
            pairs.append(key)
        attempts += 1

    if len(pairs) < target:
        # Deterministic fallback to fill remaining slots
        for a in range(n):
            for b in range(a + 1, n):
                key = (ids[a], ids[b]) if ids[a] < ids[b] else (ids[b], ids[a])
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(key)
                if len(pairs) >= target:
                    return pairs
    return pairs


def build_startup_pairs(
    df: pd.DataFrame,
    text_by_pk: Dict[int, str],
    max_pairs_per_startup: int,
    max_train_pairs: int,
    seed: int,
) -> Tuple[List[InputExample], PairStats]:
    rng = random.Random(seed)
    startup_to_pks: Dict[int, List[int]] = defaultdict(list)
    for row in df.itertuples(index=False):
        startup_to_pks[int(row.startup_id)].append(int(row.review_pk))

    all_startups = sorted(startup_to_pks.keys())
    rng.shuffle(all_startups)

    train_examples: List[InputExample] = []
    groups_used = 0
    for sid in all_startups:
        pks = startup_to_pks[sid]
        sampled = sample_unique_pairs(pks, max_pairs=max_pairs_per_startup, rng=rng)
        if not sampled:
            continue
        groups_used += 1
        for a, b in sampled:
            ta = text_by_pk.get(a, "")
            tb = text_by_pk.get(b, "")
            if not ta or not tb:
                continue
            train_examples.append(InputExample(texts=[ta, tb]))
            if max_train_pairs > 0 and len(train_examples) >= max_train_pairs:
                break
        if max_train_pairs > 0 and len(train_examples) >= max_train_pairs:
            break

    rng.shuffle(train_examples)
    stats = PairStats(
        groups_total=len(startup_to_pks),
        groups_used=groups_used,
        train_pairs=len(train_examples),
    )
    return train_examples, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--out-dir", default="topic_modelling_2/models/review_embedder_v1")
    ap.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--limit", type=int, default=35000, help="0 = all rows")
    ap.add_argument("--english-only", action="store_true")
    ap.add_argument("--max-text-chars", type=int, default=600)
    ap.add_argument("--max-pairs-per-startup", type=int, default=200)
    ap.add_argument("--max-train-pairs", type=int, default=80000, help="0 = no cap")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("[INFO] Loading reviews...")
    df = load_reviews(
        db_path=args.db,
        min_len=args.min_len,
        limit=args.limit,
        english_only=args.english_only,
    )
    if df.empty:
        raise RuntimeError("No reviews found after filtering.")
    print(f"[INFO] Reviews loaded: {len(df)}")

    df["clean_text"] = df["content"].map(lambda x: clean_text(x, args.max_text_chars))
    df = df[df["clean_text"].str.len() >= 5].copy().reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No reviews left after text cleaning.")
    print(f"[INFO] Reviews after cleaning: {len(df)}")

    text_by_pk = {
        int(row.review_pk): str(row.clean_text)
        for row in df[["review_pk", "clean_text"]].itertuples(index=False)
    }

    print("[INFO] Building weakly-supervised startup pairs...")
    train_examples, pair_stats = build_startup_pairs(
        df=df,
        text_by_pk=text_by_pk,
        max_pairs_per_startup=args.max_pairs_per_startup,
        max_train_pairs=args.max_train_pairs,
        seed=args.seed,
    )
    if len(train_examples) < 32:
        raise RuntimeError(
            f"Too few train pairs ({len(train_examples)}). "
            "Try larger --limit or higher --max-pairs-per-startup."
        )
    print(
        f"[INFO] Startup groups used: {pair_stats.groups_used}/{pair_stats.groups_total} | "
        f"train_pairs={pair_stats.train_pairs}"
    )

    print(f"[INFO] Loading base model: {args.base_model}")
    model = SentenceTransformer(args.base_model)

    dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=max(2, args.batch_size),
        drop_last=False,
    )
    train_loss = losses.MultipleNegativesRankingLoss(model)
    total_steps = max(1, len(dataloader) * max(1, args.epochs))
    warmup_steps = int(math.ceil(total_steps * max(0.0, args.warmup_ratio)))

    print(
        f"[INFO] Fine-tuning: epochs={args.epochs} | batch_size={args.batch_size} | "
        f"steps={total_steps} | warmup_steps={warmup_steps}"
    )
    model.fit(
        train_objectives=[(dataloader, train_loss)],
        epochs=max(1, args.epochs),
        warmup_steps=warmup_steps,
        output_path=args.out_dir,
        optimizer_params={"lr": args.learning_rate},
        show_progress_bar=True,
        use_amp=args.use_amp,
    )

    # Save simple training metadata
    meta = {
        "db": args.db,
        "base_model": args.base_model,
        "reviews_loaded": int(len(df)),
        "train_pairs": int(len(train_examples)),
        "groups_used": int(pair_stats.groups_used),
        "groups_total": int(pair_stats.groups_total),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "warmup_ratio": float(args.warmup_ratio),
        "seed": int(args.seed),
    }
    meta_path = os.path.join(args.out_dir, "finetune_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[DONE] Saved fine-tuned embedder -> {os.path.abspath(args.out_dir)}")
    print(f"[INFO] Metadata -> {meta_path}")
    print(
        "[NEXT] Run BERTopic with this embedder using:\n"
        f"  python topic_modelling_2/run_bertopic_with_finetuned_embedder.py "
        f"--embedder-dir {args.out_dir}"
    )


if __name__ == "__main__":
    main()

