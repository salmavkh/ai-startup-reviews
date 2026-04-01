#!/usr/bin/env python3
"""
Run BERTopic pasted-style pipeline with a locally fine-tuned embedder.

This is a thin wrapper around:
  topic_modelling_2/bertopic_pasted_style_exclude_companies.py

Example:
  python topic_modelling_2/run_bertopic_with_finetuned_embedder.py \
    --embedder-dir topic_modelling_2/models/review_embedder_v1 \
    --db db/reviews.sqlite \
    --limit 35000 \
    --n 30 \
    --out-root topic_modelling_2/bertopic_finetuned_embedder \
    --apply-outlier-reduction \
    --outlier-strategy distributions \
    --outlier-threshold 0.15 \
    --use-openai-topic-summaries
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def run(cmd: List[str]) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--embedder-dir", default="topic_modelling_2/models/review_embedder_v1")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--limit", type=int, default=35000)
    ap.add_argument("--embedding-batch-size", type=int, default=64)
    ap.add_argument("--out-root", default="topic_modelling_2/bertopic_finetuned_embedder")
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
    ap.add_argument("--outlier-threshold", type=float, default=0.15)

    ap.add_argument("--apply-ngram-update", action="store_true")
    ap.add_argument("--ngram-range", default="2,3")

    ap.add_argument("--use-llm-representation", action="store_true")
    ap.add_argument("--use-openai-topic-summaries", action="store_true")
    ap.add_argument("--llm-model", default="gpt-4o-mini")
    ap.add_argument("--llm-delay-seconds", type=int, default=5)
    args = ap.parse_args()

    py = os.path.abspath(args.python)
    embedder_dir = os.path.abspath(args.embedder_dir)
    if not os.path.isdir(embedder_dir):
        raise FileNotFoundError(f"Embedder dir not found: {embedder_dir}")

    here = Path(__file__).resolve().parent
    pipeline_script = here / "bertopic_pasted_style_exclude_companies.py"
    if not pipeline_script.exists():
        raise FileNotFoundError(f"Pipeline script not found: {pipeline_script}")

    cmd = [
        py,
        str(pipeline_script),
        "--db", args.db,
        "--embed-model", embedder_dir,
        "--n", str(args.n),
        "--min-len", str(args.min_len),
        "--limit", str(args.limit),
        "--embedding-batch-size", str(args.embedding_batch_size),
        "--out-root", args.out_root,
        "--top-n-words", str(args.top_n_words),
        "--hdbscan-min-cluster-size", str(args.hdbscan_min_cluster_size),
        "--cluster-selection-method", args.cluster_selection_method,
        "--umap-n-neighbors", str(args.umap_n_neighbors),
        "--min-df", str(args.min_df),
    ]

    if args.apply_outlier_reduction:
        cmd.extend(
            [
                "--apply-outlier-reduction",
                "--outlier-strategy", args.outlier_strategy,
                "--outlier-threshold", str(args.outlier_threshold),
            ]
        )
    if args.apply_ngram_update:
        cmd.extend(["--apply-ngram-update", "--ngram-range", args.ngram_range])
    if args.use_llm_representation:
        cmd.append("--use-llm-representation")
    if args.use_openai_topic_summaries:
        cmd.append("--use-openai-topic-summaries")
    if args.use_llm_representation or args.use_openai_topic_summaries:
        cmd.extend(["--llm-model", args.llm_model, "--llm-delay-seconds", str(args.llm_delay_seconds)])

    run(cmd)


if __name__ == "__main__":
    main()

