#!/usr/bin/env python3
"""
Generate one wordcloud image per cluster from BERTopic topics CSV files.

Default input:
  topic_modelling/bertopic_by_cluster_finetuned_baseline/topics_cluster_*.csv

Default output:
  topic_modelling/bertopic_by_cluster_finetuned_baseline/worldcloud/
"""

import argparse
import glob
import os
import re
from typing import Dict

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLUSTER_FILE_RE = re.compile(r"topics_cluster_(\d+)\.csv$")


def build_weighted_frequencies(df: pd.DataFrame, include_outlier_topic: bool = False) -> Dict[str, float]:
    freqs: Dict[str, float] = {}
    if "top_words" not in df.columns:
        return freqs

    rows = df.copy()
    if not include_outlier_topic and "topic_id" in rows.columns:
        rows = rows[rows["topic_id"] != -1]

    for _, row in rows.iterrows():
        words = [w.strip().lower() for w in str(row.get("top_words", "")).split(",")]
        words = [w for w in words if w]
        if not words:
            continue
        size = float(row.get("size", 1.0))
        if size <= 0:
            size = 1.0
        for rank, token in enumerate(words):
            # Higher topic size and earlier token rank get more weight.
            weight = size / float(rank + 1)
            freqs[token] = freqs.get(token, 0.0) + weight
    return freqs


def main() -> None:
    try:
        from wordcloud import WordCloud
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency `wordcloud`. Install it with: ./venv/bin/pip install wordcloud"
        ) from exc

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="topic_modelling/bertopic_by_cluster_finetuned_baseline")
    ap.add_argument("--out-subdir", default="worldcloud")
    ap.add_argument("--include-outlier-topic", action="store_true", help="Include topic_id = -1 terms.")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=700)
    ap.add_argument("--max-words", type=int, default=120)
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    out_dir = os.path.join(run_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    topic_files = sorted(glob.glob(os.path.join(run_dir, "topics_cluster_*.csv")))
    if not topic_files:
        raise FileNotFoundError(f"No topics files found in {run_dir} matching topics_cluster_*.csv")

    wc = WordCloud(
        width=args.width,
        height=args.height,
        background_color="white",
        collocations=False,
        max_words=args.max_words,
    )

    written = 0
    for path in topic_files:
        name = os.path.basename(path)
        m = CLUSTER_FILE_RE.match(name)
        if not m:
            continue
        cluster_id = m.group(1)

        df = pd.read_csv(path)
        freqs = build_weighted_frequencies(df, include_outlier_topic=args.include_outlier_topic)
        if not freqs:
            print(f"[WARN] Skipping cluster {cluster_id}: no usable words.")
            continue

        img = wc.generate_from_frequencies(freqs)
        out_path = os.path.join(out_dir, f"cluster_{cluster_id}_wordcloud.png")

        plt.figure(figsize=(12, 7))
        plt.imshow(img, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Cluster {cluster_id} Wordcloud", fontsize=16)
        plt.tight_layout()
        plt.savefig(out_path, dpi=220)
        plt.close()

        written += 1
        print(f"[OK] {out_path}")

    print(f"[DONE] Wrote {written} wordcloud(s) to {out_dir}")


if __name__ == "__main__":
    main()
