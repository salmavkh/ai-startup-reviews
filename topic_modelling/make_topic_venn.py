#!/usr/bin/env python3
"""
Create an actual 4-set Venn diagram of topic overlap across clusters using pyvenn.

Expected dependency:
  python -m pip install venn

Notes:
- The original repo `tctianchi/pyvenn` is not pip-packaged (no setup.py/pyproject).
- PyPI package `venn` is an installable fork/evolution that keeps compatibility.

Input:
- cluster_topic_stats.csv from analyze_topics_by_cluster.py
  (must include: cluster, topic_id, share_in_cluster, doc_count, topic_display)

Output (inside <run_dir>/cluster_analysis by default):
- viz_topic_overlap_venn4.png
- venn_region_topics.csv  (which topics belong to each Venn region)

Usage:
python topic_modelling/make_topic_venn.py \
  --run-dir topic_modelling/bertopic_pasted_style_n30 \
  --clusters 1,2,3,4 \
  --min-share 0.02 \
  --min-doc-count 40 \
  --top-n-per-cluster 0

"""

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Sequence, Set

import pandas as pd


def parse_int_list(s: str) -> List[int]:
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    if not vals:
        raise ValueError("Expected at least one integer in --clusters")
    return vals


def pick_single_file(pattern: str, label: str) -> str:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {label} file found for pattern: {pattern}")
    if len(matches) > 1:
        matches = sorted(matches, key=os.path.getmtime)
    return matches[-1]


MULTI_SPACE_RE = re.compile(r"\s+")


def clean_label_text(text: str) -> str:
    return MULTI_SPACE_RE.sub(" ", str(text or "")).strip()


def looks_bad_title(text: str) -> bool:
    t = clean_label_text(text).lower()
    if not t:
        return True
    if t in {"json", "none", "null", "nan", "```", "```json"}:
        return True
    if t.startswith("```"):
        return True
    return False


def try_parse_title_from_jsonish(raw: object) -> str:
    s = clean_label_text(raw)
    if not s:
        return ""

    # First, accept clean plain titles.
    if not looks_bad_title(s) and not s.startswith("{"):
        return s

    # Remove markdown fences and parse any JSON objects containing {"title": ...}.
    unfenced = clean_label_text(s.replace("```json", " ").replace("```", " "))
    candidates = [unfenced]
    candidates.extend(re.findall(r"\{[^{}]+\}", unfenced))

    for c in candidates:
        t = c.strip()
        if not (t.startswith("{") and t.endswith("}")):
            continue
        try:
            obj = json.loads(t)
        except Exception:
            continue
        if isinstance(obj, dict):
            title = clean_label_text(obj.get("title", ""))
            if title and not looks_bad_title(title):
                return title

    return ""


def load_openai_title_map(openai_csv: str) -> Dict[int, str]:
    df = pd.read_csv(openai_csv)
    if "topic_id" not in df.columns:
        return {}

    title_map: Dict[int, str] = {}
    for _, row in df.iterrows():
        try:
            tid = int(row["topic_id"])
        except Exception:
            continue

        title = try_parse_title_from_jsonish(row.get("title", ""))
        if not title:
            title = try_parse_title_from_jsonish(row.get("summary", ""))
        if title:
            title_map[tid] = title
    return title_map


def build_topic_sets(
    stats: pd.DataFrame,
    clusters: Sequence[int],
    min_share: float,
    min_doc_count: int,
    top_n_per_cluster: int,
) -> Dict[int, Set[int]]:
    out: Dict[int, Set[int]] = {}
    for c in clusters:
        g = stats[stats["cluster"] == c].copy()
        g = g[g["doc_count"] >= min_doc_count]
        g = g[g["share_in_cluster"] >= min_share]
        g = g.sort_values("share_in_cluster", ascending=False)
        if top_n_per_cluster > 0:
            g = g.head(top_n_per_cluster)
        out[c] = set(g["topic_id"].astype(int).tolist())
    return out


def compute_region_topics(topic_sets: Dict[int, Set[int]], clusters: Sequence[int]) -> Dict[str, Set[int]]:
    regions: Dict[str, Set[int]] = {}
    all_union = set().union(*[topic_sets[c] for c in clusters]) if clusters else set()
    for topic_id in all_union:
        bits = []
        for c in clusters:
            bits.append("1" if topic_id in topic_sets[c] else "0")
        code = "".join(bits)
        regions.setdefault(code, set()).add(topic_id)
    return regions


def compact_text(text: str, max_chars: int) -> str:
    t = " ".join(str(text).split())
    if max_chars <= 3:
        return t[:max_chars]
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3].rstrip() + "..."


def build_region_label_text(
    region_topics: Set[int],
    topic_label_map: Dict[int, str],
    max_topics: int,
    max_desc_chars: int,
) -> str:
    if not region_topics:
        return ""
    if max_topics == 0:
        return ""
    ids = sorted(region_topics)
    if max_topics < 0:
        shown = ids
    elif max_topics > 0:
        shown = ids[:max_topics]
    else:
        shown = []

    parts = []
    for tid in shown:
        desc = compact_text(topic_label_map.get(tid, str(tid)), max_desc_chars)
        parts.append(f"{tid}:{desc}")

    suffix = ""
    if len(shown) < len(ids):
        suffix = f" (+{len(ids) - len(shown)} more)"
    return "; ".join(parts) + suffix


def build_legend_lines(
    topic_sets: Dict[int, Set[int]],
    clusters: Sequence[int],
    topic_label_map: Dict[int, str],
    max_topics: int,
    max_desc_chars: int,
) -> List[str]:
    topic_presence: Dict[int, int] = {}
    for topics in topic_sets.values():
        for tid in topics:
            topic_presence[tid] = topic_presence.get(tid, 0) + 1

    ordered = sorted(topic_presence.items(), key=lambda kv: (-kv[1], kv[0]))
    if max_topics > 0:
        ordered = ordered[:max_topics]

    lines: List[str] = []
    for tid, count in ordered:
        desc = compact_text(topic_label_map.get(tid, str(tid)), max_desc_chars)
        in_clusters = [str(c) for c in clusters if tid in topic_sets.get(c, set())]
        clusters_text = ",".join(in_clusters) if in_clusters else "-"
        lines.append(f"{tid} [clusters={clusters_text}; {count}c]: {desc}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="topic_modelling/bertopic_pasted_style_n30")
    ap.add_argument("--cluster-topic-stats-file", default="")
    ap.add_argument(
        "--openai-summaries-file",
        default="",
        help=(
            "Optional OpenAI summaries CSV. If omitted, auto-uses "
            "<run_dir>/openai_topic_summaries.csv when present."
        ),
    )
    ap.add_argument("--clusters", default="1,2,3,4", help="Exactly 4 clusters for venn4.")
    ap.add_argument("--min-share", type=float, default=0.02)
    ap.add_argument("--min-doc-count", type=int, default=25)
    ap.add_argument(
        "--top-n-per-cluster",
        type=int,
        default=0,
        help="0 means no cap. If >0, keep top N topics per cluster by share.",
    )
    ap.add_argument("--out-png", default="")
    ap.add_argument("--out-regions-csv", default="")
    ap.add_argument(
        "--max-topics-in-region-label",
        type=int,
        default=2,
        help="How many topics to print inside each Venn region label (0 = none, -1 = all).",
    )
    ap.add_argument(
        "--region-desc-chars",
        type=int,
        default=28,
        help="Max characters for each topic description in region labels.",
    )
    ap.add_argument(
        "--legend-max-topics",
        type=int,
        default=24,
        help="Max number of topic lines shown in the right-side legend (0 = all).",
    )
    ap.add_argument(
        "--legend-desc-chars",
        type=int,
        default=52,
        help="Max characters per topic description in legend.",
    )
    args = ap.parse_args()

    clusters = parse_int_list(args.clusters)
    if len(clusters) != 4:
        raise ValueError(f"pyvenn venn4 requires exactly 4 clusters, got: {clusters}")

    run_dir = os.path.abspath(args.run_dir)
    analysis_dir = os.path.join(run_dir, "cluster_analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    stats_file = (
        os.path.abspath(args.cluster_topic_stats_file)
        if args.cluster_topic_stats_file
        else os.path.join(analysis_dir, "cluster_topic_stats.csv")
    )
    if not os.path.exists(stats_file):
        stats_file = pick_single_file(
            os.path.join(analysis_dir, "cluster_topic_stats.csv"),
            "cluster topic stats",
        )
    print(f"[INFO] cluster_topic_stats_file: {stats_file}")

    stats = pd.read_csv(stats_file)
    required = {"cluster", "topic_id", "share_in_cluster", "doc_count"}
    missing = required - set(stats.columns)
    if missing:
        raise ValueError(f"Missing required columns in stats file: {sorted(missing)}")
    if "topic_display" not in stats.columns:
        stats["topic_display"] = stats["topic_id"].astype(str)

    stats["cluster"] = stats["cluster"].astype(int)
    stats["topic_id"] = stats["topic_id"].astype(int)
    stats["share_in_cluster"] = pd.to_numeric(stats["share_in_cluster"], errors="coerce").fillna(0.0)
    stats["doc_count"] = pd.to_numeric(stats["doc_count"], errors="coerce").fillna(0).astype(int)

    topic_label_map = (
        stats[["topic_id", "topic_display"]]
        .drop_duplicates(subset=["topic_id"])
        .set_index("topic_id")["topic_display"]
        .to_dict()
    )

    openai_file = (
        os.path.abspath(args.openai_summaries_file)
        if args.openai_summaries_file.strip()
        else os.path.join(run_dir, "openai_topic_summaries.csv")
    )
    if os.path.exists(openai_file):
        openai_title_map = load_openai_title_map(openai_file)
        replaced = 0
        for tid in list(topic_label_map.keys()):
            if tid in openai_title_map:
                topic_label_map[tid] = openai_title_map[tid]
                replaced += 1
        print(f"[INFO] OpenAI title labels applied: {replaced} topics from {openai_file}")
    else:
        print(f"[INFO] OpenAI summaries not found, using topic_display labels: {openai_file}")

    topic_sets = build_topic_sets(
        stats=stats,
        clusters=clusters,
        min_share=args.min_share,
        min_doc_count=args.min_doc_count,
        top_n_per_cluster=args.top_n_per_cluster,
    )

    for c in clusters:
        print(f"[INFO] Cluster {c}: {len(topic_sets[c])} topics selected for Venn")

    regions = compute_region_topics(topic_sets, clusters)

    # Import pyvenn-compatible module only when needed so --help works
    # without dependency.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import venn  # pyvenn-compatible module from `venn` package
    except Exception as exc:
        raise RuntimeError(
            "A pyvenn-compatible module is required. Install with:\n"
            "  python -m pip install venn\n"
            "If needed, use the interpreter from your project venv."
        ) from exc

    venn_sets = [topic_sets[c] for c in clusters]
    labels = venn.get_labels(venn_sets, fill=["number"])
    for code, base_text in list(labels.items()):
        extra = build_region_label_text(
            region_topics=regions.get(code, set()),
            topic_label_map=topic_label_map,
            max_topics=args.max_topics_in_region_label,
            max_desc_chars=args.region_desc_chars,
        )
        if extra:
            labels[code] = f"{base_text}\n{extra}"

    fig, _ = venn.venn4(labels, names=[f"Cluster {c}" for c in clusters])

    legend_lines = build_legend_lines(
        topic_sets=topic_sets,
        clusters=clusters,
        topic_label_map=topic_label_map,
        max_topics=args.legend_max_topics,
        max_desc_chars=args.legend_desc_chars,
    )
    if legend_lines:
        fig.subplots_adjust(right=0.72)
        legend_title = "Topic Legend (topic_id [clusters=<ids>; <count>c]: description)"
        fig.text(
            0.74,
            0.5,
            legend_title + "\n" + "\n".join(legend_lines),
            va="center",
            ha="left",
            fontsize=8,
            family="monospace",
        )

    out_png = args.out_png.strip() or os.path.join(analysis_dir, "viz_topic_overlap_venn4.png")
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"[INFO] Venn diagram -> {out_png}")

    rows = []
    for code, topic_ids in sorted(regions.items(), key=lambda kv: (kv[0].count("1"), kv[0]), reverse=True):
        ids = sorted(topic_ids)
        names = [str(topic_label_map.get(t, t)) for t in ids]
        rows.append(
            {
                "region_code": code,
                "topic_count": len(ids),
                "topic_ids": ", ".join(map(str, ids)),
                "topic_labels": " | ".join(names),
            }
        )
    regions_df = pd.DataFrame(rows)
    out_regions = args.out_regions_csv.strip() or os.path.join(analysis_dir, "venn_region_topics.csv")
    regions_df.to_csv(out_regions, index=False)
    print(f"[INFO] Region topics -> {out_regions}")


if __name__ == "__main__":
    main()
