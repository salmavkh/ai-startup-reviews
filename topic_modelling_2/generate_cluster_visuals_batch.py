#!/usr/bin/env python3
"""
Batch-generate cluster visuals (outlier bar, heatmaps, and Venn) for BERTopic runs.

By default, this processes:
- topic_modelling_2/output
- topic_modelling_2/best_config_output

It calls:
1) analyze_topics_by_cluster.py  -> outlier bar + heatmaps
2) make_topic_venn.py            -> 4-cluster Venn diagram
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple


def parse_csv_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def run_cmd(cmd: List[str], env: Optional[dict] = None) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


def list_existing(paths: List[Path]) -> List[Path]:
    return [p for p in paths if p.exists()]


def module_available(py: str, module: str) -> bool:
    probe = subprocess.run(
        [py, "-c", f"import {module}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return probe.returncode == 0


def try_pick_from_summary(run_path: Path) -> Optional[Tuple[Path, Path]]:
    summary = run_path / "summary.md"
    if not summary.exists():
        return None
    text = summary.read_text(encoding="utf-8", errors="ignore")
    doc_hits = re.findall(r"doc_topics_csv:\s*`([^`]+)`", text)
    topic_hits = re.findall(r"topic_info_csv:\s*`([^`]+)`", text)
    if not doc_hits or not topic_hits:
        return None
    doc = run_path / doc_hits[-1]
    topic = run_path / topic_hits[-1]
    if doc.exists() and topic.exists():
        return doc, topic
    return None


def pick_doc_topic_files(run_path: Path) -> Tuple[Path, Path]:
    # First preference: explicit mapping from summary.md
    from_summary = try_pick_from_summary(run_path)
    if from_summary is not None:
        return from_summary

    # Second preference: known common pairs.
    preferred_docs = [
        "doc_topics.csv",
        "tuned_llm_doc_topics.csv",
        "tuned_pos_doc_topics.csv",
        "tuned_ngrams_doc_topics.csv",
        "tuned_doc_topics.csv",
        "baseline_doc_topics.csv",
    ]
    for doc_name in preferred_docs:
        doc = run_path / doc_name
        if not doc.exists():
            continue
        topic_name = doc_name.replace("doc_topics", "topic_info")
        topic = run_path / topic_name
        if topic.exists():
            return doc, topic

    # Final fallback: any *_doc_topics*.csv with inferred topic_info partner.
    docs = sorted(glob.glob(str(run_path / "*doc_topics*.csv")), key=os.path.getmtime, reverse=True)
    for doc_path in docs:
        doc = Path(doc_path)
        topic = run_path / doc.name.replace("doc_topics", "topic_info")
        if topic.exists():
            return doc, topic

    raise FileNotFoundError(
        f"Could not find matching doc/topic CSVs in {run_path}. "
        f"Expected patterns like '*doc_topics*.csv' + paired '*topic_info*.csv'."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dirs",
        default="topic_modelling_2/output,topic_modelling_2/best_config_output",
        help="Comma-separated run directories.",
    )
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for child scripts (default: current interpreter).",
    )

    # analyze_topics_by_cluster.py args
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--min-doc-count", type=int, default=40)
    ap.add_argument("--min-common-share", type=float, default=0.02)

    # make_topic_venn.py args
    ap.add_argument("--clusters", default="1,2,3,4")
    ap.add_argument("--venn-min-share", type=float, default=0.02)
    ap.add_argument("--venn-min-doc-count", type=int, default=40)
    ap.add_argument("--venn-top-n-per-cluster", type=int, default=0)
    ap.add_argument("--venn-max-topics-in-region-label", type=int, default=0)
    ap.add_argument("--venn-legend-max-topics", type=int, default=0)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    analyze_script = here / "analyze_topics_by_cluster.py"
    venn_script = here / "make_topic_venn.py"
    py = os.path.abspath(args.python)
    child_env = os.environ.copy()
    child_env.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))
    child_env.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "xdg_cache"))
    child_env.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
    os.makedirs(child_env["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(child_env["XDG_CACHE_HOME"], exist_ok=True)
    os.makedirs(child_env["NUMBA_CACHE_DIR"], exist_ok=True)
    has_venn = module_available(py, "venn")

    run_dirs = parse_csv_list(args.run_dirs)
    if not run_dirs:
        raise ValueError("No run dirs provided.")

    for run_dir in run_dirs:
        run_path = Path(run_dir).resolve()
        print(f"\n=== Processing: {run_path} ===")

        if not run_path.exists():
            print(f"[WARN] Missing run dir, skipping: {run_path}")
            continue

        try:
            doc_topics_file, topics_file = pick_doc_topic_files(run_path)
            print(f"[INFO] Using doc-topics: {doc_topics_file.name}")
            print(f"[INFO] Using topic-info: {topics_file.name}")
        except Exception as exc:
            print(f"[WARN] Could not pick input CSVs for {run_path}: {exc}")
            continue

        try:
            run_cmd(
                [
                    py,
                    str(analyze_script),
                    "--run-dir",
                    str(run_path),
                    "--db",
                    args.db,
                    "--doc-topics-file",
                    str(doc_topics_file),
                    "--topics-file",
                    str(topics_file),
                    "--top-k",
                    str(args.top_k),
                    "--min-doc-count",
                    str(args.min_doc_count),
                    "--min-common-share",
                    str(args.min_common_share),
                ]
                ,
                env=child_env,
            )
        except subprocess.CalledProcessError as exc:
            print(f"[WARN] analyze_topics_by_cluster failed for {run_path}: {exc}")
            continue

        if not has_venn:
            print(
                f"[WARN] Skipping Venn for {run_path}: module `venn` is not installed "
                f"in interpreter {py}.\n"
                f"      Install with: {py} -m pip install venn"
            )
            analysis_dir = run_path / "cluster_analysis"
            expected = [
                analysis_dir / "viz_outlier_rate_by_cluster.png",
                analysis_dir / "viz_topic_cluster_share_heatmap.png",
                analysis_dir / "viz_topic_cluster_lift_heatmap.png",
                analysis_dir / "viz_topic_overlap_venn4.png",
            ]
            found = list_existing(expected)
            print("[INFO] Generated files:")
            for p in found:
                print(f"  - {p}")
            missing = [p for p in expected if p not in found]
            if missing:
                print("[WARN] Missing expected files:")
                for p in missing:
                    print(f"  - {p}")
            continue

        try:
            run_cmd(
                [
                    py,
                    str(venn_script),
                    "--run-dir",
                    str(run_path),
                    "--clusters",
                    args.clusters,
                    "--min-share",
                    str(args.venn_min_share),
                    "--min-doc-count",
                    str(args.venn_min_doc_count),
                    "--top-n-per-cluster",
                    str(args.venn_top_n_per_cluster),
                    "--max-topics-in-region-label",
                    str(args.venn_max_topics_in_region_label),
                    "--legend-max-topics",
                    str(args.venn_legend_max_topics),
                ],
                env=child_env,
            )
        except subprocess.CalledProcessError as exc:
            print(f"[WARN] make_topic_venn failed for {run_path}: {exc}")
            continue

        analysis_dir = run_path / "cluster_analysis"
        expected = [
            analysis_dir / "viz_outlier_rate_by_cluster.png",
            analysis_dir / "viz_topic_cluster_share_heatmap.png",
            analysis_dir / "viz_topic_cluster_lift_heatmap.png",
            analysis_dir / "viz_topic_overlap_venn4.png",
        ]
        found = list_existing(expected)
        print("[INFO] Generated files:")
        for p in found:
            print(f"  - {p}")
        missing = [p for p in expected if p not in found]
        if missing:
            print("[WARN] Missing expected files:")
            for p in missing:
                print(f"  - {p}")

    print("\n[DONE] Batch visual generation complete.")


if __name__ == "__main__":
    main()
