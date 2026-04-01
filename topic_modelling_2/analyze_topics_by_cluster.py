#!/usr/bin/env python3
"""
Analyze BERTopic results per startup cluster (1..4) and compare themes.

Inputs (from a BERTopic run folder, e.g. topic_modelling_2/bertopic_pasted_style_n30):
- doc_topics_all_n*.csv  (review_pk, topic_id, probability)
- topics_all_n*.csv      (topic_id, top_words, ...)
- optional openai_topic_summaries.csv (topic_id, title, summary)

Outputs (to <run_dir>/cluster_analysis):
- cluster_summary.csv
- cluster_topic_stats.csv
- topic_cluster_matrix_share.csv
- distinctive_topics_by_cluster.csv
- common_topics_across_clusters.csv
- representative_docs.csv
- report.md
"""

import argparse
import ast
import glob
import os
import re
import sqlite3
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def pick_single_file(pattern: str, label: str) -> str:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {label} file found for pattern: {pattern}")
    if len(matches) > 1:
        # newest file usually best when multiple runs exist
        matches = sorted(matches, key=os.path.getmtime)
    return matches[-1]


def load_cluster_map(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT r.review_pk, s.cluster, r.content
            FROM reviews r
            JOIN startups s ON s.startup_id = r.startup_id
            WHERE s.cluster IS NOT NULL
            """,
            conn,
        )
    finally:
        conn.close()
    df["review_pk"] = df["review_pk"].astype(int)
    df["cluster"] = df["cluster"].astype(int)
    return df


def representation_to_text(val: object) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                toks = [str(x).strip() for x in parsed if str(x).strip()]
                return ", ".join(toks)
        except Exception:
            pass
    return s


def normalize_doc_topics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename = {}
    if "topic_id" not in out.columns and "Topic" in out.columns:
        rename["Topic"] = "topic_id"
    if "probability" not in out.columns and "max_probability" in out.columns:
        rename["max_probability"] = "probability"
    if rename:
        out = out.rename(columns=rename)

    required = {"review_pk", "topic_id"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"doc-topics file missing required columns: {sorted(missing)}")

    out["review_pk"] = pd.to_numeric(out["review_pk"], errors="coerce")
    out["topic_id"] = pd.to_numeric(out["topic_id"], errors="coerce")
    out = out.dropna(subset=["review_pk", "topic_id"]).copy()
    out["review_pk"] = out["review_pk"].astype(int)
    out["topic_id"] = out["topic_id"].astype(int)

    if "probability" in out.columns:
        out["probability"] = pd.to_numeric(out["probability"], errors="coerce")
    else:
        out["probability"] = np.nan
    return out


def normalize_topics_info(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "topic_id" not in out.columns and "Topic" in out.columns:
        out = out.rename(columns={"Topic": "topic_id"})
    if "topic_id" not in out.columns:
        raise ValueError("topics file must contain `topic_id` or `Topic`.")

    out["topic_id"] = pd.to_numeric(out["topic_id"], errors="coerce")
    out = out.dropna(subset=["topic_id"]).copy()
    out["topic_id"] = out["topic_id"].astype(int)

    if "top_words" not in out.columns:
        if "Representation" in out.columns:
            out["top_words"] = out["Representation"].map(representation_to_text)
        elif "Name" in out.columns:
            out["top_words"] = out["Name"].astype(str)
        else:
            label_col = next((c for c in out.columns if c != "topic_id"), None)
            out["top_words"] = out[label_col].astype(str) if label_col else out["topic_id"].astype(str)
    else:
        out["top_words"] = out["top_words"].astype(str)
    return out


def normalized_entropy(counts: pd.Series) -> float:
    arr = counts.to_numpy(dtype=float)
    if arr.sum() <= 0:
        return 0.0
    p = arr / arr.sum()
    p = p[p > 0]
    if len(p) <= 1:
        return 0.0
    h = -np.sum(p * np.log(p))
    hmax = np.log(len(p))
    return float(h / hmax) if hmax > 0 else 0.0


def snippet(text: str, n: int = 220) -> str:
    t = " ".join(str(text).split())
    return t[:n] + ("..." if len(t) > n else "")


def create_visualizations(
    out_dir: str,
    cluster_summary: pd.DataFrame,
    topic_matrix: pd.DataFrame,
    cluster_topic_stats: pd.DataFrame,
    overlap_matrix: pd.DataFrame,
    overlap_topics: pd.DataFrame,
    overlap_signatures: pd.DataFrame,
    heatmap_top_n: int = 30,
) -> List[str]:
    """
    Create 1-2 quick visuals:
    1) Cluster outlier rate bar chart
    2) Topic-share heatmap (top topics by max cluster share)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] matplotlib unavailable; skipping visualization export ({exc})")
        return []

    saved: List[str] = []

    # 1) Outlier-rate bar chart
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    x = cluster_summary["cluster"].astype(str).tolist()
    y = (cluster_summary["outlier_rate"] * 100.0).to_numpy()
    ax1.bar(x, y, color="#4C78A8")
    ax1.set_title("Outlier Rate by Cluster")
    ax1.set_xlabel("Cluster")
    ax1.set_ylabel("Outlier Rate (%)")
    ax1.set_ylim(0, max(45, float(np.max(y)) + 5))
    for i, v in enumerate(y):
        ax1.text(i, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig1.tight_layout()
    p1 = os.path.join(out_dir, "viz_outlier_rate_by_cluster.png")
    fig1.savefig(p1, dpi=180)
    plt.close(fig1)
    saved.append(p1)

    # 2) Topic-share heatmap for top-N topics (with clipped color scale to reduce dominance effects)
    share_cols = [c for c in topic_matrix.columns if isinstance(c, int)]
    if share_cols:
        top = topic_matrix.sort_values("max_cluster_share", ascending=False).head(heatmap_top_n).copy()
        data = top[share_cols].to_numpy(dtype=float)
        row_labels = [f"{int(t)}: {str(lbl)[:38]}" for t, lbl in zip(top["topic_id"], top["topic_display"])]
        col_labels = [str(c) for c in share_cols]

        fig2, ax2 = plt.subplots(figsize=(10, max(6, 0.35 * len(top))))
        positive = data[data > 0]
        vmax_share = float(np.quantile(positive, 0.95)) if positive.size else 1.0
        vmax_share = max(vmax_share, float(np.max(data)) * 0.35, 0.05)
        im = ax2.imshow(data, aspect="auto", vmin=0.0, vmax=vmax_share)
        ax2.set_title(f"Topic Share by Cluster (Top {len(top)} Topics)")
        ax2.set_xlabel("Cluster")
        ax2.set_ylabel("Topic")
        ax2.set_xticks(np.arange(len(col_labels)))
        ax2.set_xticklabels(col_labels)
        ax2.set_yticks(np.arange(len(row_labels)))
        ax2.set_yticklabels(row_labels, fontsize=8)
        cbar = fig2.colorbar(im, ax=ax2)
        cbar.set_label("Share In Cluster")
        fig2.tight_layout()
        p2 = os.path.join(out_dir, "viz_topic_cluster_share_heatmap.png")
        fig2.savefig(p2, dpi=180)
        plt.close(fig2)
        saved.append(p2)

        # 3) Lift-vs-global heatmap on same top topics
        lift_pivot = cluster_topic_stats.pivot_table(
            index="topic_id",
            columns="cluster",
            values="lift_vs_global",
            fill_value=0.0,
        )
        lift_top = lift_pivot.reindex(top["topic_id"].tolist()).fillna(0.0)
        lift_data = lift_top[share_cols].to_numpy(dtype=float)
        positive_lift = lift_data[lift_data > 0]
        vmax_lift = float(np.quantile(positive_lift, 0.95)) if positive_lift.size else 1.0
        vmax_lift = max(vmax_lift, 1.0)

        fig3, ax3 = plt.subplots(figsize=(10, max(6, 0.35 * len(top))))
        im3 = ax3.imshow(lift_data, aspect="auto", vmin=0.0, vmax=vmax_lift)
        ax3.set_title(f"Topic Lift vs Global by Cluster (Top {len(top)} Topics)")
        ax3.set_xlabel("Cluster")
        ax3.set_ylabel("Topic")
        ax3.set_xticks(np.arange(len(col_labels)))
        ax3.set_xticklabels(col_labels)
        ax3.set_yticks(np.arange(len(row_labels)))
        ax3.set_yticklabels(row_labels, fontsize=8)
        cbar3 = fig3.colorbar(im3, ax=ax3)
        cbar3.set_label("Lift (P(topic|cluster) / P(topic overall))")
        fig3.tight_layout()
        p3 = os.path.join(out_dir, "viz_topic_cluster_lift_heatmap.png")
        fig3.savefig(p3, dpi=180)
        plt.close(fig3)
        saved.append(p3)

    # 4) Cluster overlap heatmap (weighted Jaccard on topic-share vectors)
    if overlap_matrix is not None and len(overlap_matrix) > 0:
        clusters = [c for c in overlap_matrix.columns if c != "cluster"]
        data4 = overlap_matrix[clusters].to_numpy(dtype=float)
        row_labels4 = overlap_matrix["cluster"].astype(str).tolist()
        col_labels4 = [str(c) for c in clusters]

        fig4, ax4 = plt.subplots(figsize=(6, 5))
        im4 = ax4.imshow(data4, aspect="auto", vmin=0.0, vmax=1.0)
        ax4.set_title("Cluster Topic Overlap (Weighted Jaccard)")
        ax4.set_xlabel("Cluster")
        ax4.set_ylabel("Cluster")
        ax4.set_xticks(np.arange(len(col_labels4)))
        ax4.set_xticklabels(col_labels4)
        ax4.set_yticks(np.arange(len(row_labels4)))
        ax4.set_yticklabels(row_labels4)
        cbar4 = fig4.colorbar(im4, ax=ax4)
        cbar4.set_label("Overlap")
        fig4.tight_layout()
        p4 = os.path.join(out_dir, "viz_cluster_overlap_weighted_jaccard.png")
        fig4.savefig(p4, dpi=180)
        plt.close(fig4)
        saved.append(p4)

    # 5) Topic-overlap membership heatmap (actual topics across clusters)
    if overlap_topics is not None and len(overlap_topics) > 0:
        cluster_cols = [c for c in overlap_topics.columns if isinstance(c, int)]
        top_overlap = overlap_topics.head(40).copy()
        data5 = top_overlap[cluster_cols].to_numpy(dtype=float)
        row_labels5 = [
            f"{int(t)}: {str(lbl)[:42]}"
            for t, lbl in zip(top_overlap["topic_id"], top_overlap["topic_display"])
        ]
        col_labels5 = [str(c) for c in cluster_cols]

        fig5, ax5 = plt.subplots(figsize=(9, max(6, 0.33 * len(top_overlap))))
        im5 = ax5.imshow(data5, aspect="auto", vmin=0.0, vmax=1.0)
        ax5.set_title("Topic Overlap Membership (Venn-like)")
        ax5.set_xlabel("Cluster")
        ax5.set_ylabel("Topic")
        ax5.set_xticks(np.arange(len(col_labels5)))
        ax5.set_xticklabels(col_labels5)
        ax5.set_yticks(np.arange(len(row_labels5)))
        ax5.set_yticklabels(row_labels5, fontsize=8)
        cbar5 = fig5.colorbar(im5, ax=ax5)
        cbar5.set_label("Present (>= min_common_share)")
        fig5.tight_layout()
        p5 = os.path.join(out_dir, "viz_topic_overlap_membership_heatmap.png")
        fig5.savefig(p5, dpi=180)
        plt.close(fig5)
        saved.append(p5)

    # 6) Overlap signature counts (UpSet-like summary for 4 clusters)
    if overlap_signatures is not None and len(overlap_signatures) > 0:
        sig = overlap_signatures.head(20).copy()
        fig6, ax6 = plt.subplots(figsize=(10, max(5, 0.4 * len(sig))))
        y = np.arange(len(sig))
        ax6.barh(y, sig["topic_count"].to_numpy(dtype=float), color="#54A24B")
        ax6.set_yticks(y)
        ax6.set_yticklabels(sig["membership_signature"].tolist(), fontsize=9)
        ax6.invert_yaxis()
        ax6.set_xlabel("Number of Topics")
        ax6.set_title("Topic Overlap Signatures (Venn-like)")
        for i, v in enumerate(sig["topic_count"].to_numpy(dtype=float)):
            ax6.text(v + 0.1, i, f"{int(v)}", va="center", fontsize=8)
        fig6.tight_layout()
        p6 = os.path.join(out_dir, "viz_topic_overlap_signatures.png")
        fig6.savefig(p6, dpi=180)
        plt.close(fig6)
        saved.append(p6)

    return saved


def clean_display_title(title: str) -> str:
    s = str(title or "").strip()
    s = re.sub(r"^```[a-zA-Z]*", "", s).strip()
    s = s.replace("```", "").strip()
    s = s.removeprefix("Title:").strip()
    return s


def looks_bad_title(title: str) -> bool:
    s = clean_display_title(title).lower()
    if not s:
        return True
    if s in {"json", "{", "}"}:
        return True
    if s.startswith("{") or s.startswith("["):
        return True
    if len(s) < 2:
        return True
    return False


def build_topic_overlap_membership(
    stats: pd.DataFrame,
    topic_labels: pd.DataFrame,
    min_common_share: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build per-topic cluster-membership matrix using share threshold.
    """
    share_pivot = stats.pivot_table(
        index="topic_id",
        columns="cluster",
        values="share_in_cluster",
        fill_value=0.0,
    )
    cluster_cols = sorted(share_pivot.columns.tolist())
    membership = (share_pivot[cluster_cols] >= float(min_common_share)).astype(int)
    membership = membership.reset_index()
    membership = membership.merge(
        topic_labels[["topic_id", "topic_display"]],
        on="topic_id",
        how="left",
    )

    membership["clusters_present"] = membership[cluster_cols].sum(axis=1).astype(int)
    membership["membership_signature"] = membership.apply(
        lambda r: "&".join(str(c) for c in cluster_cols if int(r[c]) == 1) or "none",
        axis=1,
    )

    # Bring max share for sorting context.
    max_share = share_pivot.max(axis=1).rename("max_cluster_share").reset_index()
    membership = membership.merge(max_share, on="topic_id", how="left")
    membership = membership.sort_values(
        ["clusters_present", "max_cluster_share"],
        ascending=[False, False],
    ).reset_index(drop=True)

    sig = (
        membership[membership["clusters_present"] > 0]
        .groupby("membership_signature", as_index=False)
        .agg(topic_count=("topic_id", "count"))
        .sort_values("topic_count", ascending=False)
        .reset_index(drop=True)
    )
    return membership, sig


def compute_cluster_overlap_weighted_jaccard(stats: pd.DataFrame) -> pd.DataFrame:
    """
    Weighted Jaccard overlap between clusters using topic-share vectors.
    overlap(c1,c2) = sum_i min(p_i, q_i) / sum_i max(p_i, q_i)
    where p_i = P(topic_i | cluster c1), q_i = P(topic_i | cluster c2)
    """
    pivot = stats.pivot_table(
        index="topic_id",
        columns="cluster",
        values="share_in_cluster",
        fill_value=0.0,
    )
    clusters = sorted(pivot.columns.tolist())
    rows: List[Dict] = []
    for c1 in clusters:
        v1 = pivot[c1].to_numpy(dtype=float)
        row = {"cluster": int(c1)}
        for c2 in clusters:
            v2 = pivot[c2].to_numpy(dtype=float)
            num = float(np.minimum(v1, v2).sum())
            den = float(np.maximum(v1, v2).sum())
            overlap = num / den if den > 0 else 0.0
            row[int(c2)] = overlap
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="topic_modelling_2/bertopic_pasted_style_n30")
    ap.add_argument("--db", default="db/reviews.sqlite")
    ap.add_argument("--doc-topics-file", default="")
    ap.add_argument("--topics-file", default="")
    ap.add_argument("--openai-summaries-file", default="")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--min-doc-count", type=int, default=25)
    ap.add_argument("--min-common-share", type=float, default=0.02)
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    out_dir = os.path.join(run_dir, "cluster_analysis")
    os.makedirs(out_dir, exist_ok=True)

    doc_topics_file = (
        os.path.abspath(args.doc_topics_file)
        if args.doc_topics_file
        else pick_single_file(os.path.join(run_dir, "doc_topics_all_n*.csv"), "doc-topics")
    )
    topics_file = (
        os.path.abspath(args.topics_file)
        if args.topics_file
        else pick_single_file(os.path.join(run_dir, "topics_all_n*.csv"), "topics")
    )

    print(f"[INFO] doc_topics_file: {doc_topics_file}")
    print(f"[INFO] topics_file: {topics_file}")

    doc_topics = normalize_doc_topics(pd.read_csv(doc_topics_file))
    topics_df = normalize_topics_info(pd.read_csv(topics_file))

    cluster_map = load_cluster_map(args.db).rename(columns={"cluster": "cluster_db", "content": "content_db"})
    merged = doc_topics.merge(cluster_map, on="review_pk", how="left", validate="many_to_one")

    if "cluster" in merged.columns:
        merged["cluster"] = pd.to_numeric(merged["cluster"], errors="coerce")
        merged["cluster"] = merged["cluster"].fillna(merged["cluster_db"])
    else:
        merged["cluster"] = merged["cluster_db"]

    if "content" in merged.columns:
        merged["content"] = merged["content"].fillna(merged["content_db"])
    elif "clean_text" in merged.columns:
        merged["content"] = merged["clean_text"].fillna(merged["content_db"])
    else:
        merged["content"] = merged["content_db"]

    missing_cluster = int(merged["cluster"].isna().sum())
    if missing_cluster > 0:
        print(f"[WARN] {missing_cluster} rows missing cluster mapping; they will be dropped.")
        merged = merged.dropna(subset=["cluster"])
    merged["cluster"] = merged["cluster"].astype(int)

    # topic label map
    label_col = "top_words"
    topic_labels = topics_df[["topic_id", label_col]].copy()
    topic_labels = topic_labels.rename(columns={label_col: "topic_label"})

    openai_file = args.openai_summaries_file.strip()
    if not openai_file:
        candidate = os.path.join(run_dir, "openai_topic_summaries.csv")
        if os.path.exists(candidate):
            openai_file = candidate
    if openai_file and os.path.exists(openai_file):
        oai = pd.read_csv(openai_file)
        if {"topic_id", "title"}.issubset(oai.columns):
            oai = oai[["topic_id", "title"]].rename(columns={"title": "topic_title"})
            topic_labels = topic_labels.merge(oai, on="topic_id", how="left")
            topic_labels["topic_title"] = topic_labels["topic_title"].map(clean_display_title)
            topic_labels["topic_display"] = topic_labels["topic_title"].fillna(topic_labels["topic_label"])
            bad_mask = topic_labels["topic_display"].map(looks_bad_title)
            topic_labels.loc[bad_mask, "topic_display"] = topic_labels.loc[bad_mask, "topic_label"]
        else:
            topic_labels["topic_display"] = topic_labels["topic_label"]
    else:
        topic_labels["topic_display"] = topic_labels["topic_label"]

    total_docs = len(merged)
    non_outlier = merged[merged["topic_id"] != -1].copy()
    non_outlier_total = len(non_outlier)
    if non_outlier_total == 0:
        raise RuntimeError("All documents are outliers (-1); cannot compare cluster topics.")

    # ---------- cluster summary ----------
    cluster_summary_rows: List[Dict] = []
    for cluster, g in merged.groupby("cluster"):
        total_c = len(g)
        out_c = int((g["topic_id"] == -1).sum())
        non_c = g[g["topic_id"] != -1]
        active_topics = int(non_c["topic_id"].nunique())
        avg_prob_all = float(g["probability"].mean())
        avg_prob_non = float(non_c["probability"].mean()) if len(non_c) else float("nan")
        entropy = normalized_entropy(non_c["topic_id"].value_counts()) if len(non_c) else 0.0
        cluster_summary_rows.append(
            {
                "cluster": int(cluster),
                "docs_total": int(total_c),
                "docs_non_outlier": int(len(non_c)),
                "outlier_docs": int(out_c),
                "outlier_rate": float(out_c / max(1, total_c)),
                "active_topics": active_topics,
                "avg_probability_all": avg_prob_all,
                "avg_probability_non_outlier": avg_prob_non,
                "topic_entropy_norm": entropy,
            }
        )
    cluster_summary = pd.DataFrame(cluster_summary_rows).sort_values("cluster")
    cluster_summary_path = os.path.join(out_dir, "cluster_summary.csv")
    cluster_summary.to_csv(cluster_summary_path, index=False)

    # ---------- topic stats per cluster ----------
    topic_global_counts = non_outlier["topic_id"].value_counts()
    topic_global_share = topic_global_counts / non_outlier_total
    cluster_non_counts = (
        non_outlier.groupby("cluster")["review_pk"].count().rename("cluster_non_outlier_docs")
    )

    stats = (
        non_outlier.groupby(["cluster", "topic_id"], as_index=False)
        .agg(doc_count=("review_pk", "count"), avg_probability=("probability", "mean"))
    )
    stats = stats.merge(cluster_non_counts, on="cluster", how="left")
    stats["share_in_cluster"] = stats["doc_count"] / stats["cluster_non_outlier_docs"]
    stats["global_topic_count"] = stats["topic_id"].map(topic_global_counts)
    stats["global_topic_share"] = stats["topic_id"].map(topic_global_share)
    stats["share_of_topic"] = stats["doc_count"] / stats["global_topic_count"]
    stats["lift_vs_global"] = stats["share_in_cluster"] / stats["global_topic_share"]
    stats = stats.merge(topic_labels[["topic_id", "topic_display"]], on="topic_id", how="left")

    cluster_topic_stats_path = os.path.join(out_dir, "cluster_topic_stats.csv")
    stats.sort_values(["cluster", "share_in_cluster"], ascending=[True, False]).to_csv(
        cluster_topic_stats_path, index=False
    )

    overlap_matrix = compute_cluster_overlap_weighted_jaccard(stats)
    overlap_matrix_path = os.path.join(out_dir, "cluster_overlap_weighted_jaccard.csv")
    overlap_matrix.to_csv(overlap_matrix_path, index=False)

    overlap_topics, overlap_signatures = build_topic_overlap_membership(
        stats=stats,
        topic_labels=topic_labels,
        min_common_share=args.min_common_share,
    )
    overlap_topics_path = os.path.join(out_dir, "topic_overlap_membership.csv")
    overlap_topics.to_csv(overlap_topics_path, index=False)
    overlap_signatures_path = os.path.join(out_dir, "topic_overlap_signatures.csv")
    overlap_signatures.to_csv(overlap_signatures_path, index=False)

    # ---------- matrix for easy side-by-side comparison ----------
    matrix = stats.pivot_table(
        index="topic_id",
        columns="cluster",
        values="share_in_cluster",
        fill_value=0.0,
    )
    matrix = matrix.reset_index()
    matrix = matrix.merge(topic_labels[["topic_id", "topic_display"]], on="topic_id", how="left")
    share_cols = [c for c in matrix.columns if isinstance(c, int)]
    matrix["max_cluster_share"] = matrix[share_cols].max(axis=1)
    matrix = matrix.sort_values("max_cluster_share", ascending=False)
    matrix_path = os.path.join(out_dir, "topic_cluster_matrix_share.csv")
    matrix.to_csv(matrix_path, index=False)

    # ---------- distinctive topics per cluster ----------
    distinctive = stats[stats["doc_count"] >= args.min_doc_count].copy()
    distinctive = distinctive.sort_values(
        ["cluster", "lift_vs_global", "share_in_cluster", "doc_count"],
        ascending=[True, False, False, False],
    )
    distinctive = distinctive.groupby("cluster", as_index=False).head(args.top_k)
    distinctive_path = os.path.join(out_dir, "distinctive_topics_by_cluster.csv")
    distinctive.to_csv(distinctive_path, index=False)

    # ---------- common topics across all clusters ----------
    present = stats[stats["share_in_cluster"] >= args.min_common_share].copy()
    present_counts = present.groupby("topic_id")["cluster"].nunique().rename("clusters_present")
    common = matrix.merge(present_counts, on="topic_id", how="left").fillna({"clusters_present": 0})
    n_clusters = int(cluster_summary["cluster"].nunique())
    common = common[common["clusters_present"] == n_clusters].copy()
    if share_cols:
        common["min_share"] = common[share_cols].min(axis=1)
        common["avg_share"] = common[share_cols].mean(axis=1)
        common["std_share"] = common[share_cols].std(axis=1)
        common = common.sort_values(["avg_share", "min_share"], ascending=[False, False])
    common_path = os.path.join(out_dir, "common_topics_across_clusters.csv")
    common.to_csv(common_path, index=False)

    # ---------- representative docs for manual checks ----------
    rep = merged[merged["topic_id"] != -1].copy()
    rep = rep.merge(
        distinctive[["cluster", "topic_id"]].drop_duplicates(),
        on=["cluster", "topic_id"],
        how="inner",
    )
    rep = rep.sort_values(["cluster", "topic_id", "probability"], ascending=[True, True, False])
    rep = rep.groupby(["cluster", "topic_id"], as_index=False).head(3)
    rep = rep.merge(topic_labels[["topic_id", "topic_display"]], on="topic_id", how="left")
    rep["content_snippet"] = rep["content"].map(snippet)
    rep_cols = ["cluster", "topic_id", "topic_display", "review_pk", "probability", "content_snippet"]
    rep_path = os.path.join(out_dir, "representative_docs.csv")
    rep[rep_cols].to_csv(rep_path, index=False)

    # ---------- visualizations ----------
    viz_paths = create_visualizations(
        out_dir=out_dir,
        cluster_summary=cluster_summary,
        topic_matrix=matrix,
        cluster_topic_stats=stats,
        overlap_matrix=overlap_matrix,
        overlap_topics=overlap_topics,
        overlap_signatures=overlap_signatures,
        heatmap_top_n=30,
    )

    # ---------- markdown report ----------
    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Cluster Topic Comparison Report\n\n")
        f.write("## Inputs\n")
        f.write(f"- run_dir: `{run_dir}`\n")
        f.write(f"- doc_topics_file: `{os.path.basename(doc_topics_file)}`\n")
        f.write(f"- topics_file: `{os.path.basename(topics_file)}`\n")
        f.write(f"- total_docs_joined: **{total_docs}**\n")
        f.write(f"- non_outlier_docs: **{non_outlier_total}**\n\n")

        f.write("## Cluster Summary\n")
        f.write("```text\n")
        f.write(cluster_summary.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Top Distinctive Topics Per Cluster\n")
        for c in sorted(distinctive["cluster"].unique().tolist()):
            f.write(f"### Cluster {c}\n")
            d = distinctive[distinctive["cluster"] == c][
                ["topic_id", "topic_display", "doc_count", "share_in_cluster", "lift_vs_global"]
            ]
            f.write("```text\n")
            f.write(d.to_string(index=False))
            f.write("\n```\n\n")
        if viz_paths:
            f.write("## Visualizations\n")
            for p in viz_paths:
                f.write(f"- `{os.path.basename(p)}`\n")
            f.write("\n")

    # ---------- terminal preview ----------
    print("\n=== CLUSTER SUMMARY ===")
    print(cluster_summary.to_string(index=False))
    print("\n=== DISTINCTIVE TOPICS (TOP 5 EACH) ===")
    for c in sorted(distinctive["cluster"].unique().tolist()):
        print(f"\n[Cluster {c}]")
        show = distinctive[distinctive["cluster"] == c][
            ["topic_id", "topic_display", "doc_count", "share_in_cluster", "lift_vs_global"]
        ].head(5)
        print(show.to_string(index=False))

    print("\n[INFO] Wrote files:")
    for p in [
        cluster_summary_path,
        cluster_topic_stats_path,
        matrix_path,
        distinctive_path,
        common_path,
        overlap_matrix_path,
        overlap_topics_path,
        overlap_signatures_path,
        rep_path,
        report_path,
        *viz_paths,
    ]:
        print(f"- {p}")


if __name__ == "__main__":
    main()
