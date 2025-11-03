#!/usr/bin/env python3
import os, glob, argparse, json
import pandas as pd

EMOTIONS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]

def load_all(input_dir: str) -> pd.DataFrame:
    paths = glob.glob(os.path.join(input_dir, "*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files in {input_dir}")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        if "Content" not in df.columns or "emotion" not in df.columns:
            raise ValueError(f"{p} must have columns: Content, emotion")
        df = df[["Content", "emotion"]].copy()
        df["source_file"] = os.path.basename(p)
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    out.dropna(subset=["Content", "emotion"], inplace=True)
    out["Content"] = out["Content"].astype(str).str.strip()
    out["emotion"] = out["emotion"].astype(str).str.strip().str.lower()
    out = out[out["Content"].str.len() > 0]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="./human_labelled_emotion")
    ap.add_argument("--out_content_only", default="./runs/sampled_reviews.csv")
    ap.add_argument("--out_with_labels", default="./runs/sampled_reviews_with_labels.csv")
    ap.add_argument("--k", type=int, default=5, help="max per emotion")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_dir", default="./runs/sample")
    args = ap.parse_args()

    os.makedirs("./runs", exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    df_all = load_all(args.in_dir)

    # Drop rows whose emotion is not in fixed list
    unknown = df_all[~df_all["emotion"].isin(EMOTIONS)].copy()
    if not unknown.empty:
        unknown.to_csv(os.path.join(args.log_dir, "dropped_unknown_emotions.csv"), index=False)
    df = df_all[df_all["emotion"].isin(EMOTIONS)].copy()

    # Resolve conflicts: same Content but different emotion → drop all those contents
    grp = df.groupby("Content")["emotion"].nunique().reset_index(name="n_emos")
    conflicted_contents = set(grp[grp["n_emos"] > 1]["Content"])
    conflicts = df[df["Content"].isin(conflicted_contents)].copy()
    if not conflicts.empty:
        conflicts.to_csv(os.path.join(args.log_dir, "conflicts.csv"), index=False)
    df_clean = df[~df["Content"].isin(conflicted_contents)].copy()

    # Deduplicate exact Content
    df_clean = df_clean.drop_duplicates(subset=["Content"])

    # Stratified sample: min(k, count) per emotion
    parts = []
    counts = {}
    for emo in EMOTIONS:
        sub = df_clean[df_clean["emotion"] == emo]
        n = len(sub)
        if n == 0:
            continue
        take = min(args.k, n)
        counts[emo] = int(take)
        parts.append(sub.sample(n=take, random_state=args.seed))
    sampled = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Content","emotion"])

    # Shuffle
    sampled = sampled.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Save outputs
    sampled[["Content"]].to_csv(args.out_content_only, index=False)
    sampled[["Content","emotion"]].to_csv(args.out_with_labels, index=False)

    # Summary
    meta = {"total": int(len(sampled)), "per_emotion": counts, "k": args.k, "seed": args.seed}
    with open(os.path.join(args.log_dir, "summary.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved Content-only: {args.out_content_only}  and With-labels: {args.out_with_labels}")
    print("Counts per emotion (capped):", counts)

if __name__ == "__main__":
    main()
