#!/usr/bin/env python3
import pandas as pd

def main():
    # Input paths
    emotions_path = "./runs/open_emotions.csv"
    sampled_path = "./sampled_reviews_100.csv"

    # Output path
    out_path = "./sampled_reviews_100_emotion.csv"

    # Load CSVs
    df_em = pd.read_csv(emotions_path)           # review_pk, cluster, emotion_label
    df_sample = pd.read_csv(sampled_path)        # review_pk, content, cluster

    # Merge on review_pk
    df = df_sample.merge(df_em[['review_pk', 'emotion_label']],
                         on="review_pk",
                         how="left")

    # Reorder columns
    df = df[["review_pk", "content", "cluster", "emotion_label"]]

    # Save
    df.to_csv(out_path, index=False)
    print(f"Saved merged file to {out_path}")

if __name__ == "__main__":
    main()
