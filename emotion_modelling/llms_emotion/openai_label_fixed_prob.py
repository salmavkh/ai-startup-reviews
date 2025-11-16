#!/usr/bin/env python3
"""
Script B: Label reviews with emotion probabilities from a fixed set using OpenAI.

Reads a CSV (e.g., sampled_reviews_100.csv) with columns:
    review_id, content, ...

For each review, asks the model to assign probabilities over EMOTIONS.
Writes a CSV with columns:
    review_id, emotion_<name> for each emotion.

Usage:
    python label_emotions_fixed.py sampled_reviews_100.csv fixed_emotions.csv
"""

import argparse
import json
import os
import time
from typing import List, Dict

import pandas as pd
from openai import OpenAI

# You can change this list if you want a different fixed set
EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]


def build_prompt_reviews(batch) -> str:
    """Build the JSON string with reviews for the user message."""
    reviews = [
        {
            "review_id": str(row["review_id"]),
            "content": str(row["content"]),
        }
        for _, row in batch.iterrows()
    ]
    return json.dumps({"reviews": reviews}, ensure_ascii=False)


def call_openai_fixed(client: OpenAI, batch_df: pd.DataFrame, model: str) -> List[Dict]:
    """
    Call OpenAI to get emotion probabilities for a batch of reviews.
    Returns a list of dicts: {review_id, probs: {emotion: p, ...}}.
    """
    user_payload = build_prompt_reviews(batch_df)

    system_msg = (
        "You are an emotion-annotation assistant for app reviews.\n"
        f"For each review, estimate the probability that its overall emotional tone "
        f"belongs to each of the following emotion categories: {', '.join(EMOTIONS)}.\n\n"
        "Requirements:\n"
        f"- For each review, output probabilities for *all* {len(EMOTIONS)} emotions.\n"
        "- Probabilities must be between 0 and 1 and should sum to 1 "
        "(small rounding error is okay).\n"
        "- Use 'neutral' when the review is mostly factual, mixed, or not strongly emotional.\n"
        "- Respond ONLY with valid JSON matching this schema:\n"
        '[\n'
        '  {\n'
        '    "review_id": "string",\n'
        '    "probs": {\n'
        '      "joy": 0.0,\n'
        '      "sadness": 0.0,\n'
        '      "...": 0.0\n'
        '    }\n'
        '  }, ...\n'
        ']'
    )

    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": (
                    "Here is the list of reviews as JSON. "
                    "Return the emotion probabilities as described.\n\n"
                    f"{user_payload}"
                ),
            },
        ],
    )

    # response_format=json_object => content is a single JSON object/string
    content = resp.choices[0].message.content
    data = json.loads(content)

    # You can either return data directly (if it’s already a list)
    # or if you wrapped it, adapt here.
    # Expecting data to be like {"results": [ ... ]} or just [ ... ].
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unexpected JSON structure from model: {data}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_csv", help="Input CSV (e.g., sampled_reviews_100.csv)")
    parser.add_argument("out_csv", help="Output CSV for emotion probabilities")
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="OpenAI model name (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of reviews per API call (default: 10)",
    )
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Please set OPENAI_API_KEY in your environment.")

    client = OpenAI(api_key=api_key)

    df = pd.read_csv(args.in_csv)
    if "review_id" not in df.columns or "content" not in df.columns:
        raise ValueError("CSV must contain columns 'review_id' and 'content'.")

    results_rows = []

    for start in range(0, len(df), args.batch_size):
        batch_df = df.iloc[start : start + args.batch_size]
        print(f"Processing rows {start}–{start + len(batch_df) - 1} ...")

        # Basic retry loop
        for attempt in range(3):
            try:
                batch_results = call_openai_fixed(client, batch_df, args.model)
                break
            except Exception as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

        # Map output back to rows
        probs_by_id = {str(item["review_id"]): item["probs"] for item in batch_results}

        for _, row in batch_df.iterrows():
            rid = str(row["review_id"])
            probs = probs_by_id.get(rid)
            if probs is None:
                # if model skipped something, fill with NaN
                probs = {emotion: float("nan") for emotion in EMOTIONS}

            out_row = {"review_id": rid}
            for emotion in EMOTIONS:
                out_row[f"emotion_{emotion}"] = float(probs.get(emotion, 0.0))
            results_rows.append(out_row)

    out_df = pd.DataFrame(results_rows)
    out_df.to_csv(args.out_csv, index=False)
    print(f"✅ Wrote fixed emotion probabilities to {args.out_csv}")


if __name__ == "__main__":
    main()
