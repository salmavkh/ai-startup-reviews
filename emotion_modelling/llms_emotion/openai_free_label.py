#!/usr/bin/env python3
"""
Script C: Label reviews with a single free-text emotion label using OpenAI.

Reads a CSV (e.g., sampled_reviews_100.csv) with columns:
    review_id, content, ...

For each review, asks the model for ONE primary emotion label (free text).
Writes a CSV with:
    review_id, emotion_label

Usage:
    python label_emotions_open.py sampled_reviews_100.csv open_emotions.csv
"""

import argparse
import json
import os
import time
from typing import List, Dict

import pandas as pd
from openai import OpenAI


def build_prompt_reviews(batch) -> str:
    """Build JSON string with reviews for the user message."""
    reviews = [
        {
            "review_id": str(row["review_id"]),
            "content": str(row["content"]),
        }
        for _, row in batch.iterrows()
    ]
    return json.dumps({"reviews": reviews}, ensure_ascii=False)


def call_openai_open_label(client: OpenAI, batch_df: pd.DataFrame, model: str) -> List[Dict]:
    """
    Call OpenAI to get a single emotion label per review.
    Returns list of dicts: {review_id, emotion_label}.
    """
    user_payload = build_prompt_reviews(batch_df)

    system_msg = (
        "You are an annotation assistant for app reviews.\n"
        "For each review, assign ONE primary emotion label that best captures "
        "the overall emotional tone of the text.\n\n"
        "Guidelines:\n"
        "- The label can be any emotion word or short phrase, such as "
        "'frustration', 'delight', 'boredom', 'hopeful', 'mixed feelings'.\n"
        "- Do NOT restrict yourself to a fixed list of emotion names.\n"
        "- Keep labels concise (1–3 words).\n"
        "- If the review feels mostly factual or neutral, you may use "
        "'neutral' or 'no strong emotion'.\n\n"
        "Output format:\n"
        "- Respond ONLY with valid JSON.\n"
        "- Return a list of objects, each with:\n"
        '  { "review_id": "string", "emotion_label": "string" }\n'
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
                    "Return the emotion label for each item as described.\n\n"
                    f"{user_payload}"
                ),
            },
        ],
    )

    content = resp.choices[0].message.content
    data = json.loads(content)

    if isinstance(data, dict) and "results" in data:
        return data["results"]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unexpected JSON structure from model: {data}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_csv", help="Input CSV (e.g., sampled_reviews_100.csv)")
    parser.add_argument("out_csv", help="Output CSV for open emotion labels")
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

        for attempt in range(3):
            try:
                batch_results = call_openai_open_label(client, batch_df, args.model)
                break
            except Exception as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

        labels_by_id = {
            str(item["review_id"]): item.get("emotion_label", "")
            for item in batch_results
        }

        for _, row in batch_df.iterrows():
            rid = str(row["review_id"])
            label = labels_by_id.get(rid, "")
            results_rows.append({"review_id": rid, "emotion_label": label})

    out_df = pd.DataFrame(results_rows)
    out_df.to_csv(args.out_csv, index=False)
    print(f"✅ Wrote open emotion labels to {args.out_csv}")


if __name__ == "__main__":
    main()
