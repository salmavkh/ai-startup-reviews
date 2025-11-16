#!/usr/bin/env python3
"""
Script B: Label reviews with emotion probabilities from a fixed set using OpenAI.

Input CSV (from sample_100_reviews.py) must have:
    review_pk, content, cluster

For each review, asks the model to assign probabilities over EMOTIONS.

Output CSV:
    ./runs/fixed_emotions.csv
with columns:
    review_pk, cluster, emotion_joy, emotion_sadness, ..., emotion_neutral
"""

import os
import time
import json
import requests
import pandas as pd

# --- Load .env from ../../.env relative to this script ---
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(__file__)
ENV_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".env"))
load_dotenv(ENV_PATH)
# ---------------------------------------------------------

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise SystemExit("OPENAI_API_KEY not set (looked in ../../.env)")

# Fixed set of emotions for probability distribution
EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]

IN_CSV   = "./sampled_reviews_100.csv"
OUT_CSV  = "./runs/fixed_emotions.csv"
LOG_PATH = "./runs/fixed_emotions_errors.jsonl"
SLEEP_MS = 1200  # extra delay between calls (ms)


def call_openai_probs(review_text: str) -> dict:
    """
    Ask the model to return probabilities over EMOTIONS for a single review.

    Expected JSON response from the model, e.g.:
        {
          "joy": 0.1,
          "sadness": 0.2,
          ...
          "neutral": 0.3
        }
    """
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    emotion_list = ", ".join(EMOTIONS)

    system_msg = (
        "You are an emotion-annotation assistant for app reviews.\n"
        f"For the given review, estimate the probability that its overall emotional tone "
        f"belongs to each of these emotion categories: {emotion_list}.\n\n"
        "Requirements:\n"
        f"- Output probabilities for ALL of these emotions: {emotion_list}.\n"
        "- Each probability must be between 0 and 1.\n"
        "- Probabilities should sum to 1 (small rounding error is okay).\n"
        "- Use 'neutral' when the review is mostly factual, mixed, or not strongly emotional.\n"
        "- Respond ONLY with a single JSON object, no extra text. Example:\n"
        '{\"joy\": 0.3, \"sadness\": 0.1, \"anger\": 0.0, \"fear\": 0.0, '
        '\"surprise\": 0.1, \"disgust\": 0.0, \"neutral\": 0.5}'
    )

    user_msg = f"Review text:\n\"{review_text}\""

    payload = {
        "model": "gpt-4.1-mini",
        "temperature": 0.0,
        "max_tokens": 200,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }

    r = requests.post(url, json=payload, headers=headers, timeout=60)
    if r.status_code == 429:
        retry_after = float(r.headers.get("Retry-After", "1"))
        time.sleep(max(1.0, retry_after))
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]

    # Try to parse JSON from the response
    try:
        probs = json.loads(content)
    except json.JSONDecodeError:
        # Fallback: try to grab substring between first '{' and last '}'
        start = content.find("{")
        end = content.rfind("}") + 1
        if start == -1 or end == 0:
            raise
        probs = json.loads(content[start:end])

    return probs


def main():
    df = pd.read_csv(IN_CSV)
    required_cols = {"review_pk", "content", "cluster"}
    if not required_cols.issubset(df.columns):
        raise SystemExit(f"Input CSV must have columns: {required_cols}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    out_rows = []

    for i, row in df.iterrows():
        pk = row["review_pk"]
        text = str(row["content"])
        cluster = row["cluster"]

        try:
            probs = call_openai_probs(text)
        except Exception as e:
            probs = {}
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"i": int(i), "review_pk": pk, "error": str(e)}
                    )
                    + "\n"
                )

        # Build output row with all emotions
        row_out = {
            "review_pk": pk,
            "cluster": cluster,
        }
        for emo in EMOTIONS:
            try:
                row_out[f"emotion_{emo}"] = float(probs.get(emo, 0.0))
            except Exception:
                row_out[f"emotion_{emo}"] = ""
        out_rows.append(row_out)

        if SLEEP_MS > 0:
            time.sleep(SLEEP_MS / 1000.0)
        if (i + 1) % 20 == 0:
            print(f"[fixed] processed {i+1}/{len(df)}")

    pd.DataFrame(out_rows).to_csv(OUT_CSV, index=False)
    print(f"Saved fixed emotion probabilities to {OUT_CSV}")


if __name__ == "__main__":
    main()
