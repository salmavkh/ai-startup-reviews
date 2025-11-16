#!/usr/bin/env python3
"""
Script C: ONE-WORD emotion label for each review.

Input CSV must have:
    review_pk, content, cluster

Output CSV:
    ./runs/open_emotions.csv
with columns:
    review_pk, cluster, emotion_label
"""

import os
import time
import json
import requests
import pandas as pd

# --- Load .env from ../../.env ---
from dotenv import load_dotenv
BASE_DIR = os.path.dirname(__file__)
ENV_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".env"))
load_dotenv(ENV_PATH)
# ---------------------------------

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise SystemExit("OPENAI_API_KEY not set (looked in ../../.env)")

IN_CSV   = "./sampled_reviews_100.csv"
OUT_CSV  = "./runs/open_emotions.csv"
LOG_PATH = "./runs/open_emotions_errors.jsonl"
SLEEP_MS = 1200  # ms delay between calls


def clean_label(text: str) -> str:
    """Convert model output into EXACTLY ONE lowercase word."""
    if not text:
        return ""

    # Take first non-empty line
    first = next((ln for ln in str(text).splitlines() if ln.strip()), "")

    # Take only the FIRST token → ensures one word only
    token = first.strip().split()[0]

    # Strip punctuation
    token = token.strip("`'\"().,:;!?[]{}").lower()

    return token


def call_openai_label(review_text: str) -> str:
    """Ask the model for exactly ONE emotion word."""
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}"}

    system_msg = (
        "You are an expert in emotion labelling for app reviews.\n"
        "Your task is to output EXACTLY ONE SINGLE WORD representing the primary emotion.\n\n"
        "Rules:\n"
        "- Output **exactly one emotion word**, e.g.:\n"
        "  joy, anger, fear, sadness, disgust, excitement, frustration, confusion, gratitude, optimism, etc.\n"
        "- The label MUST be ONE WORD ONLY (no spaces, no hyphens, no phrases).\n"
        "- Do NOT output explanations, sentences, multiple words, or punctuation.\n"
        "- If the review seems neutral, answer with: neutral\n"
        "- Your ENTIRE response must be ONLY that word."
    )

    user_msg = f"Review:\n\"{review_text}\""

    payload = {
        "model": "gpt-4.1-mini",
        "temperature": 0.0,
        "max_tokens": 5,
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

    return r.json()["choices"][0]["message"]["content"]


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
            raw = call_openai_label(text)
            lbl = clean_label(raw)
        except Exception as e:
            lbl = ""
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": int(i), "review_pk": pk, "error": str(e)}) + "\n")

        out_rows.append({
            "review_pk": pk,
            "cluster": cluster,
            "emotion_label": lbl,
        })

        if SLEEP_MS > 0:
            time.sleep(SLEEP_MS / 1000.0)
        if (i + 1) % 20 == 0:
            print(f"[open] processed {i+1}/{len(df)}")

    pd.DataFrame(out_rows).to_csv(OUT_CSV, index=False)
    print(f"Saved open emotion labels to {OUT_CSV}")


if __name__ == "__main__":
    main()
