#!/usr/bin/env python3
"""
LLM labelling: 6-emotion distribution for sampled_6x20_text_only.csv

Input CSV:
    ./sampled_6x20_text_only.csv
        - review_pk
        - content

Output CSV:
    ./runs/llm_6x20_emotions.csv
        - review_pk
        - top1_label
        - top1_conf
        - top2_label
        - top2_conf
        - p_sadness
        - p_joy
        - p_love
        - p_anger
        - p_fear
        - p_surprise
"""

import os
import time
import json
import requests
import pandas as pd
from dotenv import load_dotenv

# --- Load .env from ../../.env ---
BASE_DIR = os.path.dirname(__file__)
ENV_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", ".env"))
load_dotenv(ENV_PATH)
# ---------------------------------

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise SystemExit("OPENAI_API_KEY not set (looked in ../../.env)")

IN_CSV   = "./sampled_6x20_text_only.csv"
OUT_CSV  = "./runs/llm_6x20_emotions.csv"
LOG_PATH = "./runs/llm_6x20_errors.jsonl"
SLEEP_MS = 1200  # delay between calls in ms

EMOTION_KEYS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def parse_json_response(text: str) -> dict:
    """
    Parse the model's JSON response safely, stripping ```json fences if present.
    """
    if not text:
        raise ValueError("Empty response from model")

    s = text.strip()
    if s.startswith("```"):
        parts = s.split("```")
        # parts like: ["", "json\n{...}", ""]
        if len(parts) >= 2:
            s = parts[1]
        s = s.lstrip()
        if s.lower().startswith("json"):
            s = s.split("\n", 1)[1] if "\n" in s else ""
    return json.loads(s)


def normalize_distribution(dist: dict) -> dict:
    """
    Ensure all 6 emotions are present and normalized to sum to 1.
    Missing emotions are treated as 0.
    """
    vals = []
    for k in EMOTION_KEYS:
        v = float(dist.get(k, 0.0))
        if v < 0:
            v = 0.0
        vals.append(v)

    total = sum(vals)
    if total <= 0:
        # fallback: uniform distribution
        vals = [1.0 / len(EMOTION_KEYS)] * len(EMOTION_KEYS)
        total = 1.0

    norm = [v / total for v in vals]
    return dict(zip(EMOTION_KEYS, norm))


def call_openai_distribution(review_text: str) -> dict:
    """
    Ask the model for a probability distribution over 6 emotions.

    Returns a dict:
        {
            "sadness": float,
            "joy": float,
            "love": float,
            "anger": float,
            "fear": float,
            "surprise": float
        }
    """
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    system_msg = (
        "You are an expert in emotion labelling for app reviews.\n"
        "For each review, produce a probability distribution over EXACTLY these six emotions:\n"
        "sadness, joy, love, anger, fear, surprise.\n\n"
        "Instructions:\n"
        "- Output a single JSON object with EXACTLY these six keys:\n"
        '  {\"sadness\": ..., \"joy\": ..., \"love\": ..., \"anger\": ..., \"fear\": ..., \"surprise\": ...}\n'
        "- Each value must be a number between 0 and 1.\n"
        "- The values must sum to 1 (up to small rounding error).\n"
        "- Do not include any other keys, comments, explanations, or text.\n"
        "- If the review is emotionally mixed or neutral, reflect that in the distribution.\n"
        "Your entire response must be just that JSON object."
    )

    user_msg = f"Review:\n\"{review_text}\""

    payload = {
        "model": "gpt-4.1-mini",
        "temperature": 0.0,
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }

    r = requests.post(url, json=payload, headers=headers, timeout=60)
    if r.status_code == 429:
        retry_after = float(r.headers.get("Retry-After", "1"))
        time.sleep(max(1.0, retry_after))
        r = requests.post(url, json=payload, headers=headers, timeout=60)

    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    raw_dist = parse_json_response(content)
    return normalize_distribution(raw_dist)


def top_labels_from_dist(dist: dict):
    """
    Given a normalized dist over EMOTION_KEYS, return:
    (top1_label, top1_conf, top2_label, top2_conf)
    """
    items = [(k, float(dist.get(k, 0.0))) for k in EMOTION_KEYS]
    items.sort(key=lambda x: x[1], reverse=True)
    top1_label, top1_conf = items[0]
    top2_label, top2_conf = items[1]
    return top1_label, top1_conf, top2_label, top2_conf


def main():
    df = pd.read_csv(IN_CSV)
    required_cols = {"review_pk", "content"}
    if not required_cols.issubset(df.columns):
        raise SystemExit(f"Input CSV must have columns: {required_cols}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    out_rows = []

    for i, row in df.iterrows():
        pk = row["review_pk"]
        text = str(row["content"])

        try:
            dist = call_openai_distribution(text)
            top1_label, top1_conf, top2_label, top2_conf = top_labels_from_dist(dist)
        except Exception as e:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "i": int(i),
                    "review_pk": int(pk),
                    "error": str(e),
                }) + "\n")

            dist = {k: float("nan") for k in EMOTION_KEYS}
            top1_label = ""
            top1_conf = float("nan")
            top2_label = ""
            top2_conf = float("nan")

        out_rows.append({
            "review_pk": pk,
            "top1_label": top1_label,
            "top1_conf": top1_conf,
            "top2_label": top2_label,
            "top2_conf": top2_conf,
            "p_sadness": dist["sadness"],
            "p_joy": dist["joy"],
            "p_love": dist["love"],
            "p_anger": dist["anger"],
            "p_fear": dist["fear"],
            "p_surprise": dist["surprise"],
        })

        if SLEEP_MS > 0:
            time.sleep(SLEEP_MS / 1000.0)
        if (i + 1) % 20 == 0:
            print(f"[llm] processed {i+1}/{len(df)}")

    pd.DataFrame(out_rows).to_csv(OUT_CSV, index=False)
    print(f"Saved LLM emotion distributions to {OUT_CSV}")


if __name__ == "__main__":
    main()
