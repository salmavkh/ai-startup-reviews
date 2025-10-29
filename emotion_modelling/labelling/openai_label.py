#!/usr/bin/env python3
import os, argparse, time, json, requests
import pandas as pd

EMOTIONS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]

def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f: return f.read()

def build_prompt(tmpl: str, text: str) -> str:
    return tmpl.replace("{REVIEW_TEXT}", text)

def clean_one_word(s: str) -> str:
    if not s: return ""
    first = next((ln for ln in str(s).splitlines() if ln.strip()), "")
    tok = first.strip().split()[0] if first else ""
    return tok.strip("`'\"().,:;!?[]{}").lower()

def is_valid(tok: str) -> bool:
    return tok in EMOTIONS

def call_openai(api_key: str, prompt: str) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": "gpt-4o-mini",   # adjust if needed
        "temperature": 0.0,
        "max_tokens": 5,
        "messages": [
            {"role":"system","content":"Answer with exactly one label from the list, nothing else."},
            {"role":"user","content":prompt}
        ]
    }
    r = requests.post(url, json=payload, headers=headers, timeout=60)
    if r.status_code == 429:
        # Honor Retry-After if present
        retry_after = float(r.headers.get("Retry-After", "1"))
        time.sleep(max(1.0, retry_after))
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="./runs/sampled_reviews.csv")
    ap.add_argument("--prompt", default="./prompt/llms_labelling_prompt.txt")
    ap.add_argument("--out", default="./runs/openai.csv")
    ap.add_argument("--log", default="./runs/openai_errors.jsonl")
    ap.add_argument("--sleep_ms", type=int, default=1200, help="extra delay between calls (ms)")
    args = ap.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key: raise SystemExit("OPENAI_API_KEY not set")

    df = pd.read_csv(args.in_csv)
    if "Content" not in df.columns: raise SystemExit("input must have column: Content")

    tmpl = load_prompt(args.prompt)
    out = []

    for i, row in df.iterrows():
        text = str(row["Content"])
        p = build_prompt(tmpl, text)

        # 1st try
        try:
            raw = call_openai(api_key, p)
            tok = clean_one_word(raw)
            if not is_valid(tok):
                # retry once with blunt reminder
                raw = call_openai(api_key, p + "\nRemember: Output exactly one word from the list, nothing else.")
                tok = clean_one_word(raw)
            if not is_valid(tok):
                tok = ""
                with open(args.log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"i": int(i), "raw": str(raw)[:400]}) + "\n")
        except requests.HTTPError as e:
            tok = ""
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": int(i), "error": f"HTTP {e.response.status_code}"}) + "\n")
        except Exception as e:
            tok = ""
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": int(i), "error": str(e)}) + "\n")

        out.append({"Content": text, "label_openai": tok})
        if args.sleep_ms > 0: time.sleep(args.sleep_ms / 1000.0)
        if (i + 1) % 50 == 0: print(f"OpenAI processed {i+1}/{len(df)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(out).to_csv(args.out, index=False)
    print(f"Saved {args.out}")

if __name__ == "__main__":
    try:
        from dotenv import load_dotenv; load_dotenv()
    except Exception: pass
    main()
