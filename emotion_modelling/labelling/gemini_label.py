#!/usr/bin/env python3
import os, argparse, time, json, random, requests
import pandas as pd

EMOTIONS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
]

def load_prompt(p): return open(p, "r", encoding="utf-8").read()
def build_prompt(t, text): return t.replace("{REVIEW_TEXT}", text)

def clean_one_word(s: str) -> str:
    if not s: return ""
    first = next((ln for ln in str(s).splitlines() if ln.strip()), "")
    tok = first.strip().split()[0] if first else ""
    return tok.strip("`'\"().,:;!?[]{}").lower()

def is_valid(tok: str) -> bool: return tok in EMOTIONS

def rate_limit(last_ts: list, rpm: int):
    if rpm <= 0: return
    min_int = 60.0 / float(rpm)
    now = time.time()
    if last_ts:
        elapsed = now - last_ts[0]
        if elapsed < min_int: time.sleep(min_int - elapsed)
    last_ts[:] = [time.time()]

def call_gemini_with_retries(api_key: str, prompt: str, max_retries=6, rpm=12) -> str:
    # Recommended (good quality + free tier 10 RPM)
    url = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 10}
    }
    last_ts = []
    attempt = 0
    while True:
        attempt += 1
        rate_limit(last_ts, rpm)
        r = requests.post(url, json=payload, timeout=60)
        if r.status_code in (429, 503):
            retry_after = r.headers.get("Retry-After")
            sleep_s = float(retry_after) if retry_after else min(30.0, (2 ** attempt) + random.random())
            time.sleep(sleep_s)
            if attempt <= max_retries: continue
        if 500 <= r.status_code < 600 and attempt <= max_retries:
            time.sleep(min(30.0, (2 ** attempt) + random.random())); continue
        try:
            r.raise_for_status()
        except requests.HTTPError:
            raise
        data = r.json()
        # defensive parsing
        cand = data.get("candidates", [{}])[0]
        parts = cand.get("content", {}).get("parts", [{}])
        return parts[0].get("text", "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="./runs/sampled_reviews.csv")
    ap.add_argument("--prompt", default="./prompt/llms_labelling_prompt.txt")
    ap.add_argument("--out", default="./runs/gemini.csv")
    ap.add_argument("--log", default="./runs/gemini_errors.jsonl")
    ap.add_argument("--rpm", type=int, default=8)
    ap.add_argument("--max_retries", type=int, default=6)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key: raise SystemExit("GEMINI_API_KEY not set")

    df = pd.read_csv(args.in_csv)
    if "Content" not in df.columns: raise SystemExit("input must have column: Content")

    if args.start or args.limit:
        end = len(df) if args.limit == 0 else args.start + args.limit
        df = df.iloc[args.start:end].reset_index(drop=True)

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        if "Content" in prev.columns: done = set(prev["Content"].astype(str))

    tmpl = load_prompt(args.prompt)
    buf = []
    for i, row in df.iterrows():
        text = str(row["Content"])
        if text in done: continue
        p = build_prompt(tmpl, text)

        tok, raw = "", ""
        try:
            raw = call_gemini_with_retries(api_key, p, max_retries=args.max_retries, rpm=args.rpm)
            tok = clean_one_word(raw)
            if not is_valid(tok):
                raw = call_gemini_with_retries(api_key, p + "\nDo not abbreviate. Output exactly one full word from the list, nothing else.",
                                               max_retries=args.max_retries, rpm=args.rpm)
                tok = clean_one_word(raw)
            if not is_valid(tok):
                tok = ""
                with open(args.log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"i": int(i), "raw": str(raw)[:500]}) + "\n")
        except requests.HTTPError as e:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": int(i), "status": e.response.status_code, "text": e.response.text[:500]}) + "\n")
        except Exception as e:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": int(i), "error": str(e)}) + "\n")

        buf.append({"Content": text, "label_gemini": tok})

        if (i + 1) % 50 == 0:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            cur = pd.DataFrame(buf); buf = []
            if os.path.exists(args.out):
                prev = pd.read_csv(args.out)
                cur = pd.concat([prev, cur], ignore_index=True).drop_duplicates(subset=["Content"], keep="last")
            cur.to_csv(args.out, index=False)
            print(f"Gemini processed {i+1}/{len(df)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cur = pd.DataFrame(buf)
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        cur = pd.concat([prev, cur], ignore_index=True).drop_duplicates(subset=["Content"], keep="last")
    cur.to_csv(args.out, index=False)
    print(f"Saved {args.out}")

if __name__ == "__main__":
    try:
        from dotenv import load_dotenv; load_dotenv()
    except Exception: pass
    main()
