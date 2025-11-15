# save as csv_to_chat_jsonl.py
import pandas as pd, json, os, sys

# --- settings ---
inp = sys.argv[1] if len(sys.argv) > 1 else "runs/sampled_reviews_with_labels.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "runs/sampled_reviews_with_labels.jsonl"

# (optional) enforce your ontology to catch typos
ALLOWED = {
    "admiration","amusement","anger","annoyance","approval","caring","confusion","curiosity",
    "desire","disappointment","disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","joy","love","nervousness","optimism","pride","realization","relief",
    "sadness","surprise","neutral","grief","remorse"
}

df = pd.read_csv(inp, usecols=["Content","emotion"])
df["Content"] = df["Content"].astype(str).str.strip()
df["emotion"] = df["emotion"].astype(str).str.strip()

# drop blanks / NaNs
df = df.dropna(subset=["Content","emotion"])
df = df[(df["Content"] != "") & (df["emotion"] != "")]

# (optional) filter to allowed labels only
df = df[df["emotion"].isin(ALLOWED)]

# de-dup (keep first occurrence)
df = df.drop_duplicates(subset=["Content"], keep="first")

os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for _, r in df.iterrows():
        ex = {
            "messages": [
                {"role": "system", "content": "You are an emotion labeler. Reply with exactly one emotion."},
                {"role": "user", "content": r["Content"]},
                {"role": "assistant", "content": r["emotion"]}
            ]
        }
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print(f"✅ Wrote {len(df)} validation examples to {out}")
print("Per-emotion counts:")
print(df["emotion"].value_counts().to_string())
