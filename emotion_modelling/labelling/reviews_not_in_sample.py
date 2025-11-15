# save as to_chat_jsonl.py
import pandas as pd, json, sys, os

inp = sys.argv[1] if len(sys.argv) > 1 else "runs/unseen_human_labelled_reviews.csv"
out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(inp)[0] + ".jsonl"

df = pd.read_csv(inp)

# keep only rows with non-empty labels
df = df.dropna(subset=["Content", "emotion"])
df["Content"] = df["Content"].astype(str).str.strip()
df["emotion"] = df["emotion"].astype(str).str.strip()
df = df[df["Content"] != ""]
df = df[df["emotion"] != ""]

with open(out, "w", encoding="utf-8") as f:
    for _, r in df.iterrows():
        ex = {
            "messages": [
                {"role": "system", "content": "You are an emotion labeler. Reply with exactly one emotion token."},
                {"role": "user", "content": r["Content"]},
                {"role": "assistant", "content": r["emotion"]}
            ]
        }
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print(f"✅ Wrote {len(df)} examples to {out}")
