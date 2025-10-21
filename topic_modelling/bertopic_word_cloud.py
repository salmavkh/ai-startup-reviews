# visualize_topic_wordclouds.py
import os
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# pip install wordcloud matplotlib pandas

# ===== CONFIG =====
TOPIC_DIR = "bertopic_by_cluster"   # folder with topics_cluster_*.csv
OUT_DIR = "wordclouds"
os.makedirs(OUT_DIR, exist_ok=True)

# Optional: define colors or font path if needed
WC_PARAMS = dict(
    width=800,
    height=400,
    background_color="white",
    collocations=False,
)

# ===== MAIN =====
def make_wordcloud(text, title, out_path):
    wc = WordCloud(**WC_PARAMS).generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    for file in os.listdir(TOPIC_DIR):
        if file.startswith("topics_cluster_") and file.endswith(".csv"):
            path = os.path.join(TOPIC_DIR, file)
            df = pd.read_csv(path)
            
            cluster_id = file.split("_")[-1].split(".")[0]
            all_words = " ".join(str(x) for x in df["top_words"].dropna())
            
            title = f"Cluster {cluster_id} — WordCloud"
            out_path = os.path.join(OUT_DIR, f"cluster_{cluster_id}_wordcloud.png")
            make_wordcloud(all_words, title, out_path)
            
            print(f"[OK] Saved {out_path}")

if __name__ == "__main__":
    main()
