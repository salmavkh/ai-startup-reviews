#!/usr/bin/env python3
"""
LDA topic modeling per *cluster* for AI-startup reviews (SQLite).

- Robust to language and length filters (defaults include *all* languages)
- Clear logging (so you can see why a cluster might be skipped)
- Saves per-cluster topics and a cross-cluster comparison

Outputs
-------
out_dir/
  topics_cluster_<C>.csv         # topic -> keywords
  lda_cluster_<C>.gensim         # gensim LDA model
  dictionary_cluster_<C>.dict    # gensim Dictionary
  doc_topics_cluster_<C>.csv     # (optional) first N doc-topic dists
  cluster_signatures.csv         # pooled top words per cluster
  cluster_jaccard.csv            # Jaccard similarity across clusters
  summary.md                     # human-readable overview

Examples
--------
python lda_per_cluster.py
python lda_per_cluster.py --clusters 1 2 3 --n-topics 12 --ngrams
python lda_per_cluster.py --lang en --min-len 20
"""
import argparse, os, re, sqlite3, json, warnings
from typing import List, Tuple, Dict, Optional
import pandas as pd

from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel

# -------------------- Preprocessing --------------------
try:
    import spacy
    _SPACY = True
except Exception:
    _SPACY = False

from nltk.corpus import stopwords as _nltk_sw
from nltk import download as nltk_download
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        _ = _nltk_sw.words("english")
    except LookupError:
        nltk_download("stopwords")

STOPWORDS = set(_nltk_sw.words("english"))
# App-review boilerplate to de-noise topics a bit
STOPWORDS |= {
    "app","apps","ai","ai-powered","update","version","issue","problem",
    "please","thanks","thank","great","good","bad","use","using","used",
    "get","got","make","made","one","two","really","etc","would","could",
    "might","still","cant","cannot","didnt","doesnt","dont","im","ive",
    "youre","theyre","also","like"
}
TOKEN_RE = re.compile(r"[a-z']+")

def spacy_pipe():
    if not _SPACY:
        return None
    try:
        return spacy.load("en_core_web_sm", disable=["ner","parser","textcat"])
    except Exception:
        return None

def tokenize(text: str) -> List[str]:
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if len(t) > 2 and t not in STOPWORDS and not t.isnumeric()]

def lemmatize_docs(docs: List[List[str]]) -> List[List[str]]:
    nlp = spacy_pipe()
    if nlp is None:
        return docs
    out = []
    for doc in nlp.pipe([" ".join(d) for d in docs], batch_size=1000):
        lemmas = []
        for tok in doc:
            if tok.is_space or tok.is_punct or tok.like_num:
                continue
            w = tok.lemma_.lower()
            if w and len(w) > 2 and w not in STOPWORDS and "'" not in w:
                lemmas.append(w)
        out.append(lemmas)
    return out

def build_ngrams(docs: List[List[str]], min_count=10, threshold=10.0) -> List[List[str]]:
    from gensim.models.phrases import Phrases, Phraser
    bigram = Phrases(docs, min_count=min_count, threshold=threshold)
    trigram = Phrases(bigram[docs], min_count=max(3, min_count//2), threshold=threshold)
    return [Phraser(trigram)[Phraser(bigram)[d]] for d in docs]

# -------------------- Data Access --------------------
def get_clusters(conn: sqlite3.Connection,
                 only: Optional[List[int]] = None) -> List[int]:
    if only:
        return sorted(list(set(int(x) for x in only)))
    df = pd.read_sql_query(
        "SELECT DISTINCT cluster FROM startups WHERE cluster IS NOT NULL ORDER BY cluster",
        conn
    )
    return df["cluster"].astype(int).tolist()

def cluster_counts(conn: sqlite3.Connection, cluster: int, lang: Optional[str], min_len: int) -> int:
    sql = """
    SELECT COUNT(*) AS n
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster = ?
      AND r.content IS NOT NULL AND trim(r.content) <> ''
      AND length(r.content) >= ?
      AND (? IS NULL OR lower(coalesce(r.language,'')) LIKE lower(?) )
    """
    # If lang is None → include all; else treat as prefix (e.g., 'en%')
    lang_like = (f"{lang}%" if lang else None)
    return int(pd.read_sql_query(sql, conn, params=[cluster, min_len, lang, lang_like]).iloc[0]["n"])

def load_reviews_for_cluster(conn: sqlite3.Connection,
                             cluster: int,
                             lang: Optional[str],
                             min_len: int) -> pd.DataFrame:
    sql = """
    SELECT r.review_pk, r.startup_id, r.platform_id, r.review_date, r.content
    FROM reviews r
    JOIN startups s ON s.startup_id = r.startup_id
    WHERE s.cluster = ?
      AND r.content IS NOT NULL AND trim(r.content) <> ''
      AND length(r.content) >= ?
      AND (? IS NULL OR lower(coalesce(r.language,'')) LIKE lower(?) )
    ORDER BY r.review_date
    """
    lang_like = (f"{lang}%" if lang else None)
    return pd.read_sql_query(sql, conn, params=[cluster, min_len, lang, lang_like])

# -------------------- LDA Helpers --------------------
def prepare_corpus(texts: List[str], min_df: int, max_df: float, use_ngrams: bool):
    docs = [tokenize(t) for t in texts]
    docs = lemmatize_docs(docs)
    if use_ngrams:
        docs = build_ngrams(docs)
    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=min_df, no_above=max_df)
    corpus = [dictionary.doc2bow(d) for d in docs]
    return dictionary, corpus, docs

def fit_lda(dictionary, corpus, n_topics, passes, alpha, eta, seed):
    return models.LdaModel(
        corpus=corpus, id2word=dictionary, num_topics=n_topics,
        random_state=seed, chunksize=2000, passes=passes,
        alpha=alpha, eta=eta, minimum_probability=0.0
    )

def topics_df(lda: models.LdaModel, topn: int) -> pd.DataFrame:
    rows = []
    for k in range(lda.num_topics):
        words = lda.show_topic(k, topn=topn)
        rows.append({"topic": k, "keywords": ", ".join([w for w,_ in words])})
    return pd.DataFrame(rows)

def coherence(lda, texts_tokens, dictionary, metric="c_v") -> float:
    return CoherenceModel(model=lda, texts=texts_tokens, dictionary=dictionary, coherence=metric).get_coherence()

# -------------------- Comparison --------------------
def cluster_signature_from_topics(topics: pd.DataFrame, take_each: int = 8) -> List[str]:
    seen, sig = set(), []
    for row in topics["keywords"]:
        for w in [x.strip() for x in row.split(",")][:take_each]:
            if w not in seen:
                seen.add(w)
                sig.append(w)
    return sig

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))

# -------------------- Main --------------------
def main():
    ap = argparse.ArgumentParser(description="LDA per cluster + cross-cluster comparison")
    ap.add_argument("--db", default="../db/reviews.sqlite",
                    help="Path to SQLite DB (default: ../db/reviews.sqlite)")
    ap.add_argument("--clusters", nargs="*", type=int, help="Optional list of clusters to run")
    ap.add_argument("--lang", default=None,
                    help="Language prefix (e.g., en). Default=None (include ALL languages).")
    ap.add_argument("--min-len", type=int, default=5,
                    help="Min review length in characters (default: 5)")
    ap.add_argument("--n-topics", type=int, default=10)
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--alpha", default="auto")
    ap.add_argument("--eta", default="auto")
    ap.add_argument("--min-df", type=int, default=5, help="Drop tokens in <min_df documents")
    ap.add_argument("--max-df", type=float, default=0.5, help="Drop tokens in >max_df fraction of docs")
    ap.add_argument("--ngrams", action="store_true", help="Create bigrams/trigrams")
    ap.add_argument("--topn", type=int, default=12)
    ap.add_argument("--coherence", choices=["c_v","u_mass","c_uci","c_npmi"], default="c_v")
    ap.add_argument("--save-doc-topics", type=int, default=0,
                    help="Save first N doc topic distributions per cluster")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="lda_by_cluster")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)

    clusters = get_clusters(conn, args.clusters)
    if not clusters:
        print("[WARN] No clusters found.")
        return

    print(f"[INFO] Running clusters: {clusters}")
    summaries: Dict[int, Dict] = {}

    for c in clusters:
        # Show counts BEFORE deciding to skip
        n = cluster_counts(conn, c, args.lang, args.min_len)
        print(f"[INFO] Cluster {c}: {n} reviews pass filters "
              f"(lang={'ANY' if args.lang is None else args.lang}, min_len={args.min_len})")

        if n == 0:
            print(f"[WARN] Cluster {c}: no reviews after filters, skipping.")
            continue

        df = load_reviews_for_cluster(conn, c, lang=args.lang, min_len=args.min_len)
        texts = df["content"].tolist()

        dictionary, corpus, docs = prepare_corpus(
            texts, min_df=args.min_df, max_df=args.max_df, use_ngrams=args.ngrams
        )

        if sum(map(len, corpus)) == 0:
            print(f"[WARN] Cluster {c}: empty corpus after vocab filtering, skipping.")
            continue

        lda = fit_lda(dictionary, corpus, args.n_topics, args.passes, args.alpha, args.eta, args.seed)
        coh = coherence(lda, docs, dictionary, metric=args.coherence)
        tdf = topics_df(lda, args.topn)

        # Persist
        label = f"cluster_{c}"
        tdf.to_csv(os.path.join(args.out_dir, f"topics_{label}.csv"), index=False)
        lda.save(os.path.join(args.out_dir, f"lda_{label}.gensim"))
        dictionary.save(os.path.join(args.out_dir, f"dictionary_{label}.dict"))

        if args.save_doc_topics > 0:
            nsave = min(args.save_doc_topics, len(corpus))
            rows = []
            for i in range(nsave):
                dist = sorted(lda.get_document_topics(corpus[i], minimum_probability=0.0), key=lambda x: -x[1])
                rows.append({
                    "review_pk": int(df.iloc[i]["review_pk"]),
                    "top_topic": int(dist[0][0]),
                    "top_prob": float(dist[0][1]),
                    "topic_dist_json": json.dumps({int(k): float(p) for k,p in dist})
                })
            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f"doc_topics_{label}.csv"), index=False)

        signature = cluster_signature_from_topics(tdf, take_each=8)
        summaries[c] = {
            "n_reviews": int(n),
            "coherence": float(coh),
            "signature": signature,
            "topics_csv": f"topics_{label}.csv",
        }
        print(f"[INFO] Cluster {c}: coherence({args.coherence})={coh:.3f}, "
              f"signature terms={len(signature)}")

    # Cross-cluster comparison
    if not summaries:
        print("[WARN] Nothing to summarize.")
        return

    sig_rows = []
    for c, s in sorted(summaries.items()):
        sig_rows.append({
            "cluster": c,
            "n_reviews": s["n_reviews"],
            "coherence": s["coherence"],
            "signature_keywords": ", ".join(s["signature"])
        })
    pd.DataFrame(sig_rows).to_csv(os.path.join(args.out_dir, "cluster_signatures.csv"), index=False)

    cs = sorted(summaries.keys())
    mat = []
    for ci in cs:
        Ai = set(summaries[ci]["signature"])
        row = []
        for cj in cs:
            Aj = set(summaries[cj]["signature"])
            row.append(jaccard(Ai, Aj))
        mat.append(row)
    jacc = pd.DataFrame(mat, index=[f"C{c}" for c in cs], columns=[f"C{c}" for c in cs])
    jacc.to_csv(os.path.join(args.out_dir, "cluster_jaccard.csv"))

    # human-readable summary
    lines = ["# LDA per Cluster — Summary\n"]
    for c in cs:
        s = summaries[c]
        lines.append(
            f"## Cluster {c}\n"
            f"- Reviews (after filters): **{s['n_reviews']}**\n"
            f"- Coherence ({args.coherence}): **{s['coherence']:.3f}**\n"
            f"- Topics file: `{s['topics_csv']}`\n"
            f"- Signature (pooled): {', '.join(s['signature'][:40])}"
            f"{' ...' if len(s['signature'])>40 else ''}\n"
        )
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))

    print(f"[DONE] Wrote outputs to: {args.out_dir}")

if __name__ == "__main__":
    main()
