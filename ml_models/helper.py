# helper.py
import sqlite3
from pathlib import Path
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight
import joblib

RANDOM_STATE = 42

# ---------- Data loading / labeling ----------
def load_reviews(db_path: str, language: Optional[str] = None,
                 min_text_chars: int = 10, min_reviews_per_startup: int = 11) -> pd.DataFrame:
    """
    Load reviews from SQLite and map rating -> {negative, neutral, positive}.
    Filters:
      - drops rows without text or normalized rating
      - drops startups with <=10 reviews (min_reviews_per_startup=11 keeps >10)
      - optional language filter (language='en')
      - optional min_text_chars
    """
    conn = sqlite3.connect(db_path); conn.row_factory = sqlite3.Row
    where = ["content IS NOT NULL", "TRIM(content) <> ''"]
    params = {}
    if language:
        where.append("language = :lang")
        params["lang"] = language
    sql = f"""
    SELECT review_pk, startup_id, platform_id, content,
           CASE
             WHEN rating_scale_max=5 AND rating_original IS NOT NULL THEN CAST(ROUND(rating_original) AS INT)
             WHEN rating_norm01 IS NOT NULL THEN CAST(ROUND(1 + 4.0 * rating_norm01) AS INT)
             ELSE NULL
           END AS rating_15
    FROM reviews
    WHERE {' AND '.join(where)};
    """
    df = pd.read_sql_query(sql, conn, params=params); conn.close()

    df = df.dropna(subset=["rating_15"])
    df["rating_15"] = df["rating_15"].astype(int).clip(1, 5)

    if min_text_chars and min_text_chars > 0:
        df = df[df["content"].str.len().fillna(0) >= min_text_chars]

    def to_label(r):
        if r in (1, 2): return "negative"
        if r == 3:      return "neutral"
        return "positive"  # 4–5

    df["label"] = df["rating_15"].apply(to_label)

    # keep startups with >10 reviews
    keep_ids = df["startup_id"].value_counts()
    keep_ids = keep_ids[keep_ids > 10].index
    df = df[df["startup_id"].isin(keep_ids)].reset_index(drop=True)
    return df


# ---------- Split (80/20 per startup) ----------
def split_per_startup(df: pd.DataFrame, test_frac: float = 0.20,
                      seed: int = RANDOM_STATE) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for _, g in df.groupby("startup_id", sort=False):
        idx = rng.permutation(g.index.values)
        cut = int((1 - test_frac) * len(g))
        train_parts.append(g.loc[idx[:cut]])
        test_parts.append(g.loc[idx[cut:]])
    train_df = pd.concat(train_parts).sort_index()
    test_df = pd.concat(test_parts).sort_index()
    return train_df, test_df


# ---------- Vectorizer ----------
def build_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.995, max_features=None) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range, min_df=min_df, max_df=max_df,
        max_features=max_features, strip_accents="unicode", lowercase=True
    )


# ---------- Weights for imbalance ----------
def compute_sample_weights_int(y_int: np.ndarray, classes: np.ndarray) -> np.ndarray:
    cls_w = compute_class_weight(class_weight="balanced", classes=classes, y=y_int)
    wmap: Dict[int, float] = {c: w for c, w in zip(classes, cls_w)}
    return np.vectorize(wmap.get)(y_int).astype(float)


# ---------- Simple stats ----------
def label_stats(tag: str, y: pd.Series) -> None:
    counts = y.value_counts().to_dict()
    total = int(y.shape[0])
    pretty = ", ".join(f"{k}: {v} ({v/total:.1%})" for k, v in sorted(counts.items()))
    print(f"[{tag}] n={total} | {pretty}")


# ---------- Save / load ----------
def save_bundle(path: str, vectorizer, label_encoder, model) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "label_encoder": label_encoder, "model": model}, p)
    print(f"Saved → {p.resolve()}")

def load_bundle(path: str):
    return joblib.load(path)

# load reviews per cluster 
def load_reviews_with_cluster(db_path: str, language: Optional[str] = None,
                              min_text_chars: int = 10, min_reviews_per_startup: int = 11) -> pd.DataFrame:
    """
    Load reviews from SQLite and include the startup 'cluster' column.
    Behavior matches load_reviews(), with the same filters, then merges cluster.
    """
    conn = sqlite3.connect(db_path); conn.row_factory = sqlite3.Row

    where = ["content IS NOT NULL", "TRIM(content) <> ''"]
    params: Dict[str, object] = {}
    if language:
        where.append("language = :lang")
        params["lang"] = language

    sql = f"""
    SELECT review_pk, startup_id, platform_id, content,
           CASE
             WHEN rating_scale_max=5 AND rating_original IS NOT NULL THEN CAST(ROUND(rating_original) AS INT)
             WHEN rating_norm01 IS NOT NULL THEN CAST(ROUND(1 + 4.0 * rating_norm01) AS INT)
             ELSE NULL
           END AS rating_15
    FROM reviews
    WHERE {' AND '.join(where)};
    """

    df = pd.read_sql_query(sql, conn, params=params)

    # Bring in cluster
    sdf = pd.read_sql_query("SELECT startup_id, cluster FROM startups;", conn)
    conn.close()
    df = df.merge(sdf, on="startup_id", how="left")

    # Standard cleaning/filters like load_reviews()
    df = df.dropna(subset=["rating_15"])
    df["rating_15"] = df["rating_15"].astype(int).clip(1, 5)

    if min_text_chars and min_text_chars > 0:
        df = df[df["content"].str.len().fillna(0) >= min_text_chars]

    def to_label(r: int) -> str:
        if r in (1, 2): return "negative"
        if r == 3:      return "neutral"
        return "positive"  # 4–5

    df["label"] = df["rating_15"].apply(to_label)

    # keep startups with >10 reviews (same behavior)
    keep_ids = df["startup_id"].value_counts()
    keep_ids = keep_ids[keep_ids > 10].index
    df = df[df["startup_id"].isin(keep_ids)].reset_index(drop=True)

    return df
