"""
Tag reviews in your SQLite DB with emotions using the saved
TA4 DistilBERT model and store results in emotions_distilbert_ta4.

- Assumes you already trained & saved the model to:
    ./emotion_distilbert_dairai_ta4/finetuned_model_ta4
- Works on all reviews with non-empty content (no language filter).
- Skips reviews that already have an entry in emotions_distilbert_ta4.
"""

import sqlite3
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ---------------- CONFIG ----------------

DB_PATH = "../../db/reviews.sqlite"   # <- your DB
MODEL_DIR = "./emotion_distilbert_dairai_ta4/finetuned_model_ta4"
BATCH_SIZE = 64
MAX_LENGTH = 128
MIN_TEXT_CHARS = 10  # ignore super-short reviews


# ---------------- MODEL LOADING ----------------

def load_emotion_model(model_dir: str):
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    # id2label might have string keys like "0", "1"; normalize to int->str
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

    # fixed order for probabilities
    emotion_order = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    emotion_index = {lab: label2id[lab] for lab in emotion_order}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return tokenizer, model, id2label, emotion_order, emotion_index, device


# ---------------- DB SETUP ----------------

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS emotions_distilbert_ta4 (
    review_pk   INTEGER PRIMARY KEY,
    startup_id  INTEGER,
    cluster     INTEGER,
    platform_id INTEGER,
    top1_label  TEXT,
    top1_conf   REAL,
    top2_label  TEXT,
    top2_conf   REAL,
    p_sadness   REAL,
    p_joy       REAL,
    p_love      REAL,
    p_anger     REAL,
    p_fear      REAL,
    p_surprise  REAL,
    created_at  TEXT DEFAULT (datetime('now'))
);
"""


def ensure_table(conn: sqlite3.Connection):
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()


def fetch_reviews_to_tag(conn: sqlite3.Connection) -> List[Tuple]:
    """
    Fetch reviews that don't yet have emotion tags.
    Returns list of (review_pk, startup_id, platform_id, cluster, content).
    """
    where_clauses = [
        "r.content IS NOT NULL",
        "TRIM(r.content) <> ''",
        f"length(r.content) >= {MIN_TEXT_CHARS}",
        "e.review_pk IS NULL"  # only reviews not yet tagged
    ]
    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        r.review_pk,
        r.startup_id,
        r.platform_id,
        s.cluster,
        r.content
    FROM reviews r
    LEFT JOIN startups s ON r.startup_id = s.startup_id
    LEFT JOIN emotions_distilbert_ta4 e ON e.review_pk = r.review_pk
    WHERE {where_sql}
    ORDER BY r.review_pk;
    """
    cur = conn.execute(sql)
    rows = cur.fetchall()
    return rows


# ---------------- EMOTION TAGGING ----------------

def predict_batch(
    texts: List[str],
    tokenizer,
    model,
    device,
    id2label,
    emotion_order,
    emotion_index,
) -> List[dict]:
    """
    Run a batch of texts through the model and return per-review emotion info:
    - top1_label, top1_conf
    - top2_label, top2_conf
    - full probability vector mapped to emotion_order
    """
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

    results: List[dict] = []
    for prob_vec in probs:
        # top-1 and top-2
        top_indices = np.argsort(prob_vec)[::-1][:2]
        top1_id, top2_id = int(top_indices[0]), int(top_indices[1])
        top1_label = id2label[top1_id]
        top2_label = id2label[top2_id]
        top1_conf = float(prob_vec[top1_id])
        top2_conf = float(prob_vec[top2_id])

        # full probs in fixed order
        full_probs = {
            emo: float(prob_vec[idx])
            for emo, idx in emotion_index.items()
        }

        results.append({
            "top1_label": top1_label,
            "top1_conf": top1_conf,
            "top2_label": top2_label,
            "top2_conf": top2_conf,
            "full_probs": full_probs,
        })

    return results


def insert_emotion_rows(
    conn: sqlite3.Connection,
    rows_with_preds: List[Tuple],
):
    """
    Insert many rows into emotions_distilbert_ta4 using INSERT OR REPLACE.
    rows_with_preds: sequence of tuples matching the VALUES order below.
    """
    insert_sql = """
    INSERT OR REPLACE INTO emotions_distilbert_ta4 (
        review_pk,
        startup_id,
        cluster,
        platform_id,
        top1_label,
        top1_conf,
        top2_label,
        top2_conf,
        p_sadness,
        p_joy,
        p_love,
        p_anger,
        p_fear,
        p_surprise
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    conn.executemany(insert_sql, rows_with_preds)
    conn.commit()


# ---------------- MAIN PIPELINE ----------------

def main():
    db_path = Path(DB_PATH)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    print(f"Using DB: {db_path.resolve()}")
    print(f"Using model dir: {MODEL_DIR}")

    tokenizer, model, id2label, emotion_order, emotion_index, device = load_emotion_model(MODEL_DIR)

    conn = sqlite3.connect(db_path)
    try:
        ensure_table(conn)
        rows = fetch_reviews_to_tag(conn)
        if not rows:
            print("No reviews to tag (maybe everything is already tagged).")
            return

        print(f"Found {len(rows)} reviews to tag.")
        total = len(rows)
        batch_rows: List[Tuple] = []

        for start_idx in range(0, total, BATCH_SIZE):
            batch = rows[start_idx:start_idx + BATCH_SIZE]
            texts = [r[4] for r in batch]  # content
            preds = predict_batch(
                texts,
                tokenizer,
                model,
                device,
                id2label,
                emotion_order,
                emotion_index,
            )

            for (review_pk, startup_id, platform_id, cluster, _content), pred in zip(batch, preds):
                fp = pred["full_probs"]
                batch_rows.append((
                    review_pk,
                    startup_id,
                    cluster,
                    platform_id,
                    pred["top1_label"],
                    pred["top1_conf"],
                    pred["top2_label"],
                    pred["top2_conf"],
                    fp["sadness"],
                    fp["joy"],
                    fp["love"],
                    fp["anger"],
                    fp["fear"],
                    fp["surprise"],
                ))

            insert_emotion_rows(conn, batch_rows)
            batch_rows.clear()

            print(f"Tagged {min(start_idx + BATCH_SIZE, total)}/{total} reviews...")

        print("Done tagging all reviews.")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
