# Colab-ready: DistilBERT multi-output regression (28 emotions) from your SQLite DB
# - Reads ../../db/reviews.sqlite (in Colab: put it at /content/reviews.sqlite or mount Drive)
# - Filters low_confidence = 0
# - Uses ALL 28 emotions (no top-k)
# - Trains DistilBERT with 28 regression outputs
# - Prints MAE / MSE / R^2 (macro + per-emotion)
# - Saves model + tokenizer after training

# =========================
# 0) Install deps (Colab)
# =========================
# !pip -q install transformers datasets accelerate scikit-learn pandas numpy

import os
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
)

# =========================
# 1) Config
# =========================
# Put your sqlite here. Options:
# - Upload into /content and set DB_PATH="/content/reviews.sqlite"
# - Or mount Google Drive and point to it:
#   from google.colab import drive; drive.mount('/content/drive')
#   DB_PATH="/content/drive/MyDrive/.../reviews.sqlite"

DB_PATH = "/content/reviews.sqlite"
TAXONOMY = "emotweet-28"

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "/content/distilbert_emotweet28_reg"

SEED = 42
TEST_SIZE = 0.2
MAX_LENGTH = 256          # 256 is a good speed/quality tradeoff; try 128 if slow
BATCH_SIZE = 16           # try 32 on A100/T4 if you can
LR = 2e-5
EPOCHS = 2                # start small; increase to 3-5 later
WEIGHT_DECAY = 0.01

set_seed(SEED)

# =========================
# 2) Load from SQLite
# =========================
db_path = Path(DB_PATH)
if not db_path.exists():
    raise FileNotFoundError(
        f"DB not found at {DB_PATH}. Upload it to /content, or mount Drive and set DB_PATH."
    )

conn = sqlite3.connect(str(db_path))

# emotions list (fixed column order)
emotions = pd.read_sql_query(
    """
    SELECT DISTINCT emotion
    FROM review_emotion_applicability
    WHERE taxonomy = ?
    ORDER BY emotion;
    """,
    conn,
    params=(TAXONOMY,),
)["emotion"].tolist()

if not emotions:
    raise ValueError(f"No emotions found for taxonomy={TAXONOMY}")

df = pd.read_sql_query(
    """
    SELECT
      r.review_pk,
      r.content AS content,
      rea.emotion,
      rea.intensity
    FROM reviews r
    JOIN review_emotion_applicability rea
      ON rea.review_pk = r.review_pk
    JOIN review_vad_dominant_polarity vdp
      ON vdp.review_pk = r.review_pk
    WHERE rea.taxonomy = ?
      AND vdp.low_confidence = 0
      AND r.content IS NOT NULL
      AND TRIM(r.content) <> '';
    """,
    conn,
    params=(TAXONOMY,),
)

conn.close()

if df.empty:
    raise ValueError("No rows returned after filtering low_confidence=0 and non-empty content.")

# Pivot to (review_pk x 28) targets
y_wide = (
    df.pivot_table(index="review_pk", columns="emotion", values="intensity", aggfunc="max")
      .reindex(columns=emotions)
      .fillna(0.0)
      .astype(np.float32)
)

# One text per review
x_text = (
    df.drop_duplicates("review_pk")
      .set_index("review_pk")["content"]
)

# Align
common_idx = x_text.index.intersection(y_wide.index)
x_text = x_text.loc[common_idx]
y_wide = y_wide.loc[common_idx]

print("Loaded reviews:", len(x_text))
print("Num emotions:", len(emotions))

# Build a single dataframe for datasets
data = pd.DataFrame({
    "text": x_text.values,
})
# store labels as list[float] per row
data["labels"] = list(y_wide.values)

# =========================
# 3) Train/test split
# =========================
# Simple random split
rng = np.random.default_rng(SEED)
idx = np.arange(len(data))
rng.shuffle(idx)
split = int(len(idx) * (1 - TEST_SIZE))
train_idx, test_idx = idx[:split], idx[split:]

train_df = data.iloc[train_idx].reset_index(drop=True)
test_df  = data.iloc[test_idx].reset_index(drop=True)

train_ds = Dataset.from_pandas(train_df)
test_ds  = Dataset.from_pandas(test_df)

# =========================
# 4) Tokenize
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
test_ds  = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# =========================
# 5) Model (28-d regression head)
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(emotions),
    problem_type="regression",  # makes it use MSELoss for float labels
)

# =========================
# 6) Metrics
# =========================
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    # preds: (N, 28), labels: (N, 28)
    preds = np.asarray(preds, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)

    mae_macro = mean_absolute_error(labels, preds, multioutput="uniform_average")
    mse_macro = mean_squared_error(labels, preds, multioutput="uniform_average")
    r2_macro  = r2_score(labels, preds, multioutput="uniform_average")

    return {
        "mae_macro": float(mae_macro),
        "mse_macro": float(mse_macro),
        "r2_macro": float(r2_macro),
    }

# =========================
# 7) Training args
# =========================
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,

    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="r2_macro",
    greater_is_better=True,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    learning_rate=LR,
    num_train_epochs=EPOCHS,
    weight_decay=WEIGHT_DECAY,

    fp16=torch.cuda.is_available(),  # mixed precision on GPU
    logging_steps=50,
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# =========================
# 8) Train
# =========================
trainer.train()

# =========================
# 9) Final eval + per-emotion metrics
# =========================
eval_out = trainer.predict(test_ds)
preds = np.asarray(eval_out.predictions, dtype=np.float32)
labels = np.asarray(eval_out.label_ids, dtype=np.float32)

print("\n=== Overall (macro over emotions) ===")
print("MAE:", mean_absolute_error(labels, preds, multioutput="uniform_average"))
print("MSE:", mean_squared_error(labels, preds, multioutput="uniform_average"))
print("R^2:", r2_score(labels, preds, multioutput="uniform_average"))

rows = []
for j, emo in enumerate(emotions):
    yt = labels[:, j]
    yp = preds[:, j]
    rows.append({
        "emotion": emo,
        "mae": mean_absolute_error(yt, yp),
        "mse": mean_squared_error(yt, yp),
        "r2": r2_score(yt, yp),
        "true_mean": float(np.mean(yt)),
        "pred_mean": float(np.mean(yp)),
        "true_nonzero_pct": float(np.mean(yt > 0) * 100.0),
    })

per_df = pd.DataFrame(rows).sort_values("r2", ascending=False)
print("\n=== Per-emotion metrics (sorted by R^2 desc) ===")
print(per_df.to_string(index=False))

# =========================
# 10) Save model + tokenizer
# =========================
final_dir = os.path.join(OUTPUT_DIR, "final")
os.makedirs(final_dir, exist_ok=True)

trainer.model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)

print("\nSaved model to:", final_dir)

# # Optional: zip for download
# !zip -qr /content/distilbert_emotweet28_reg.zip {final_dir}
# print("Zipped to: /content/distilbert_emotweet28_reg.zip")
