"""
Fine-tune DistilBERT on dair-ai/emotion (single-label emotion classification)
and save the model + tokenizer in Hugging Face format.

- Model: distilbert-base-uncased
- Dataset: dair-ai/emotion
- Task: 6-way emotion classification (anger, fear, joy, love, sadness, surprise)
- Metrics: accuracy, macro-F1 (like the paper)
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
from datasets import load_dataset

import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

# =========================
# CONFIG
# =========================

@dataclass
class Config:
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "dair-ai/emotion"
    max_length: int = 128
    output_dir: str = "./emotion_distilbert_dairai"
    num_epochs: int = 4              # a bit more than 3, with early stopping
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42


CFG = Config()
os.makedirs(CFG.output_dir, exist_ok=True)


# =========================
# DATASET & LABELS
# =========================

def load_emotion_dataset():
    dataset = load_dataset(CFG.dataset_name)
    return dataset


def get_label_mappings(dataset):
    label_names = dataset["train"].features["label"].names
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in id2label.items()}
    return id2label, label2id


# =========================
# TOKENIZATION & METRICS
# =========================

def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=CFG.max_length,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


# =========================
# FINE-TUNING
# =========================

def fine_tune_distilbert(dataset, id2label, label2id, tokenizer):
    print("\n=== FINE-TUNING DistilBERT on dair-ai/emotion (single-label) ===")

    # Tokenize
    tokenized = dataset.map(
        lambda batch: tokenize_function(batch, tokenizer),
        batched=True
    )
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized["train"]
    eval_dataset = tokenized["validation"]
    test_dataset = tokenized["test"]

    num_labels = len(id2label)

    model = DistilBertForSequenceClassification.from_pretrained(
        CFG.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=CFG.output_dir,
        num_train_epochs=CFG.num_epochs,
        per_device_train_batch_size=CFG.train_batch_size,
        per_device_eval_batch_size=CFG.eval_batch_size,
        learning_rate=CFG.learning_rate,
        weight_decay=CFG.weight_decay,
        warmup_ratio=CFG.warmup_ratio,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=2,
        seed=CFG.seed,
        report_to=[]  # disable W&B/TF logs by default; add "wandb" if you want
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    print("\n=== Evaluation on test split (fine-tuned DistilBERT) ===")
    test_metrics = trainer.evaluate(test_dataset)
    print(test_metrics)

    preds_output = trainer.predict(test_dataset)
    logits = preds_output.predictions
    y_true = preds_output.label_ids
    y_pred = np.argmax(logits, axis=-1)

    print("\nClassification report (test, fine-tuned):")
    print(classification_report(
        y_true,
        y_pred,
        target_names=[id2label[i] for i in range(len(id2label))]
    ))

    return model


# =========================
# SAVE / LOAD MODEL
# =========================

def save_finetuned_model(model, tokenizer, id2label, label2id, save_dir=None):
    if save_dir is None:
        save_dir = os.path.join(CFG.output_dir, "finetuned_model")

    os.makedirs(save_dir, exist_ok=True)

    model.config.id2label = id2label
    model.config.label2id = label2id
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    with open(os.path.join(save_dir, "label_mappings.txt"), "w") as f:
        f.write("id2label:\n")
        for k, v in id2label.items():
            f.write(f"{k}: {v}\n")
        f.write("\nlabel2id:\n")
        for k, v in label2id.items():
            f.write(f"{k}: {v}\n")

    print(f"\nSaved fine-tuned model + tokenizer to: {save_dir}")


def load_finetuned_model(model_dir: str):
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    return tokenizer, model


# =========================
# INFERENCE WITH CONFIDENCE
# =========================

def predict_emotions(
    texts: List[str],
    model_dir: str,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    Predict emotions for new texts with the fine-tuned model.

    Returns one dict per text:
      - text
      - predicted_label
      - confidence (probability of predicted label)
      - probs: {label: probability}
    """
    tokenizer, model = load_finetuned_model(model_dir)
    model.eval()

    id2label = model.config.id2label
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    results = []
    from torch.utils.data import DataLoader

    dataloader = DataLoader(texts, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch_texts in dataloader:
            enc = tokenizer(
                list(batch_texts),
                padding=True,
                truncation=True,
                max_length=CFG.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

            probs_np = probs.cpu().numpy()
            pred_ids = np.argmax(probs_np, axis=-1)

            for text, pred_id, prob_vec in zip(batch_texts, pred_ids, probs_np):
                pred_label = id2label[int(pred_id)]
                confidence = float(prob_vec[pred_id])
                prob_dict = {id2label[i]: float(p) for i, p in enumerate(prob_vec)}
                results.append(
                    {
                        "text": text,
                        "predicted_label": pred_label,
                        "confidence": confidence,
                        "probs": prob_dict,
                    }
                )

    return results


# =========================
# MAIN
# =========================

def main():
    # 1) Load dataset + labels
    dataset = load_emotion_dataset()
    id2label, label2id = get_label_mappings(dataset)

    # 2) Tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained(CFG.model_name)

    # 3) Fine-tune DistilBERT
    model = fine_tune_distilbert(dataset, id2label, label2id, tokenizer)

    # 4) Save model
    save_dir = os.path.join(CFG.output_dir, "finetuned_model")
    save_finetuned_model(model, tokenizer, id2label, label2id, save_dir)

    # 5) Quick sanity-check predictions
    example_texts = [
        "I love this app, it makes my life so much easier!",
        "The latest update is terrible, it keeps crashing and I'm really upset.",
        "The app is okay, but sometimes it feels slow.",
    ]
    preds = predict_emotions(example_texts, save_dir)
    print("\n=== Example predictions on custom texts ===")
    for p in preds:
        print(f"Text: {p['text']}")
        print(f"  Predicted emotion: {p['predicted_label']} (confidence: {p['confidence']:.3f})")
        print(f"  Probabilities: {p['probs']}")
        print()


if __name__ == "__main__":
    main()
