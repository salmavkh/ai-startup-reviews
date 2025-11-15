"""
emotion_distilbert_pipeline.py

Replicates the procedure from:
- Oprea & Bâra (2025), "Extracting Emotions from Customer Reviews Using Text Mining,
  Large Language Models and Fine-Tuning Strategies."

Steps:
1) Load dair-ai/emotion dataset (single-label emotion classification).
2) Baseline: DistilBERT as frozen feature extractor + classical ML (LogReg, SVC).
3) Fine-tune DistilBERT end-to-end with HuggingFace Trainer.
4) Save the fine-tuned model, tokenizer, and label mappings.
5) Provide a helper for inference on new texts with probabilities ("confidence").
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import DataLoader

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# =========================
# 0. CONFIG
# =========================

@dataclass
class Config:
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "dair-ai/emotion"
    max_length: int = 128
    output_dir: str = "./emotion_distilbert_dairai"
    num_epochs: int = 3
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    seed: int = 42


CFG = Config()

os.makedirs(CFG.output_dir, exist_ok=True)


# =========================
# 1. DATASET & LABELS
# =========================

def load_emotion_dataset() -> Any:
    dataset = load_dataset(CFG.dataset_name)
    # Usually has splits: train, validation, test
    return dataset


def get_label_mappings(dataset) -> (Dict[int, str], Dict[str, int]):
    label_names = dataset["train"].features["label"].names
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in id2label.items()}
    return id2label, label2id


# =========================
# 2. BASELINE: DistilBERT FEATURES + CLASSICAL MODELS
# =========================

def extract_bert_embeddings(dataset_split, tokenizer, bert_model, max_length=128) -> (np.ndarray, np.ndarray):
    """
    Extract pooled DistilBERT embeddings for each text in a dataset split
    without updating model weights (feature-extractor mode).
    """
    bert_model.eval()
    texts = dataset_split["text"]
    labels = np.array(dataset_split["label"])

    all_embeddings = []

    dataloader = DataLoader(
        texts,
        batch_size=CFG.eval_batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bert_model.to(device)

    with torch.no_grad():
        for batch_texts in dataloader:
            enc = tokenizer(
                list(batch_texts),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = bert_model(**enc)
            # DistilBERT: use [CLS]-like first token representation
            # outputs.last_hidden_state shape: (batch, seq_len, hidden_dim)
            last_hidden = outputs.last_hidden_state  # type: ignore
            pooled = last_hidden[:, 0, :]  # (batch, hidden_dim)
            all_embeddings.append(pooled.cpu().numpy())

    X = np.concatenate(all_embeddings, axis=0)
    y = labels
    return X, y


def baseline_classical_models(dataset, tokenizer):
    print("\n=== BASELINE: DistilBERT (frozen) + classical classifiers ===")
    # Load a plain DistilBERT (no classification head) to extract embeddings
    bert_model = DistilBertForSequenceClassification.from_pretrained(
        CFG.model_name,
        num_labels=1  # dummy, we only use the transformer part
    ).distilbert

    # Extract embeddings for train/validation/test
    X_train, y_train = extract_bert_embeddings(dataset["train"], tokenizer, bert_model, CFG.max_length)
    X_valid, y_valid = extract_bert_embeddings(dataset["validation"], tokenizer, bert_model, CFG.max_length)
    X_test, y_test = extract_bert_embeddings(dataset["test"], tokenizer, bert_model, CFG.max_length)

    # Logistic Regression pipeline
    logreg = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1))
    ])

    logreg.fit(X_train, y_train)
    y_pred_valid_lr = logreg.predict(X_valid)
    y_pred_test_lr = logreg.predict(X_test)

    print("\n[Logistic Regression] Validation:")
    print("  Accuracy:", accuracy_score(y_valid, y_pred_valid_lr))
    print("  Macro-F1:", f1_score(y_valid, y_pred_valid_lr, average="macro"))

    print("\n[Logistic Regression] Test:")
    print("  Accuracy:", accuracy_score(y_test, y_pred_test_lr))
    print("  Macro-F1:", f1_score(y_test, y_pred_test_lr, average="macro"))

    # Linear SVM
    svc = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LinearSVC())
    ])

    svc.fit(X_train, y_train)
    y_pred_valid_svm = svc.predict(X_valid)
    y_pred_test_svm = svc.predict(X_test)

    print("\n[Linear SVM] Validation:")
    print("  Accuracy:", accuracy_score(y_valid, y_pred_valid_svm))
    print("  Macro-F1:", f1_score(y_valid, y_pred_valid_svm, average="macro"))

    print("\n[Linear SVM] Test:")
    print("  Accuracy:", accuracy_score(y_test, y_pred_test_svm))
    print("  Macro-F1:", f1_score(y_test, y_pred_test_svm, average="macro"))

    print("\n[LogReg] Test classification report:")
    print(classification_report(y_test, y_pred_test_lr))

    print("\n[SVM] Test classification report:")
    print(classification_report(y_test, y_pred_test_svm))


# =========================
# 3. FINE-TUNING DISTILBERT (MAIN MODEL)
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


def fine_tune_distilbert(dataset, id2label, label2id, tokenizer) -> DistilBertForSequenceClassification:
    print("\n=== FINE-TUNING DistilBERT on dair-ai/emotion ===")

    # Tokenize dataset
    tokenized = dataset.map(
        lambda batch: tokenize_function(batch, tokenizer),
        batched=True
    )

    # Remove text column for training, keep label + input_ids + attention_mask
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"],
    )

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
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=2,
        seed=CFG.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\n=== Evaluation on test split (fine-tuned DistilBERT) ===")
    test_metrics = trainer.evaluate(test_dataset)
    print(test_metrics)

    # Confusion matrix / detailed report (optional)
    preds_output = trainer.predict(test_dataset)
    logits = preds_output.predictions
    y_true = preds_output.label_ids
    y_pred = np.argmax(logits, axis=-1)

    print("\nClassification report (test, fine-tuned):")
    print(classification_report(y_true, y_pred, target_names=[id2label[i] for i in range(len(id2label))]))

    return model


# =========================
# 4. SAVE & LOAD MODEL
# =========================

def save_finetuned_model(model, tokenizer, id2label, label2id, save_dir=None):
    if save_dir is None:
        save_dir = os.path.join(CFG.output_dir, "finetuned_model")

    os.makedirs(save_dir, exist_ok=True)

    # Save model & tokenizer in standard HF format
    model.config.id2label = id2label
    model.config.label2id = label2id
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Optionally, save label mappings separately too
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
# 5. INFERENCE ON NEW TEXTS WITH CONFIDENCE
# =========================

def predict_emotions(
    texts: List[str],
    model_dir: str,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    Use saved fine-tuned model to predict emotions for new texts.
    Returns a list of dicts with:
        - text
        - predicted_label
        - confidence (probability of predicted label)
        - probs (dict: label -> probability)
    """
    tokenizer, model = load_finetuned_model(model_dir)
    model.eval()

    id2label = model.config.id2label
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    results = []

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
            logits = outputs.logits  # (batch, num_labels)
            probs = torch.softmax(logits, dim=-1)  # single-label softmax

            probs_np = probs.cpu().numpy()
            pred_ids = np.argmax(probs_np, axis=-1)

            for text, pred_id, prob_vec in zip(batch_texts, pred_ids, probs_np):
                pred_label = id2label[int(pred_id)]
                confidence = float(prob_vec[pred_id])
                prob_dict = {
                    id2label[i]: float(p) for i, p in enumerate(prob_vec)
                }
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
# 6. MAIN
# =========================

def main():
    # 1) Load dataset and label mappings
    dataset = load_emotion_dataset()
    id2label, label2id = get_label_mappings(dataset)

    # 2) Initialize tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained(CFG.model_name)

    # 3) Baseline (frozen DistilBERT + classical models)
    baseline_classical_models(dataset, tokenizer)

    # 4) Fine-tune DistilBERT end-to-end
    model = fine_tune_distilbert(dataset, id2label, label2id, tokenizer)

    # 5) Save fine-tuned model
    save_dir = os.path.join(CFG.output_dir, "finetuned_model")
    save_finetuned_model(model, tokenizer, id2label, label2id, save_dir)

    # 6) Example: run inference on a few dummy reviews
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
