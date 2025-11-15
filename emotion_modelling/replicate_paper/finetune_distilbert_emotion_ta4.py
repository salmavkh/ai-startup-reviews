"""
TA4-style fine-tuning of DistilBERT on dair-ai/emotion.

Key ideas (matching the paper's best-performing TA4 setup):
- Handle class imbalance:
    * Upsample minority classes in the training split
    * Use class-weighted cross-entropy loss
- Careful hyperparameters for performance:
    * Lower learning rate
    * More epochs with early stopping
    * Warmup
    * Smaller batch size
"""

import os
import random
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import torch
from torch import nn
from datasets import load_dataset, DatasetDict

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
    output_dir: str = "./emotion_distilbert_dairai_ta4"
    num_epochs: int = 8            # more epochs; we will use early stopping
    train_batch_size: int = 8      # smaller batch → more gradient updates
    eval_batch_size: int = 32
    learning_rate: float = 1e-5    # lower LR for better convergence
    weight_decay: float = 0.01
    warmup_ratio: float = 0.2
    early_stopping_patience: int = 2
    seed: int = 42


CFG = Config()
os.makedirs(CFG.output_dir, exist_ok=True)


# =========================
# UTILS
# =========================

def set_seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility (may slow things slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed_all(CFG.seed)


# =========================
# DATA & LABELS
# =========================

def load_emotion_dataset() -> DatasetDict:
    dataset = load_dataset(CFG.dataset_name)
    return dataset


def get_label_mappings(dataset):
    label_names = dataset["train"].features["label"].names
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in id2label.items()}
    return id2label, label2id


def rebalance_train_split(dataset: DatasetDict) -> DatasetDict:
    """
    Upsample minority classes in the training split to match
    the majority class count (simple TA4-style rebalancing).
    """
    train_ds = dataset["train"]

    labels = np.array(train_ds["label"])
    unique_labels, counts = np.unique(labels, return_counts=True)
    max_count = counts.max()

    print("\n[TA4] Original class counts in train:", dict(zip(unique_labels, counts)))
    print("[TA4] Target count per class after upsampling:", int(max_count))

    all_indices = []
    for lab in unique_labels:
        idx = np.where(labels == lab)[0]
        idx = idx.tolist()
        if len(idx) < max_count:
            extra = np.random.choice(idx, size=max_count - len(idx), replace=True)
            idx = idx + extra.tolist()
        all_indices.extend(idx)

    # Shuffle indices
    random.shuffle(all_indices)

    upsampled_train = train_ds.select(all_indices)

    new_labels = np.array(upsampled_train["label"])
    _, new_counts = np.unique(new_labels, return_counts=True)
    print("[TA4] New class counts in train (after upsampling):", dict(zip(unique_labels, new_counts)))

    # Build new DatasetDict
    balanced = DatasetDict({
        "train": upsampled_train,
        "validation": dataset["validation"],
        "test": dataset["test"],
    })
    return balanced


def compute_class_weights(train_labels: np.ndarray) -> torch.Tensor:
    """
    Compute class weights inversely proportional to class frequency.
    """
    class_ids, counts = np.unique(train_labels, return_counts=True)
    num_classes = len(class_ids)
    total = counts.sum().astype(float)

    # Simple inverse-frequency weighting
    weights = total / (num_classes * counts.astype(float))
    # Ensure correct ordering: index = class id
    full_weights = np.zeros(num_classes, dtype=np.float32)
    for cid, w in zip(class_ids, weights):
        full_weights[cid] = w

    print("\n[TA4] Class weights:", {int(cid): float(w) for cid, w in zip(class_ids, weights)})
    return torch.tensor(full_weights, dtype=torch.float32)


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
# CUSTOM TRAINER (CLASS-WEIGHTED LOSS)
# =========================

class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, num_labels: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.num_labels = num_labels
        self.loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)

    def compute_loss(self, model, inputs, return_outputs=False):
        # Labels will be in "labels" key after tokenization
        labels = inputs.get("labels")
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
        loss = self.loss_fct(
            logits.view(-1, self.num_labels),
            labels.view(-1),
        )
        return (loss, outputs) if return_outputs else loss


# =========================
# FINE-TUNING (TA4)
# =========================

def fine_tune_distilbert_ta4(dataset, id2label, label2id, tokenizer):
    print("\n=== TA4: Fine-tuning DistilBERT on dair-ai/emotion (rebalanced, weighted loss) ===")

    # 1) Rebalance training split by upsampling minority classes
    dataset = rebalance_train_split(dataset)

    # 2) Tokenize
    tokenized = dataset.map(
        lambda batch: tokenize_function(batch, tokenizer),
        batched=True
    )
    tokenized = tokenized.remove_columns(["text"])
    # Trainer expects "labels"
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_dataset = tokenized["train"]
    eval_dataset = tokenized["validation"]
    test_dataset = tokenized["test"]

    # 3) Compute class weights on (rebalance-aware) training labels
    train_labels_np = np.array(train_dataset["labels"])
    class_weights = compute_class_weights(train_labels_np)

    num_labels = len(id2label)

    # 4) Model
    model = DistilBertForSequenceClassification.from_pretrained(
        CFG.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # 5) Training args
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
        save_total_limit=3,
        seed=CFG.seed,
        report_to=[],  # add "wandb" or "tensorboard" if you want logging
    )

    # 6) Trainer with early stopping + class-weighted loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights_device = class_weights.to(device)

    trainer = WeightedTrainer(
        class_weights=class_weights_device,
        num_labels=num_labels,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=CFG.early_stopping_patience)],
    )

    trainer.train()

    print("\n=== TA4: Evaluation on test split (fine-tuned DistilBERT) ===")
    test_metrics = trainer.evaluate(test_dataset)
    print(test_metrics)

    preds_output = trainer.predict(test_dataset)
    logits = preds_output.predictions
    y_true = preds_output.label_ids
    y_pred = np.argmax(logits, axis=-1)

    print("\nTA4 Classification report (test, fine-tuned):")
    print(classification_report(
        y_true,
        y_pred,
        target_names=[id2label[i] for i in range(len(id2label))]
    ))

    return model


# =========================
# SAVE / LOAD / INFERENCE
# =========================

def save_finetuned_model(model, tokenizer, id2label, label2id, save_dir=None):
    if save_dir is None:
        save_dir = os.path.join(CFG.output_dir, "finetuned_model_ta4")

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

    print(f"\nSaved TA4 fine-tuned model + tokenizer to: {save_dir}")


def load_finetuned_model(model_dir: str):
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    return tokenizer, model


def predict_emotions(
    texts: List[str],
    model_dir: str,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    Predict emotions for new texts with the TA4 fine-tuned model.

    Returns list of:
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

    from torch.utils.data import DataLoader
    dataloader = DataLoader(texts, batch_size=batch_size, shuffle=False)

    results = []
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
            probs = torch.softmax(outputs.logits, dim=-1)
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

    # 3) TA4 fine-tuning
    model = fine_tune_distilbert_ta4(dataset, id2label, label2id, tokenizer)

    # 4) Save model
    save_dir = os.path.join(CFG.output_dir, "finetuned_model_ta4")
    save_finetuned_model(model, tokenizer, id2label, label2id, save_dir)

    # 5) Quick sanity-check predictions
    example_texts = [
        "I love this app, it makes my life so much easier!",
        "The latest update is terrible, it keeps crashing and I'm really upset.",
        "The app is okay, but sometimes it feels slow.",
    ]
    preds = predict_emotions(example_texts, save_dir)
    print("\n=== TA4 Example predictions on custom texts ===")
    for p in preds:
        print(f"Text: {p['text']}")
        print(f"  Predicted emotion: {p['predicted_label']} (confidence: {p['confidence']:.3f})")
        print(f"  Probabilities: {p['probs']}")
        print()


if __name__ == "__main__":
    main()
