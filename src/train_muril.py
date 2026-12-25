"""Phase 4: Optional MuRIL (`google/muril-base-cased`) fine-tuning script.

Runs on GPU (recommended: Google Colab T4) using the EXACT same leakage-free
train/val/test split (`data/processed/dataset.csv`) so results are directly
comparable side-by-side against our TF-IDF + Signals + Logistic Regression baseline.

Install extras before running:
    pip install torch transformers datasets accelerate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import compute_binary_metrics, tune_thresholds_on_val

MODEL_NAME = "google/muril-base-cased"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune google/muril-base-cased on the exact processed splits.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/muril"))
    parser.add_argument("--metrics-out", type=Path, default=Path("docs/metrics/muril_metrics.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    # Lazy imports so core runtime doesn't require torch/transformers.
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    df = pd.read_csv(args.data)
    train_df = df[df["split"] == "train"][["cleaned_text", "label"]].rename(columns={"cleaned_text": "text"})
    val_df = df[df["split"] == "val"][["cleaned_text", "label"]].rename(columns={"cleaned_text": "text"})
    test_df = df[df["split"] == "test"][["cleaned_text", "label"]].rename(columns={"cleaned_text": "text"})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length, padding="max_length")

    train_ds = Dataset.from_pandas(train_df, preserve_index=False).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df, preserve_index=False).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df, preserve_index=False).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = (exp / exp.sum(axis=1, keepdims=True))[:, 1]
        return compute_binary_metrics(labels, probs, threshold=0.5)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Tune threshold on VAL ONLY, then evaluate TEST ONCE.
    val_logits = trainer.predict(val_ds).predictions
    val_exp = np.exp(val_logits - np.max(val_logits, axis=1, keepdims=True))
    val_probs = (val_exp / val_exp.sum(axis=1, keepdims=True))[:, 1]
    tuned = tune_thresholds_on_val(val_df["label"].to_numpy(), val_probs)

    test_logits = trainer.predict(test_ds).predictions
    test_exp = np.exp(test_logits - np.max(test_logits, axis=1, keepdims=True))
    test_probs = (test_exp / test_exp.sum(axis=1, keepdims=True))[:, 1]
    test_metrics = compute_binary_metrics(
        test_df["label"].to_numpy(), test_probs, threshold=tuned["scam_threshold"]
    )

    report = {
        "model": MODEL_NAME,
        "hyperparams": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "max_length": args.max_length},
        "thresholds": tuned,
        "test_metrics": test_metrics,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
