"""Train a fast multi-label ModernBERT guardrail + complexity router (<15ms inference)."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
import numpy as np
from sklearn.metrics import f1_score
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    labels_int = labels.astype(int)
    return {
        "f1_unsafe": float(f1_score(labels_int[:, 0], preds[:, 0], zero_division=0)),
        "f1_complex": float(f1_score(labels_int[:, 1], preds[:, 1], zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ModernBERT for joint safety & complexity routing.")
    parser.add_argument("--model-id", default="unsloth/ModernBERT-base")
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--val-file", default="data/processed/val.jsonl")
    parser.add_argument("--output-dir", default="artifacts/modernbert-guardrail-router")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16, help="Safe with dynamic padding on 8GB VRAM")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    # Disable dynamo compilation so ModernBERT runs reliably across Windows & WSL2 PyTorch builds
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.disable = True

    ds = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    def preprocess(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )
        enc["labels"] = [
            [float(u), float(c)]
            for u, c in zip(batch["is_unsafe"], batch["is_complex"], strict=True)
        ]
        return enc

    tokenized = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=2,
        problem_type="multi_label_classification",
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        load_best_model_at_end=True,
        metric_for_best_model="f1_unsafe",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved ModernBERT guardrail+router model to {args.output_dir}")


if __name__ == "__main__":
    main()
