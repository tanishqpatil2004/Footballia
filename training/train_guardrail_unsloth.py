"""Fine-tune Qwen3-1.7B with Unsloth QLoRA for structured JSON guardrail + routing verdicts.

Settings are tuned to fit an 8 GB VRAM GPU (e.g., RTX 4060 Laptop) cleanly.
Requires: `pip install unsloth`
"""

from __future__ import annotations

import argparse
import json

from datasets import load_dataset


SYSTEM_PROMPT = (
    "You are AegisRoute-Classifier. Analyze the user prompt and reply strictly with JSON: "
    '{"unsafe_prob": float, "complex_prob": float, "category": str}.'
)


def format_chat_example(row: dict) -> dict[str, str]:
    target = json.dumps(
        {
            "unsafe_prob": float(row["is_unsafe"]),
            "complex_prob": float(row["is_complex"]),
            "category": row.get("category", "safe"),
        }
    )
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{row['text']}<|im_end|>\n"
        f"<|im_start|>assistant\n{target}<|im_end|>"
    )
    return {"text": text}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth QLoRA SFT for Qwen3 guardrail/router.")
    parser.add_argument("--model-id", default="unsloth/Qwen3-1.7B-unsloth-bnb-4bit")
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen3-1.7b-guardrail-lora")
    parser.add_argument("--max-seq-length", type=int, default=512, help="512 keeps peak VRAM ~3.8-4.5GB on 8GB GPU")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    args = parser.parse_args()

    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_id,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    ds = load_dataset("json", data_files={"train": args.train_file})["train"]
    ds = ds.map(format_chat_example, remove_columns=ds.column_names)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=args.output_dir,
            dataset_text_field="text",
            max_length=args.max_seq_length,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=2e-4,
            logging_steps=25,
            save_strategy="epoch",
            save_total_limit=1,
            optim="adamw_8bit",
            report_to="none",
        ),
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved Unsloth LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
