"""Fine-tune Qwen3 with Unsloth QLoRA for Football Ball Knowledge & 5-Workflow JSON synthesis.

Tuned for an 8 GB VRAM GPU (RTX 4060 Laptop): ~3.8-4.5 GB peak VRAM using 4-bit QLoRA + adamw_8bit.
Requires: `pip install unsloth` (recommended in WSL2 Ubuntu).
"""

from __future__ import annotations

import unsloth  # noqa: F401, I001 — must be imported before trl/transformers/peft
import argparse

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

SYSTEM_PROMPT = (
    "You are AegisRoute Football Tactical Analyst. You understand recoveries per 90, "
    "dribbles/take-ons, progressive carries, off-the-ball movement, PPDA, rest defense, and xG/xA. "
    "Always reply strictly with valid JSON matching the requested workflow schema."
)


def format_sft_row(row: dict) -> dict[str, str]:
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n[Workflow: {row['workflow']}]\n{row['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n{row['response_json']}<|im_end|>"
    )
    return {"text": text}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth QLoRA fine-tuning for football ball knowledge.")
    parser.add_argument("--model-id", default="unsloth/Qwen3-1.7B-unsloth-bnb-4bit")
    parser.add_argument("--train-file", default="data/processed/football_sft.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen3-1.7b-football-analyst-lora")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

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
    ds = ds.map(format_sft_row, remove_columns=ds.column_names)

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
            logging_steps=3,
            save_strategy="epoch",
            save_total_limit=1,
            optim="adamw_8bit",
            report_to="none",
        ),
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved Football Ball-Knowledge LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
