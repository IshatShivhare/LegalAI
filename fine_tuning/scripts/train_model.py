"""
Multi-model training script.

Usage:
    python train_model.py --model llama
    python train_model.py --model qwen
    python train_model.py --model mistral

All hyperparameters are preserved from the original single-model script.
No model-specific conditionals — model differences are handled by handlers.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, TaskType

# Add project root to path for imports
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from fine_tuning.utils.config_loader import load_model_config
from fine_tuning.utils.formatting import build_messages
from fine_tuning.models import get_handler


def main():
    # 1. Parse args and load config
    parser = argparse.ArgumentParser(description="Fine-tune a model with LoRA")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model key (e.g., llama, qwen, mistral)",
    )
    args = parser.parse_args()

    config = load_model_config(args.model)

    # 2. Derive paths — location-agnostic
    BASE_DIR = project_root / "fine_tuning"
    OUTPUT_DIR = BASE_DIR / "model" / f"{args.model}-lora"
    data_files = {
        "train": str(BASE_DIR / "data" / "train.jsonl"),
        "validation": str(BASE_DIR / "data" / "val.jsonl"),
    }

    # 3. Load dataset — identical to the original script
    dataset = load_dataset("json", data_files=data_files)

    # 4. Instantiate handler and load model/tokenizer
    handler = get_handler(args.model, config)
    tokenizer = handler.get_tokenizer()
    model = handler.get_model()
    model = get_peft_model(model, handler.get_lora_config())

    # 5. Tokenize using shared utility
    def tokenize(example):
        messages = build_messages(example, mode="train")
        full_text = handler.apply_chat_template(
            tokenizer, messages, add_generation_prompt=False
        )
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=config["max_context_length"],
            padding=False,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    dataset = dataset.map(tokenize, remove_columns=dataset["train"].column_names)

    # Data Collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # 6. TrainingArguments — values identical to original script,
    #    only output_dir and hub_model_id are dynamic
    training_args = TrainingArguments(
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        eval_strategy="steps",
        eval_steps=200,
        logging_steps=50,
        output_dir=OUTPUT_DIR,
        save_steps=500,
        save_total_limit=3,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        optim="adamw_torch",
        report_to="tensorboard",
        push_to_hub=True,
        hub_model_id=config["hub_model_id"],
        warmup_steps=100,
        max_grad_norm=0.3,
        logging_first_step=True,
        save_safetensors=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # 7. Rest identical to the original script
    model.gradient_checkpointing_enable()

    trainer = Trainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("🚀 Starting Training...")

    trainer.train()
    print("✅ Training Completed")

    trainer.push_to_hub()
    print("✅ Model pushed to Hugging Face Hub")


if __name__ == "__main__":
    main()