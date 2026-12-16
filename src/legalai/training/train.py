"""LoRA supervised fine-tuning of a chat model on data/sft (``legalai train --model <key>``)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from legalai.config import Settings
from legalai.training.handler import get_handler, load_model_config
from legalai.training.prompts import build_train_messages
from legalai.training.tokenization import (
    IGNORE_INDEX,
    build_supervised_example,
    has_trainable_tokens,
)

logger = logging.getLogger(__name__)

# TrainingArguments that the CLI controls and the YAML must not override.
_RESERVED = ("output_dir", "push_to_hub", "hub_model_id", "seed", "max_steps")


def train(
    settings: Settings,
    model: str,
    output_dir: str | None = None,
    push_to_hub: bool | None = None,
    max_steps: int | None = None,
    resume: bool = False,
) -> Path:
    from datasets import load_dataset
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    config = load_model_config(model, settings.paths.model_configs)
    handler = get_handler(config)
    token = os.getenv("HF_TOKEN") or None
    training_cfg = dict(config.get("training") or {})
    seed = int(training_cfg.get("seed", settings.section("sft").get("seed", 42)))
    for key in _RESERVED:
        training_cfg.pop(key, None)
    set_seed(seed)

    out = Path(output_dir or settings.paths.checkpoints / f"{config['key']}-lora")
    hub_id = config.get("hub_model_id")
    push = bool(hub_id) and (
        push_to_hub if push_to_hub is not None else bool(config.get("push_to_hub", True))
    )

    tokenizer = handler.load_tokenizer(token)
    base = handler.load_model(token, for_training=True)
    if config.get("load_in_4bit"):
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", False))
        )
    elif training_cfg.get("gradient_checkpointing"):
        base.enable_input_require_grads()  # frozen embeddings + checkpointing need input grads
    peft_model = get_peft_model(base, handler.lora_config())
    peft_model.print_trainable_parameters()

    files = {
        "train": str(settings.paths.sft / "train.jsonl"),
        "validation": str(settings.paths.sft / "val.jsonl"),
    }
    raw = load_dataset("json", data_files=files)
    max_length = int(config.get("max_context_length", 4096))
    completion_only = bool(config.get("completion_only_loss", True))

    def encode(example):
        messages = build_train_messages(example, settings.domain)
        return build_supervised_example(
            tokenizer,
            messages,
            max_length,
            completion_only,
            render=lambda msgs, gen: handler.render(tokenizer, msgs, gen),
        )

    data = raw.map(encode, remove_columns=raw["train"].column_names).filter(has_trainable_tokens)
    logger.info(
        "Training on %d examples, validating on %d", len(data["train"]), len(data["validation"])
    )

    args = TrainingArguments(
        output_dir=str(out),
        seed=seed,
        push_to_hub=push,
        hub_model_id=hub_id if push else None,
        **({"max_steps": max_steps} if max_steps else {}),
        **training_cfg,
    )
    trainer = Trainer(
        model=peft_model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX
        ),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    logger.info("Adapter saved to %s", out)
    if push:
        trainer.push_to_hub()
        logger.info("Adapter pushed to https://huggingface.co/%s", hub_id)
    return out
