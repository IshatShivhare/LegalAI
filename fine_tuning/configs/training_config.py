"""
Configuration for QLoRA, LoRA, and Training Arguments for the fine-tuning process.
"""
import torch
from transformers import BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig

LORA_TARGET_MODULES_CONFIG = {
    "mistral_7b": [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"
    ],
    "llama3_8b": [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ],
    "gpt_oss_20b": [ # <-- NEW ENTRY
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h"
    ]
}

def get_qlora_config():
    """
    Returns the BitsAndBytesConfig for QLoRA (4-bit quantization).
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

def get_lora_config(model_name: str):
    """
    Returns the LoraConfig for PEFT, tailored to the specific model.
    """
    if model_name not in LORA_TARGET_MODULES_CONFIG:
        raise ValueError(f"LoRA target modules for model '{model_name}' not configured in training_config.py.")

    # These parameters can be common, or you can also add them to the config dict
    lora_alpha = 16
    lora_dropout = 0.1
    r = 64

    return LoraConfig(
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        r=r,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES_CONFIG[model_name]
    )

def get_training_args(output_dir: str):
    """
    Returns the TrainingArguments for the SFTTrainer.
    Takes the output directory as an argument.
    """
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        optim="paged_adamw_32bit",
        save_steps=50,
        logging_steps=10,
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=False,
        bf16=True, # Recommended for Ampere GPUs
        max_grad_norm=0.3,
        max_steps=-1,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
        report_to="tensorboard"
    )