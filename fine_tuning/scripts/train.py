# ===============================================================
# CHOOSE THE MODEL TO FINE-TUNE HERE
# Options: "mistral_7b" or "llama3_8b" or "gpt_oss_20b"
# Can be overridden via env var FINE_TUNE_MODEL or --model flag
# ===============================================================

import os
import sys
import argparse

def _resolve_selected_model(default: str = "llama3_8b") -> str:
    env_model = os.getenv("FINE_TUNE_MODEL")
    if env_model:
        return env_model
    # Parse optional --model if present when running this script directly
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--model",
        choices=["mistral_7b", "llama3_8b", "gpt_oss_20b"],
        help="Model name to fine-tune",
    )
    known_args, _ = parser.parse_known_args()
    if getattr(known_args, "model", None):
        return known_args.model
    return default

SELECTED_MODEL = _resolve_selected_model()
# ===============================================================

print(f"✅ Model selected for this session: {SELECTED_MODEL}")

import torch
from pathlib import Path

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model
from trl import SFTTrainer

# --- Add project root to system path ---
# This allows us to import from our custom config files
project_root = Path(os.getcwd())
sys.path.insert(0, str(project_root))
print(f"Project root added to path: {project_root}")

# --- Import our custom configuration functions ---
from fine_tuning.configs.settings import get_dataset_paths, get_model_config
from fine_tuning.configs.training_config import (
    get_qlora_config,
    get_lora_config,
    get_training_args,
)

print("✅ All libraries and configuration modules imported successfully.")

print("--- Loading Configurations ---")

# Load configurations from our Python files using the selected model
model_config = get_model_config(model_name=SELECTED_MODEL)
dataset_paths = get_dataset_paths()
bnb_config = get_qlora_config()
lora_config = get_lora_config(model_name=SELECTED_MODEL)
training_arguments = get_training_args(output_dir=str(model_config["output_dir"]))

print(f"Base Model ID: {model_config['base_model_id']}")
print(f"Model Output Directory: {model_config['output_dir']}")
print(f"Train file path: {dataset_paths['train_file']}")
print(f"Validation file path: {dataset_paths['val_file']}")

print("\n✅ Configurations loaded.")

print("🔄 Loading dataset...")
dataset = load_dataset(
    "json",
    data_files={
        'train': str(dataset_paths["train_file"]),
        'validation': str(dataset_paths["val_file"])
    }
)
print(f"✅ Dataset loaded. \nTrain samples: {len(dataset['train'])}, Validation samples: {len(dataset['validation'])}")
print("\nSample record:")
print(dataset['train'][0])

print(f"🔄 Loading base model: {model_config['base_model_id']} with QLoRA...")
model = AutoModelForCausalLM.from_pretrained(
    model_config['base_model_id'],
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.use_cache = False
model.config.pretraining_tp = 1
print("✅ Base model loaded.")

print("🔄 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_config['base_model_id'], trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("✅ Tokenizer loaded.")

print("🔄 Applying LoRA configuration to the model...")
model = get_peft_model(model, lora_config)
print("✅ PEFT model created with LoRA configuration.")

print("🔄 Initializing the SFT Trainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'],
    peft_config=lora_config,
    max_seq_length=1024,
    tokenizer=tokenizer,
    args=training_arguments,
    packing=False,
    # This formatting function is crucial for instruction-tuned models
    formatting_func=lambda example_batch: [
        {"text": tokenizer.apply_chat_template([
            {"role": "user", "content": ex["prompt"]},
            {"role": "assistant", "content": ex["response"]}
        ], tokenize=False)} for ex in example_batch
    ]
)
print("✅ SFT Trainer initialized.")

print("🚀 Starting fine-tuning...")

# Start the training process
trainer.train()

print("✅ Fine-tuning complete.")

print("💾 Saving the LoRA adapter model...")

# The output directory is already created by the Trainer
adapter_model_path = model_config["output_dir"] / "adapter_model"
adapter_model_path.mkdir(parents=True, exist_ok=True)

trainer.model.save_pretrained(str(adapter_model_path))

print(f"✅ LoRA adapter model saved to: {adapter_model_path}")


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

# Reload the base model in bfloat16
base_model = AutoModelForCausalLM.from_pretrained(
    model_config['base_model_id'],
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Reload the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_config['base_model_id'])
tokenizer.pad_token = tokenizer.eos_token

# Load the LoRA adapter and merge it with the base model
adapter_path = model_config["output_dir"] / "adapter_model"
model = PeftModel.from_pretrained(base_model, str(adapter_path))

print("✅ Fine-tuned model ready for inference.")

# --- Create a test prompt ---
# This should follow the same format as your training data
# question = ""
# context = ""

# prompt_template = """
# ### Context:
# {context}

# ### Human:
# {question}

# Use the given context if useful, otherwise answer the question based on your knowledge.
# """
# formatted_prompt = prompt_template.format(context=context, question=question)

# # Create the chat-formatted input for Mistral Instruct
# messages = [{"role": "user", "content": formatted_prompt}]

# # --- Generate a response ---
# print("\n🚀 Generating response...")
# pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)
# result = pipe(messages)

# # Extract and print just the assistant's answer
# answer = result[0]['generated_text'].split("[/INST]")[-1].strip()
# print("\n💡 Model's Answer:")
# print(answer)