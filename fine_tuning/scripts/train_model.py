from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, TaskType
import torch
import os

# Base directory
BASE_DIR = os.path.join(os.getcwd(), "fine_tuning")

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
OUTPUT_DIR = os.path.join(BASE_DIR, "model", "meta-llama/Llama-3.1-8B-Instruct-lora")
HF_HUB_MODEL_ID = "IshatShivhare/llama3-8b-ins-lora-legalai"

data_files = {
    "train": os.path.join(BASE_DIR, "data/train.jsonl"),
    "validation": os.path.join(BASE_DIR, "data/val.jsonl")
}

dataset = load_dataset("json", data_files=data_files)

# Load Tokenizer and Model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="auto"
)

# Apply LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj",]
)

model = get_peft_model(model, lora_config)

# Tokenization
def tokenize(example):
    prompt = example["prompt"]
    response = example["response"]
    full_input = f"{prompt}\n\n{response}{tokenizer.eos_token}"
    return tokenizer(full_input, truncation=True, max_length=4096)

dataset = dataset.map(tokenize, remove_columns=["prompt", "response"])

# Data Collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Training Arguments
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
    hub_model_id=HF_HUB_MODEL_ID,
    warmup_steps=100,
    max_grad_norm=0.3,
    logging_first_step=True,
    save_safetensors=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}  # More memory efficient
)

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Trainer Initialization
trainer = Trainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer, # Use proocessing_class instead of tokenizer if needed
    args=training_args
)

print("Starting Training")

# Start Training
trainer.train()
print("Training Completed")

# Push to Hugging Face Hub
trainer.push_to_hub()
print("Model pushed to Hugging Face Hub")