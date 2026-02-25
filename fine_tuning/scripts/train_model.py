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
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
)

model = get_peft_model(model, lora_config)


def format_context(context_sections):
    """Format context sections into readable text"""
    if not context_sections or len(context_sections) == 0:
        return "[No specific context available]"
    
    formatted_parts = []
    for section in context_sections:
        section_id = section.get('section_id', 'N/A')
        act = section.get('act', 'N/A')
        text = section.get('text', '')
        formatted_parts.append(f"Section {section_id} of {act}: {text}")
    
    return "\n\n".join(formatted_parts)


def build_llama_prompt(example):
    """Build Llama 3.1 chat template prompt from structured data"""
    
    # Format context
    context_text = format_context(example.get("context", []))
    
    # Determine if we need thinking process
    has_thinking = example.get("thinking_process") is not None and example.get("thinking_process") != ""
    
    # System prompt
    if has_thinking:
        system_prompt = "You are an expert legal assistant specializing in Indian law. For complex cases, provide detailed step-by-step reasoning before your conclusion. Use the provided context to support your analysis."
    else:
        system_prompt = "You are an expert legal assistant specializing in Indian law. Use the provided context to answer questions accurately and cite relevant sections when applicable."
    
    # User message
    user_message = f"Context:\n{context_text}\n\nQuestion: {example['question']}"
    
    # Assistant message
    if has_thinking:
        assistant_message = f"Let me analyze this step by step:\n\n{example['thinking_process']}\n\nConclusion: {example['answer']}"
    else:
        assistant_message = example['answer']
    
    # Build messages list
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_message}
    ]
    
    return messages


def tokenize(example):
    """Tokenize using Llama 3.1 chat template"""
    messages = build_llama_prompt(example)
    
    # Apply chat template
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    # Tokenize
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=4096,
        padding=False
    )
    
    return tokenized


# Apply tokenization
dataset = dataset.map(
    tokenize,
    remove_columns=dataset["train"].column_names
)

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
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Trainer Initialization
trainer = Trainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer,
    args=training_args
)

print("🚀 Starting Training...")

# Start Training
trainer.train()
print("✅ Training Completed")

# Push to Hugging Face Hub
trainer.push_to_hub()
print("✅ Model pushed to Hugging Face Hub")