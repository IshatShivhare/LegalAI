import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from huggingface_hub import login

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from fine_tuning.configs.settings import get_vector_db_settings

# Try to import VectorDatabase with graceful fallback
try:
    from vector_db_manager.core.vector_db import VectorDatabase
    VECTOR_DB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Warning: Could not import VectorDatabase: {e}")
    VECTOR_DB_AVAILABLE = False
    class VectorDatabase:
        def __init__(self, *args, **kwargs):
            pass
        def query(self, *args, **kwargs):
            return []
        def query_batch(self, *args, **kwargs):
            return [[]]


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


def build_llama_prompt(question: str, context_sections: List[Dict]) -> List[Dict]:
    """Build Llama 3.1 chat template messages"""
    
    # Format context
    context_text = format_context(context_sections)
    
    # System prompt for inference (general purpose)
    system_prompt = "You are an expert legal assistant specializing in Indian law. Use the provided context to answer questions accurately and cite relevant sections when applicable."
    
    # User message
    user_message = f"Context:\n{context_text}\n\nQuestion: {question}"
    
    # Build messages list (no assistant message for generation)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    
    return messages


def generate_answer(
    model,
    tokenizer,
    messages: List[Dict],
    max_new_tokens: int = 1024,
    temperature: float = 0.3,
    top_p: float = 0.9,
):
    """Generate answer using Llama 3.1 chat template"""
    
    # Apply chat template with generation prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and extract only the generated response
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    # Extract the assistant's response (everything after the last "assistant" role marker)
    if "assistant" in full_text:
        response = full_text.split("assistant")[-1].strip()
    else:
        response = full_text[len(prompt):].strip()
    
    return response


def main():
    # Configuration
    base_dir = Path(__file__).resolve().parent.parent
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    hub_model_id = "IshatShivhare/llama3-8b-ins-lora-legalai"

    # Input/Output paths
    test_file = base_dir / "data" / "test.jsonl"
    hub_folder_name = hub_model_id.split("/")[-1]
    answers_dir = base_dir / "results" / hub_folder_name
    answers_dir.mkdir(parents=True, exist_ok=True)
    output_path = answers_dir / "predictions.jsonl"

    # Vector DB setup
    vdb_cfg = get_vector_db_settings()
    use_context = vdb_cfg["enable_context_retrieval"] and VECTOR_DB_AVAILABLE
    vector_db = None
    
    if use_context:
        try:
            print("🔄 Initializing vector database for retrieval...")
            vector_db = VectorDatabase(
                use_reranking=vdb_cfg["use_reranking"],
                cross_encoder_model=vdb_cfg["cross_encoder_model"],
            )
            print("✅ Vector DB ready")
        except Exception as e:
            print(f"⚠️ Vector DB init failed, proceeding without RAG: {e}")
            vector_db = None
            use_context = False

    # Validating Hugging Face Token presence
    hf_token = os.environ.get("HF_TOKEN")
    auth_token = hf_token if hf_token else True

    if hf_token:
        print(f"✅ Found HF_TOKEN in environment (length: {len(hf_token)}). Authenticating...", file=sys.stderr)
        try:
            login(token=hf_token)
            print("✅ Successfully logged in to Hugging Face Hub.", file=sys.stderr)
        except Exception as e:
            print(f"⚠️ Warning: login() failed: {e}", file=sys.stderr)
    else:
        print("⚠️ Warning: HF_TOKEN environment variable is not set. Relying on cached credentials.", file=sys.stderr)

    # Load tokenizer and base model, then attach LoRA weights
    print("🔄 Loading base model and tokenizer...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, token=auth_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        token=auth_token,
    )
    
    print("🔄 Attaching LoRA adapter from Hugging Face Hub...", file=sys.stderr)
    model = PeftModel.from_pretrained(base_model, hub_model_id, token=auth_token)
    model.eval()

    # Read test.jsonl
    print(f"📖 Reading test file: {test_file}")
    test_examples: List[Dict] = []
    
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "question" in obj:
                test_examples.append(obj)

    print(f"🧪 Total questions: {len(test_examples)}")

    # Prepare batch retrieval if available
    retrieved_contexts: List[List[Dict]] = [[] for _ in test_examples]
    
    if use_context and test_examples:
        try:
            print("🚀 Retrieving contexts in batch...")
            retrieved_contexts = vector_db.query_batch(
                queries=[ex["question"] for ex in test_examples],
                n_results=vdb_cfg["retrieval_count"],
                use_reranking=vdb_cfg["use_reranking"],
            )
            print(f"✅ Retrieved contexts for {len(retrieved_contexts)} questions")
        except Exception as e:
            print(f"⚠️ Context retrieval failed, continuing without RAG: {e}")
            retrieved_contexts = [[] for _ in test_examples]

    # Generate answers and write jsonl
    print(f"✍️ Generating and saving answers to: {output_path}")
    
    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, example in enumerate(test_examples):
            # Get retrieved context for this question
            context = retrieved_contexts[idx] if idx < len(retrieved_contexts) else []
            
            # Build messages for Llama chat template
            messages = build_llama_prompt(example["question"], context)
            
            # Generate answer
            generated_answer = generate_answer(model, tokenizer, messages)
            
            # Prepare output record
            record = {
                "question": example["question"],
                "generated_answer": generated_answer,
                "ground_truth_answer": example.get("answer", ""),
                "context_used": context
            }
            
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            
            # Progress indicator
            if (idx + 1) % 10 == 0:
                print(f"   Processed {idx + 1}/{len(test_examples)} questions")

    print(f"✅ Inference complete. Results saved to: {output_path}")


if __name__ == "__main__":
    main()