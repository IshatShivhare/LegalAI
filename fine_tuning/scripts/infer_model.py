import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from fine_tuning.configs.settings import (
    get_dataset_paths,
    get_vector_db_settings,
    get_formatting_settings,
)

# Try to import VectorDatabase with graceful fallback
try:
    from vector_db_manager.core.vector_db import VectorDatabase
    VECTOR_DB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Warning: Could not import VectorDatabase: {e}")
    VECTOR_DB_AVAILABLE = False
    class VectorDatabase:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass
        def query(self, *args, **kwargs):
            return []
        def query_batch(self, *args, **kwargs):
            return [[]]


def build_prompt(question: str, retrieved_context: Optional[List[Dict]]) -> str:
    formatting_config = get_formatting_settings()

    base_context: List[str] = []
    if retrieved_context:
        context_format = formatting_config["context_format"]
        for section in retrieved_context:
            section_prefix = context_format["section_prefix"].format(
                section_id=section.get("section_id", "N/A"),
                act=section.get("act", "N/A"),
            )
            text_length = context_format["text_truncate_length"]
            section_text = section.get("text", "")[:text_length]
            if len(section.get("text", "")) > text_length:
                section_text += "..."
            base_context.append(f"{section_prefix}{section_text}")

    if not base_context:
        base_context = ["[No specific context available]"]

    ctx_format = formatting_config["context_format"]
    context_str = ctx_format["separator"].join(base_context)

    prompt_template = formatting_config["prompt_template"]
    prompt = (
        prompt_template["context_section"].format(context=context_str)
        + prompt_template["human_section"].format(question=question)
        + prompt_template["instruction"]
    )
    return prompt


def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
):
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
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Return only the portion after the prompt
    return full_text[len(prompt):].strip()


def main():
    # Configuration
    # Use directory relative to this file: .../fine_tuning
    base_dir = Path(__file__).resolve().parent.parent
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    hub_model_id = "IshatShivhare/llama3-8b-ins-lora-legalai"

    # Input/Output paths
    test_file = base_dir / "data" / "test.jsonl"
    hub_folder_name = hub_model_id.split("/")[-1]
    answers_dir = base_dir / "models" / "answers" / hub_folder_name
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

    # Load tokenizer and base model, then attach LoRA weights
    print("🔄 Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    print("🔄 Attaching LoRA adapter from Hugging Face Hub...")
    model = PeftModel.from_pretrained(base_model, hub_model_id)
    model.eval()

    # Read test.jsonl
    print(f"📖 Reading test file: {test_file}")
    questions: List[Dict] = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            # Support both keys: "question" or "prompt/response" style
            if "question" in obj:
                questions.append({"question": obj["question"]})
            elif "prompt" in obj:
                questions.append({"question": obj["prompt"]})

    print(f"🧪 Total questions: {len(questions)}")

    # Prepare batch retrieval if available
    retrieved_contexts: List[List[Dict]] = [[] for _ in questions]
    if use_context and questions:
        try:
            print("🚀 Retrieving contexts in batch...")
            retrieved_contexts = vector_db.query_batch(
                queries=[q["question"] for q in questions],
                n_results=vdb_cfg["retrieval_count"],
                use_reranking=vdb_cfg["use_reranking"],
            )
        except Exception as e:
            print(f"⚠️ Context retrieval failed, continuing without RAG: {e}")
            retrieved_contexts = [[] for _ in questions]

    # Generate answers and write jsonl
    print(f"✍️ Generating and saving answers to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, q in enumerate(questions):
            context = retrieved_contexts[idx] if idx < len(retrieved_contexts) else []
            prompt = build_prompt(q["question"], context)
            answer_text = generate_answer(model, tokenizer, prompt)
            record = {
                "question": q["question"],
                "prompt": prompt,
                "answer": answer_text,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("✅ Inference complete.")


if __name__ == "__main__":
    main()


