"""
Multi-model inference script.

Usage:
    python infer_model.py --model llama
    python infer_model.py --model qwen
    python infer_model.py --model mistral

Replaces the old --model_name and --hub_model_id arguments with a single
--model key that loads config from YAML and instantiates the correct handler.
"""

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
from fine_tuning.utils.config_loader import load_model_config
from fine_tuning.utils.formatting import build_messages
from fine_tuning.models import get_handler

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


def main():
    import argparse

    # 1. Parse args and load config
    parser = argparse.ArgumentParser(description="Run inference with a fine-tuned model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model key (e.g., llama, qwen, mistral)",
    )
    args = parser.parse_args()

    config = load_model_config(args.model)

    # 2. Paths — data/ folder stays exactly as today, results/ organized by model key
    base_dir = Path(__file__).resolve().parent.parent
    test_file = base_dir / "data" / "test.jsonl"
    answers_dir = base_dir / "results" / args.model
    answers_dir.mkdir(parents=True, exist_ok=True)
    output_path = answers_dir / "predictions.jsonl"

    # 3. Vector DB setup — copy exactly from original script, no changes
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

    # 4. HF token auth — copy exactly from original script, including all print statements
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

    # 5. Load tokenizer and model via handler
    print("🔄 Loading base model and tokenizer...", file=sys.stderr)
    handler = get_handler(args.model, config)
    tokenizer = handler.get_tokenizer(auth_token=auth_token, mode="infer")
    base_model = handler.get_model(auth_token=auth_token, mode="infer")

    print("🔄 Attaching LoRA adapter from Hugging Face Hub...", file=sys.stderr)
    model = PeftModel.from_pretrained(base_model, config["hub_model_id"], token=auth_token)
    model.eval()

    # 6. Read test.jsonl — copy exactly from original script
    #    Note: original Llama infer script opens directly without an exists() guard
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

    # 7. Batch context retrieval — copy exactly from original script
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

    # 8. Generation loop
    print(f"✍️ Generating and saving answers to: {output_path}")

    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, example in enumerate(test_examples):
            # Get retrieved context for this question
            context = retrieved_contexts[idx] if idx < len(retrieved_contexts) else []

            # Build messages using shared utility
            messages = build_messages(example["question"], context, mode="infer")

            # Generate answer via handler (model-specific extraction)
            generated_answer = handler.generate_answer(
                model, tokenizer, messages, config["generation"]
            )

            # Prepare output record — identical to original format
            record = {
                "question": example["question"],
                "generated_answer": generated_answer,
                "ground_truth_answer": example.get("answer", ""),
                "context_used": context,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            # Progress indicator — every 10 items (matching original Llama script)
            if (idx + 1) % 10 == 0:
                print(f"   Processed {idx + 1}/{len(test_examples)} questions")

    print(f"✅ Inference complete. Results saved to: {output_path}")


if __name__ == "__main__":
    main()