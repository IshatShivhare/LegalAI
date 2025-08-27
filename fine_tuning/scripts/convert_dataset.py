import os
import json
import sys
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Try to import VectorDatabase with fallback
try:
    from vector_db_manager.core.vector_db import VectorDatabase
    VECTOR_DB_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Warning: Could not import VectorDatabase: {e}")
    print("📋 Proceeding without vector database functionality")
    VECTOR_DB_AVAILABLE = False
    # Create a dummy class for when vector DB is not available
    class VectorDatabase:
        def __init__(self, *args, **kwargs):
            pass
        def query(self, *args, **kwargs):
            return []

# Import configuration
from fine_tuning.configs.settings import (
    get_dataset_paths,
    get_vector_db_settings,
    get_formatting_settings,
    get_file_type_settings,
    get_processing_settings,
    get_dataset_config
)

def format_example(example, file_type, retrieved_context=None):
    """Format example with optional retrieved context using configuration"""
    
    formatting_config = get_formatting_settings()
    
    # Get base context from the example
    base_context = []
    
    # Add retrieved context from vector DB if available
    if retrieved_context:
        context_format = formatting_config["context_format"]
        for section in retrieved_context:
            section_prefix = context_format["section_prefix"].format(
                section_id=section.get('section_id', 'N/A'),
                act=section.get('act', 'N/A')
            )
            text_length = context_format["text_truncate_length"]
            section_text = section.get('text', '')[:text_length]
            if len(section.get('text', '')) > text_length:
                section_text += "..."
            
            context_text = f"{section_prefix}{section_text}"
            base_context.append(context_text)
    
    # If no context available, use a placeholder
    if not base_context:
        base_context = ["[No specific context available]"]
    
    context_format = formatting_config["context_format"]
    context = context_format["separator"].join(base_context)
    question = example["question"]
    answer = example.get("answer", "No answer available.")

    # Get file type specific settings
    file_type_settings = get_file_type_settings(file_type)
    
    # Build prompt using configuration templates
    prompt_template = formatting_config["prompt_template"]
    prompt = (
        prompt_template["context_section"].format(context=context) +
        prompt_template["human_section"].format(question=question) +
        prompt_template["instruction"]
    )
    
    # Build response using configuration templates
    response_template = formatting_config["response_template"]
    
    if file_type_settings["include_thinking"]:
        thinking = example.get("thinking_process", "Reasoning not provided.")
        response = (
            response_template["thinking_process"].format(thinking=thinking) +
            response_template["final_answer"].format(answer=answer)
        )
    else:
        response = response_template["final_answer"].format(answer=answer)

    return {
        "prompt": prompt,
        "response": response
    }

def load_and_convert(vector_db=None):
    """
    Load and convert dataset with optional context retrieval, processing one file at a time
    and randomly sampling from the paraphrased dataset.
    """
    all_formatted_data = []
    
    # Get configuration
    vector_db_config = get_vector_db_settings()
    processing_config = get_processing_settings()
    dataset_config = get_dataset_config()
    dataset_paths = get_dataset_paths()
    
    # --- ADDED: Use random_seed for reproducibility of sampling ---
    
    random.seed(dataset_config["random_seed"])
    
    # Initialize vector DB once at the start
    if (vector_db is None and 
        vector_db_config["enable_context_retrieval"] and 
        VECTOR_DB_AVAILABLE):
        try:
            print("🔄 Initializing vector database for context retrieval...")
            vector_db = VectorDatabase(
                use_reranking=vector_db_config["use_reranking"],
                cross_encoder_model=vector_db_config["cross_encoder_model"]
            )
            print("✅ Vector database initialized successfully")
        except Exception as e:
            print(f"⚠️ Warning: Could not initialize vector database: {e}")
            vector_db = None
    elif not VECTOR_DB_AVAILABLE:
        print("📋 Vector database not available, proceeding without context retrieval")
        vector_db = None

    # Loop through each file in the input directory
    input_files = [f for f in os.listdir(dataset_paths["input_dir"]) if f.endswith(".json")]
    
    for i, filename in enumerate(input_files):
        print(f"\n--- Processing File {i+1}/{len(input_files)}: {filename} ---")
        file_path = dataset_paths["input_dir"] / filename
        file_type = filename.replace(".json", "")
        
        with open(file_path, "r", encoding="utf-8") as f:
            file_examples = json.load(f)
        
        # --- START: LOGIC FOR SAMPLING PARAPHRASED QUESTIONS ---
        if filename == "paraphrased.json":
            sample_size = processing_config.get("paraphrased_sample_size")
            if sample_size is not None and len(file_examples) > sample_size:
                print(f"   Sampling {sample_size} random examples from {len(file_examples)} in {filename}...")
                file_examples = random.sample(file_examples, sample_size)
            else:
                print(f"  Using all {len(file_examples)} examples from {filename} (sample size not set or file is too small).")
        # --- END: LOGIC FOR SAMPLING PARAPHRASED QUESTIONS ---

        file_questions = [ex.get("question", "") for ex in file_examples]
        print(f"  🔍 Processing {len(file_examples)} examples for this file.")

        # Retrieve context for this file's batch of questions
        file_retrieved_contexts = [None] * len(file_examples)
        if vector_db and vector_db_config["enable_context_retrieval"] and file_questions:
            print(f"  🚀 Retrieving context for {len(file_questions)} questions...")
            try:
                file_retrieved_contexts = vector_db.query_batch(
                    queries=file_questions,
                    n_results=vector_db_config["retrieval_count"],
                    use_reranking=vector_db_config["use_reranking"]
                )
                print("    ✅ Batch context retrieval for file complete.")
            except Exception as e:
                print(f"    ⚠️ An error occurred during batch retrieval for this file: {e}")
                if processing_config["error_handling"] == "stop":
                    raise
        
        # Format all examples from this file with their pre-fetched context
        print(f"  📝 Formatting {len(file_examples)} examples...")
        for j, example in enumerate(file_examples):
            retrieved_context = file_retrieved_contexts[j]
            formatted = format_example(example, file_type, retrieved_context)
            all_formatted_data.append(formatted)
        
        print(f"  ✅ Finished processing {filename}.")

    return all_formatted_data

if __name__ == "__main__":
    print("🚀 Starting dataset conversion with vector DB context retrieval...")
    
    # Get configuration
    dataset_paths = get_dataset_paths()
    
    # Ensure output directory exists
    dataset_paths["output_dir"].mkdir(parents=True, exist_ok=True)
    
    all_data = load_and_convert()

    print(f"\n📊 Total examples processed: {len(all_data)}")

    # Train/val split using configuration
    test_split_ratio = 0.1  # This should come from config but keeping for now
    random_seed = 42  # This should come from config but keeping for now
    
    train_data, val_data = train_test_split(
        all_data, 
        test_size=test_split_ratio, 
        random_state=random_seed
    )

    # Save to JSONL
    with open(dataset_paths["train_file"], "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(dataset_paths["val_file"], "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Saved {len(train_data)} training samples to {dataset_paths['train_file']}")
    print(f"✅ Saved {len(val_data)} validation samples to {dataset_paths['val_file']}")
    print(f"📁 Output directory: {dataset_paths['output_dir']}")
