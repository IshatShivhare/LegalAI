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
    """
    Format example with optional retrieved context in a structured format.
    Returns a dictionary with separate fields that can be used with any model.
    """
    
    formatting_config = get_formatting_settings()
    file_type_settings = get_file_type_settings(file_type)
    
    # Build context list from retrieved sections
    context_sections = []
    
    if retrieved_context:
        context_format = formatting_config["context_format"]
        for section in retrieved_context:
            section_info = {
                "section_id": section.get('section_id', 'N/A'),
                "act": section.get('act', 'N/A'),
                "text": section.get('text', '')[:context_format["text_truncate_length"]]
            }
            
            # Add truncation indicator if needed
            if len(section.get('text', '')) > context_format["text_truncate_length"]:
                section_info["text"] += "..."
            
            context_sections.append(section_info)
    
    # Extract question and answer
    question = example.get("question", "")
    answer = example.get("answer", "No answer available.")
    thinking_process = example.get("thinking_process", None)
    
    # Build the structured output
    formatted_data = {
        "question": question,
        "context": context_sections,
        "answer": answer,
        "file_type": file_type,
        "metadata": {
            "has_thinking_process": file_type_settings["include_thinking"] and thinking_process is not None,
            "context_importance": file_type_settings["context_importance"]
        }
    }
    
    # Add thinking process if available and configured
    if file_type_settings["include_thinking"] and thinking_process:
        formatted_data["thinking_process"] = thinking_process
    
    return formatted_data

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
    
    # Set random seed for reproducibility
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
        
        # Sample from paraphrased questions if configured
        if filename == "paraphrased.json":
            sample_size = processing_config.get("paraphrased_sample_size")
            if sample_size is not None and len(file_examples) > sample_size:
                print(f"   📊 Sampling {sample_size} random examples from {len(file_examples)} in {filename}...")
                file_examples = random.sample(file_examples, sample_size)
            else:
                print(f"   📊 Using all {len(file_examples)} examples from {filename}")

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
    dataset_config = get_dataset_config()
    
    # Ensure output directory exists
    dataset_paths["output_dir"].mkdir(parents=True, exist_ok=True)
    
    all_data = load_and_convert()

    print(f"\n📊 Total examples processed: {len(all_data)}")

    # Train/val split using configuration
    train_data, val_data = train_test_split(
        all_data, 
        test_size=dataset_config["test_split_ratio"], 
        random_state=dataset_config["random_seed"]
    )

    # Save to JSONL with structured format
    print(f"\n💾 Saving datasets...")
    with open(dataset_paths["train_file"], "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(dataset_paths["val_file"], "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n✅ Dataset conversion complete!")
    print(f"   📁 Training samples: {len(train_data)} → {dataset_paths['train_file']}")
    print(f"   📁 Validation samples: {len(val_data)} → {dataset_paths['val_file']}")
    print(f"   📂 Output directory: {dataset_paths['output_dir']}")
