import os
import json
import sys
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
    get_processing_settings
)

def format_example(example, file_type, retrieved_context=None):
    """Format example with optional retrieved context using configuration"""
    
    formatting_config = get_formatting_settings()
    
    # Get base context from the example
    base_context = []
    
    # Add exact section texts if available
    if "exact_section_texts" in example and example["exact_section_texts"]:
        base_context.extend(example["exact_section_texts"])
    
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
    """Load and convert dataset with optional vector DB context retrieval"""
    all_data = []
    
    # Get configuration
    vector_db_config = get_vector_db_settings()
    processing_config = get_processing_settings()
    dataset_paths = get_dataset_paths()
    
    # Initialize vector DB if available and enabled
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
            print("📋 Proceeding without context retrieval")
            vector_db = None
    elif not VECTOR_DB_AVAILABLE:
        print("📋 Vector database not available, proceeding without context retrieval")
        vector_db = None

    for filename in os.listdir(dataset_paths["input_dir"]):
        if filename.endswith(".json"):
            file_path = dataset_paths["input_dir"] / filename
            file_type = filename.replace(".json", "")
            
            print(f"📖 Processing {filename}...")

            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for i, ex in enumerate(data):
                retrieved_context = None
                
                # Try to retrieve relevant context from vector DB
                if (vector_db and 
                    ex.get("question") and 
                    vector_db_config["enable_context_retrieval"] and
                    VECTOR_DB_AVAILABLE):
                    try:
                        # Use the question to retrieve relevant sections
                        query = ex["question"]
                        retrieved_sections = vector_db.query(
                            query=query,
                            n_results=vector_db_config["retrieval_count"],
                            use_reranking=vector_db_config["use_reranking"]
                        )
                        
                        if retrieved_sections:
                            retrieved_context = retrieved_sections
                            print(f"  📎 Retrieved {len(retrieved_sections)} relevant sections for example {i+1}")
                        else:
                            print(f"  ℹ️ No relevant sections found for example {i+1}")
                            
                    except Exception as e:
                        print(f"  ⚠️ Error retrieving context for example {i+1}: {e}")
                        if processing_config["error_handling"] == "stop":
                            raise
                
                formatted = format_example(ex, file_type, retrieved_context)
                all_data.append(formatted)
                
                # Progress indicator
                if (i + 1) % processing_config["progress_interval"] == 0:
                    print(f"  ✅ Processed {i + 1}/{len(data)} examples")

    return all_data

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
