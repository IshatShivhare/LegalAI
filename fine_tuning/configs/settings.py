"""
Configuration settings for the Fine-Tuning Component
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# === Directory Structure ===
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "fine_tuning" / "models"
DATASET_DIR = DATA_DIR / "dataset"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
FINE_TUNING_DATA_DIR = PROJECT_ROOT / "fine_tuning" / "data"

# === Dataset Configuration ===
DATASET_CONFIG = {
    "input_dir": DATASET_DIR,
    "output_dir": FINE_TUNING_DATA_DIR,
    "train_file": "train.jsonl",
    "val_file": "val.jsonl",
    "test_split_ratio": 0.1,
    "random_seed": 42
}

# === Model Configuration ===
MODELS_CONFIG = {
    "mistral_7b": {
        "base_model_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "new_model_name": "mistral-7b-instruct-custom-finetuned"
    },
    "llama3_8b": {
        "base_model_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "new_model_name": "llama-3-8b-instruct-custom-finetuned"
    },
    "gpt_oss_20b": {
        "base_model_id": "pos-gpt/gpt-oss-20b",
        "new_model_name": "gpt-oss-20b-custom-finetuned"
    }
}


# === Vector Database Configuration ===
VECTOR_DB_CONFIG = {
    "use_reranking": True,
    "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "retrieval_count": 3,
    "max_context_length": 1000,  # Max characters per retrieved section
    "enable_context_retrieval": True
}

# === Dataset Formatting Configuration ===
FORMATTING_CONFIG = {
    "prompt_template": {
        "context_section": "### Context:\n{context}\n\n",
        "human_section": "### Human:\n{question}\n\n",
        "instruction": "Use the given context if useful, otherwise answer the question based on your knowledge."
    },
    "response_template": {
        "thinking_process": "**Thinking Process:**\n{thinking}\n\n",
        "final_answer": "**Final Answer:**\n{answer}"
    },
    "context_format": {
        "section_prefix": "Section {section_id} of {act}: ",
        "text_truncate_length": 500,
        "separator": "\n\n"
    }
}

# === File Type Specific Configurations ===
FILE_TYPE_CONFIG = {
    "multi-hop": {
        "include_thinking": True,
        "context_importance": "high"
    },
    "cross-acts": {
        "include_thinking": True,
        "context_importance": "high"
    },
    "foundation": {
        "include_thinking": False,
        "context_importance": "medium"
    },
    "scenario-based": {
        "include_thinking": False,
        "context_importance": "medium"
    },
    "out-of-context": {
        "include_thinking": False,
        "context_importance": "low"
    },
    "paraphrased": {
        "include_thinking": False,
        "context_importance": "medium"
    }
}

# === Processing Configuration ===
PROCESSING_CONFIG = {
    "batch_size": 100,
    "progress_interval": 100,
    "max_workers": 1,  # Set to 1 for sequential processing to avoid vector DB conflicts
    "error_handling": "continue",  # Options: "continue", "stop", "log_only"
    "logging_level": "INFO",
    "paraphrased_sample_size": 1300  # Number of random samples to take from paraphrased.json. Set to None to use all.
}

# === Utility Functions ===
def get_dataset_paths():
    """Get dataset-related paths"""
    return {
        "input_dir": DATASET_CONFIG["input_dir"],
        "output_dir": DATASET_CONFIG["output_dir"],
        "train_file": DATASET_CONFIG["output_dir"] / DATASET_CONFIG["train_file"],
        "val_file": DATASET_CONFIG["output_dir"] / DATASET_CONFIG["val_file"]
    }

def get_model_config(model_name: str):
    """Get model configuration and paths for a specific model."""
    if model_name not in MODELS_CONFIG:
        raise ValueError(f"Model '{model_name}' not configured in settings.py. Available models: {list(MODELS_CONFIG.keys())}")
    
    config = MODELS_CONFIG[model_name]
    return {
        "base_model_id": config["base_model_id"],
        "new_model_name": config["new_model_name"],
        "output_dir": MODELS_DIR / config["new_model_name"]
    }

def get_vector_db_settings():
    """Get vector database settings"""
    return VECTOR_DB_CONFIG.copy()

def get_formatting_settings():
    """Get formatting settings"""
    return FORMATTING_CONFIG.copy()

def get_file_type_settings(file_type: str):
    """Get settings for a specific file type"""
    return FILE_TYPE_CONFIG.get(file_type, FILE_TYPE_CONFIG["foundation"])

def get_processing_settings():
    """Get processing settings"""
    return PROCESSING_CONFIG.copy()

def get_model_settings():
    """Get model configuration"""
    return MODELS_CONFIG.copy()

def get_dataset_config():
    return DATASET_CONFIG.copy()