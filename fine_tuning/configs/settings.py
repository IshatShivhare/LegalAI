"""
Configuration settings for Dataset Conversion
"""
from pathlib import Path

# === Directory Structure ===
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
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

# === Vector Database Configuration ===
VECTOR_DB_CONFIG = {
    "use_reranking": True,
    "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "retrieval_count": 3,
    "enable_context_retrieval": True
}

# === Dataset Formatting Configuration ===
FORMATTING_CONFIG = {
    "context_format": {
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
    "max_workers": 1,
    "error_handling": "continue",
    "logging_level": "INFO",
    "paraphrased_sample_size": 1300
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

def get_dataset_config():
    """Get dataset configuration"""
    return DATASET_CONFIG.copy()