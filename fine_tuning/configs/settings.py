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
    "grounding": {
        "include_thinking": False,
        "context_importance": "medium"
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
    "logging_level": "INFO"
}

# === Fine-tuning Model Configuration ===
MODEL_CONFIG = {
    "base_model": "microsoft/DialoGPT-medium",  # Example base model
    "max_length": 512,
    "temperature": 0.7,
    "learning_rate": 5e-5,
    "batch_size": 4,
    "epochs": 3,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 100,
    "weight_decay": 0.01
}

# === Training Configuration ===
TRAINING_CONFIG = {
    "output_dir": FINE_TUNING_DATA_DIR / "models",
    "logging_dir": PROJECT_ROOT / "fine_tuning" / "logs",
    "evaluation_strategy": "steps",
    "eval_steps": 500,
    "save_steps": 1000,
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss"
}

# Ensure directories exist
for directory in [FINE_TUNING_DATA_DIR, TRAINING_CONFIG["output_dir"], TRAINING_CONFIG["logging_dir"]]:
    directory.mkdir(parents=True, exist_ok=True)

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

def get_model_settings():
    """Get model configuration"""
    return MODEL_CONFIG.copy()

def get_training_settings():
    """Get training configuration"""
    return TRAINING_CONFIG.copy()
