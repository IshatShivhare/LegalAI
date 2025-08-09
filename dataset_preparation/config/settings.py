"""
Configuration settings for the Dataset Preparation Component
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

# === API Keys ===
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_KEY2 = os.getenv("GEMINI_API_KEY2")
GEMINI_API_KEY3 = os.getenv("GEMINI_API_KEY3")
YOUR_SITE_URL = os.getenv("YOUR_SITE_URL", "<YOUR_SITE_URL>")
YOUR_SITE_NAME = os.getenv("YOUR_SITE_NAME", "<YOUR_SITE_NAME>")

# === Model Configuration ===
MODEL_NAME = 'all-MiniLM-L6-v2'
EMBEDDING_MODEL = SentenceTransformer(MODEL_NAME)

# === Directory Structure ===
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_DIR = DATA_DIR / "dataset"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# === Processing Configuration ===
EXTRACTOR_CONFIG = {
    "max_chunk_size": 15000,
    "overlap_size": 3000,
    "rate_limit_delay": 1.0
}

QNA_GENERATOR_CONFIG = {
    "max_context_length": 4000,
    "temperature": 0.3,
    "max_tokens": 5000
}

VERIFIER_CONFIG = {
    "max_batch_size": 250000,
    "temperature": 0.1,
    "max_tokens": 1500,
    "max_qna_per_batch": 10
}

PARAPHRASER_CONFIG = {
    "paraphrases_per_question": 3,
    "temperature": 0.5,
    "max_tokens": 7500,
    "similarity_threshold": 0.9,
    "batch_token_limit": 100000,
    "max_questions_per_batch": 12,
    "retry_delay": 2.0,
    "retry_attempts": 3,              
    "chunk_size": 50,              
    "max_tokens_per_chunk": 30000
}


# === LLM Configuration ===
LLM_CONFIG = {
    "gemini": {
        "api_key": GEMINI_API_KEY,
        "api_key2": GEMINI_API_KEY2,
        "api_key3": GEMINI_API_KEY3
    }
}

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASET_DIR, 
                 VECTOR_DB_DIR]:
    directory.mkdir(parents=True, exist_ok=True) 