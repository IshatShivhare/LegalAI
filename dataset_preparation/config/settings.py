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
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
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
LOGS_DIR = PROJECT_ROOT / "logs"

# === Processing Configuration ===
EXTRACTOR_CONFIG = {
    "max_chunk_size": 15000,
    "overlap_size": 3000,
    "rate_limit_delay": 1.0
}

QNA_GENERATOR_CONFIG = {
    "questions_per_section": 5,
    "max_context_length": 4000,
    "temperature": 0.3,
    "max_tokens": 5000
}

VERIFIER_CONFIG = {
    "temperature": 0.1,
    "max_tokens": 1500
}

PARAPHRASER_CONFIG = {
    "paraphrases_per_question": 3,
    "temperature": 0.4,
    "max_tokens": 1000,
    "similarity_threshold": 0.85
}

# === Logging Configuration ===
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": LOGS_DIR / "dataset_preparation.log"
}

# === LLM Configuration ===
LLM_CONFIG = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": OPENROUTER_API_KEY,
        "headers": {
            "HTTP-Referer": YOUR_SITE_URL,
            "X-Title": YOUR_SITE_NAME
        }
    },
    "gemini": {
        "api_key": GEMINI_API_KEY
    }
}

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASET_DIR, 
                 VECTOR_DB_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True) 