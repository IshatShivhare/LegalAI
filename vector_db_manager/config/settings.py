"""
Configuration settings for the Vector Database Manager Component
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# === Model Configuration ===
MODEL_NAME = 'all-MiniLM-L6-v2'

# === Directory Structure ===
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# === Vector Database Configuration ===
VECTOR_DB_CONFIG = {
    "collection_name": "law_sections",
    "batch_size": 100,
    "n_results": 3
}

# Maximum document length for vector DB chunking
MAX_DOC_LENGTH = 2000

# Ensure directories exist
for directory in [DATA_DIR, VECTOR_DB_DIR]:
    directory.mkdir(parents=True, exist_ok=True) 