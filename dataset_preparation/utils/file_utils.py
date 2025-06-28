"""
Utility functions for file operations and data processing in Dataset Preparation
"""
import os
import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

def save_jsonl(data: List[Dict], path: str) -> bool:
    """Save data in JSONL format"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                json.dump(item, f, ensure_ascii=False)
                f.write('\n')
        logger.debug(f"Saved {len(data)} items to {path}")
        return True
    except Exception as e:
        logger.error(f"Error saving JSONL to {path}: {e}")
        return False

def load_jsonl(path: str) -> List[Dict]:
    """Load data from JSONL format"""
    data = []
    try:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line.strip()))
            logger.debug(f"Loaded {len(data)} items from {path}")
    except Exception as e:
        logger.error(f"Error loading JSONL from {path}: {e}")
    return data

def save_json(data: Dict, path: str) -> bool:
    """Save data in JSON format"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug(f"Saved JSON to {path}")
        return True
    except Exception as e:
        logger.error(f"Error saving JSON to {path}: {e}")
        return False

def load_json(path: str) -> Dict:
    """Load data from JSON format"""
    try:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.debug(f"Loaded JSON from {path}")
            return data
    except Exception as e:
        logger.error(f"Error loading JSON from {path}: {e}")
    return {}

def get_law_name_from_path(law_path: str) -> str:
    """Extract law name from file path"""
    return os.path.splitext(os.path.basename(law_path))[0]

def get_processed_path(agent_name: str, law_name: str, file_type: str = "json") -> str:
    """Generate path for processed data"""
    from dataset_preparation.config.settings import PROCESSED_DATA_DIR
    return str(PROCESSED_DATA_DIR / agent_name / f"{law_name}.{file_type}")

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep legal punctuation
    text = re.sub(r'[^\w\s\.\,\;\:\(\)\-\[\]]', '', text)
    return text.strip()

def extract_section_number(section_id: str) -> float:
    """Extract numeric part of section ID for sorting"""
    try:
        # Extract number part (handle cases like "15A", "2B", etc.)
        match = re.match(r'(\d+)', section_id)
        if match:
            return float(match.group(1))
        return float('inf')  # Put non-numeric sections at end
    except:
        return float('inf')

def ensure_directory_exists(path: str) -> None:
    """Ensure directory exists, create if it doesn't"""
    os.makedirs(path, exist_ok=True)

def get_file_size_mb(file_path: str) -> float:
    """Get file size in MB"""
    try:
        size_bytes = os.path.getsize(file_path)
        return size_bytes / (1024 * 1024)
    except:
        return 0.0

def count_lines_in_file(file_path: str) -> int:
    """Count lines in a file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except:
        return 0 