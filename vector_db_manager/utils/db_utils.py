"""
Utility functions for Vector Database operations
"""
import logging
import uuid
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

def generate_document_id(act_name: str, section_id: str) -> str:
    """Generate a unique document ID for vector database"""
    act_safe = act_name.replace(' ', '_')[:50]
    section_safe = str(section_id).replace(' ', '_')[:20]
    return f"{act_safe}_{section_safe}_{uuid.uuid4().hex[:8]}"

def validate_section_data(section: Dict) -> bool:
    """Validate section data before storing in vector database"""
    required_fields = ['act', 'section_id', 'title', 'text']
    
    if not isinstance(section, dict):
        return False
    
    for field in required_fields:
        if field not in section:
            return False
        if not isinstance(section[field], str):
            return False
    
    # Section must have actual content
    if not section['section_id'].strip() or not section['text'].strip():
        return False
    
    return True

def prepare_metadata(section: Dict) -> Dict:
    """Prepare metadata for vector database storage"""
    return {
        "act": section.get("act", ""),
        "section_id": str(section.get("section_id", "")),
        "title": section.get("title", ""),
        "text_length": len(section.get("text", "")),
        "metadata": section.get("metadata", ""),
    }

def filter_sections_by_quality(sections: List[Dict], min_length: int = 10) -> List[Dict]:
    """Filter sections based on quality criteria"""
    filtered = []
    for section in sections:
        text_content = section.get('text', '').strip()
        if text_content and len(text_content) >= min_length:
            filtered.append(section)
        else:
            logger.debug(f"Skipping section {section.get('section_id', 'unknown')}: insufficient content")
    
    return filtered

def get_collection_stats_summary(stats: Dict) -> str:
    """Generate a summary string from collection statistics"""
    return f"Total documents: {stats.get('total_documents', 0)}" 