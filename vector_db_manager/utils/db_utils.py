"""
Utility functions for Vector Database operations
"""
import uuid
from typing import List, Dict, Optional
from pathlib import Path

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
            pass  # Skip section silently
    
    return filtered

def get_collection_stats_summary(stats: Dict) -> str:
    """Generate a summary string from collection statistics"""
    base_summary = f"Total documents: {stats.get('total_documents', 0)}"
    
    if stats.get('reranking_enabled'):
        model_name = stats.get('cross_encoder_model', 'Unknown')
        base_summary += f" | Reranking: ✅ ({model_name})"
    else:
        base_summary += " | Reranking: ❌"
    
    return base_summary

def analyze_reranking_impact(sections: List[Dict]) -> Dict:
    """Analyze the impact of reranking on section ordering"""
    if not sections or len(sections) < 2:
        return {"reranking_applied": False, "impact": "insufficient_data"}
    
    # Check if reranking scores are present
    has_rerank_scores = all('rerank_score' in section for section in sections)
    has_similarity_scores = all('similarity_score' in section for section in sections)
    
    if not (has_rerank_scores and has_similarity_scores):
        return {"reranking_applied": False, "impact": "missing_scores"}
    
    # Compare original similarity order vs reranked order
    similarity_order = sorted(sections, key=lambda x: x['similarity_score'], reverse=True)
    rerank_order = sorted(sections, key=lambda x: x['rerank_score'], reverse=True)
    
    # Check if order changed
    similarity_ids = [s.get('section_id', '') for s in similarity_order]
    rerank_ids = [s.get('section_id', '') for s in rerank_order]
    
    order_changed = similarity_ids != rerank_ids
    
    # Calculate score differences
    avg_similarity = sum(s['similarity_score'] for s in sections) / len(sections)
    avg_rerank = sum(s['rerank_score'] for s in sections) / len(sections)
    
    return {
        "reranking_applied": True,
        "order_changed": order_changed,
        "avg_similarity_score": round(avg_similarity, 4),
        "avg_rerank_score": round(avg_rerank, 4),
        "sections_analyzed": len(sections)
    }