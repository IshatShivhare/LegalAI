"""
Q&A Generator Agent for creating training data
"""
import os
import json
import logging
from typing import List, Dict, Optional
from openai import OpenAI

from dataset_preparation.config.settings import QNA_GENERATOR_CONFIG, LLM_CONFIG
from dataset_preparation.utils.file_utils import save_jsonl, load_jsonl, get_processed_path, load_json
from vector_db_manager.core.vector_db import VectorDatabase

logger = logging.getLogger(__name__)

class QnAGeneratorAgent:
    """Generate Q&A with RAG context"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
        self.client = OpenAI(
            base_url=LLM_CONFIG["openrouter"]["base_url"],
            api_key=LLM_CONFIG["openrouter"]["api_key"]
        )
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all sections for a law and generate Q&A pairs"""
        logger.info(f"🤖 Generating Q&A for {law_name}")
        
        # Check if already processed
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        if os.path.exists(output_path):
            logger.info(f"📂 Loading existing Q&A data for {law_name}")
            return self.load_qna_data(law_name)
        
        # Load sections from extractor
        extractor_path = get_processed_path("extractor", law_name)
        if not os.path.exists(extractor_path):
            logger.error(f"❌ No extracted data found for {law_name}. Run extractor first.")
            return []
        
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        if not sections:
            logger.warning(f"⚠️ No sections found for {law_name}")
            return []
        
        logger.info(f"📄 Processing {len(sections)} sections for Q&A generation")
        
        all_qnas = []
        for i, section in enumerate(sections, 1):
            logger.info(f"🔄 Processing section {i}/{len(sections)}: {section.get('section_id', 'N/A')}")
            
            # Skip sections with insufficient content
            if not section.get('text') or len(section['text'].strip()) < 20:
                logger.info("⏭️ Skipping section with insufficient content")
                continue
            
            qna_list = self.process_section(section)
            if qna_list:
                all_qnas.extend(qna_list)
                logger.info(f"✅ Generated {len(qna_list)} Q&A pairs for section {section.get('section_id', 'N/A')}")
        
        # Save Q&A data
        if all_qnas:
            self.save_qna_data(law_name, all_qnas)
            logger.info(f"✅ Generated total {len(all_qnas)} Q&A pairs for {law_name}")
        
        return all_qnas
    
    def process_section(self, section: Dict) -> List[Dict]:
        """Generate Q&A for a single section"""
        logger.info(f"🤖 Generating Q&A for section {section.get('section_id', 'unknown')}")
        
        # Get related sections using RAG
        related_sections = self.vector_db.query(
            f"{section['title']} {section['text'][:500]}", 
            n_results=2
        )
        
        # Build context with related sections
        context = f"Primary Section:\n{section['text'][:3000]}\n\n"
        if related_sections:
            context += "Related Sections:\n"
            for rel_sec in related_sections:
                if rel_sec['section_id'] != section.get('section_id'):
                    context += f"- {rel_sec['title']}: {rel_sec['text'][:500]}...\n"
        
        prompt = (
            f"You are a legal expert creating training data. Based on the following content from "
            f"Act: '{section['act']}', Section: '{section['section_id']} - {section['title']}', generate 5-7 real-life or factual-based legal questions "
            f"that practitioners or laymen might ask, with accurate answers.\n\n"
            f"Return ONLY a valid JSON array: [{{\"question\": \"...\", \"answer\": \"...\"}}, ...]\n\n"
            f"Context:\n{context}"
        )

        try:
            response = self.client.chat.completions.create(
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=QNA_GENERATOR_CONFIG["temperature"],
                max_tokens=QNA_GENERATOR_CONFIG["max_tokens"]
            )

            response_text = response.choices[0].message.content.strip()
            
            # Clean response and extract JSON
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            raw_qnas = json.loads(response_text)
            
            if not isinstance(raw_qnas, list):
                raw_qnas = [raw_qnas]
            
            sft_qnas = []
            for item in raw_qnas:
                if 'question' in item and 'answer' in item and len(item['answer'].strip()) > 10:
                    sft_qnas.append({
                        "input": f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nContext:\n{section['text'][:4000]}\n\nQuestion: {item['question']}",
                        "output": item["answer"]
                    })
            
            logger.info(f"✅ Generated {len(sft_qnas)} Q&A pairs")
            return sft_qnas
            
        except Exception as e:
            logger.error(f"⚠️ Q&A generation failed: {e}")
            return []
    
    def save_qna_data(self, law_name: str, qnas: List[Dict]) -> bool:
        """Save Q&A data to file"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        return save_jsonl(qnas, output_path)
    
    def load_qna_data(self, law_name: str) -> List[Dict]:
        """Load previously generated Q&A data"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        data = load_jsonl(output_path)
        logger.info(f"📂 Loaded {len(data)} Q&A pairs from {output_path}")
        return data 