"""
Verifier Agent for validating Q&A accuracy
"""
import os
import json
from typing import List, Dict, Optional
from google import genai
from google.genai import types

from dataset_preparation.config.settings import VERIFIER_CONFIG, LLM_CONFIG
from dataset_preparation.utils.file_utils import save_jsonl, load_jsonl, get_processed_path, load_json
from vector_db_manager.core.vector_db import VectorDatabase

class VerifierAgent:
    """Verify Q&A accuracy with RAG support"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key"])
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all Q&A pairs for a law and verify them"""
        print(f"🔍 Verifying Q&A for {law_name}")
        
        # Check if already processed
        output_path = get_processed_path("verifier", law_name, "jsonl")
        if os.path.exists(output_path):
            print(f"📂 Loading existing verified data for {law_name}")
            return self.load_verified_data(law_name)
        
        # Load Q&A data from qna_generator
        qna_path = get_processed_path("qna_generator", law_name, "jsonl")
        if not os.path.exists(qna_path):
            print(f"❌ No Q&A data found for {law_name}. Run qna_generator first.")
            return []
        
        qna_list = load_jsonl(qna_path)
        if not qna_list:
            print(f"⚠️ No Q&A pairs found for {law_name}")
            return []
        
        # Load sections for context
        extractor_path = get_processed_path("extractor", law_name)
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        print(f"🔍 Verifying {len(qna_list)} Q&A pairs")
        verified_pairs = []

        for i, qna in enumerate(qna_list, 1):
            print(f"🔄 Verifying Q&A {i}/{len(qna_list)}")
            
            question = qna["input"].split("Question:")[-1].strip()
            answer = qna["output"]

            # Get additional context for verification
            related_sections = self.vector_db.query(question, n_results=2)
            verification_context = ""
            
            # Find relevant section for context
            for section in sections:
                if section.get('section_id') in qna["input"]:
                    verification_context = section['text'][:3000]
                    break
            
            # Add related schedules if available
            if related_sections:
                for rel_sec in related_sections:
                    if 'related_schedules' in rel_sec and rel_sec['related_schedules']:
                        verification_context += "\n\nRelated Schedules:\n"
                        for sched in rel_sec['related_schedules']:
                            verification_context += f"- {sched.get('title', 'N/A')}: {sched.get('text', '')[:500]}...\n"
            
            if related_sections:
                verification_context += "\n\nAdditional Context:\n"
                for rel_sec in related_sections[:1]:
                    verification_context += f"{rel_sec['text'][:1000]}\n"

            verified_qna = self._verify_with_llm(question, answer, verification_context, qna["input"])
            if verified_qna:
                verified_pairs.append(verified_qna)

        # Save verified data
        if verified_pairs:
            self.save_verified_data(law_name, verified_pairs)
            print(f"✅ Verified {len(verified_pairs)} Q&A pairs for {law_name}")
        
        return verified_pairs
    
    def _verify_with_llm(self, question: str, answer: str, context: str, original_input: str) -> Optional[Dict]:
        """Verify single Q&A with Gemini LLM"""
        prompt = (
            f"Verify this legal Q&A for accuracy. If incorrect, provide the corrected answer.\n"
            f"Return ONLY a JSON object: {{\"is_valid\": true/false, \"corrected_answer\": \"...\", \"explanation\": \"...\"}}\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            f"Legal Context:\n{context}"
        )
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=VERIFIER_CONFIG["temperature"])
            )
            response_text = response.text.strip() if hasattr(response, 'text') else ""
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```", 1)[0]
            result = json.loads(response_text)
            final_answer = result.get("corrected_answer", answer) if not result.get("is_valid", True) else answer
            if final_answer and len(final_answer.strip()) > 10:
                return {
                    "input": original_input,
                    "output": final_answer
                }
        except Exception as e:
            print(f"⚠️ Verification failed for question: {question[:50]}... Error: {e}")
            # Keep original if verification fails
            return {
                "input": original_input,
                "output": answer
            }
        return None
    
    def save_verified_data(self, law_name: str, verified_qnas: List[Dict]) -> bool:
        """Save verified Q&A data to file"""
        output_path = get_processed_path("verifier", law_name, "jsonl")
        return save_jsonl(verified_qnas, output_path)
    
    def load_verified_data(self, law_name: str) -> List[Dict]:
        """Load previously verified Q&A data"""
        output_path = get_processed_path("verifier", law_name, "jsonl")
        data = load_jsonl(output_path)
        print(f"📂 Loaded {len(data)} verified Q&A pairs from {output_path}")
        return data 