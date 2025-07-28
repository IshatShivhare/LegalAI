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
        
        print(f"🔍 Verifying {len(qna_list)} Q&A pairs")
        verified_pairs = []

        for i, qna in enumerate(qna_list, 1):
            print(f"🔄 Verifying Q&A {i}/{len(qna_list)}")
            
            question = qna["question"].split("Question:")[-1].strip()
            answer = qna["answer"]

            # Combine question and answer for a single query
            combined_query = f"{question} {answer}"
            related_sections = self.vector_db.query(combined_query, n_results=3)

            # Build context only from retrieved vector DB chunks
            verification_context = ""
            for rel_sec in related_sections:
                if 'related_schedules' in rel_sec and rel_sec['related_schedules']:
                    verification_context += "\n\nRelated Schedules:\n"
                    for sched in rel_sec['related_schedules']:
                        verification_context += f"- {sched.get('title', 'N/A')}: {sched.get('text', '')[:500]}...\n"
            if related_sections:
                verification_context += "\n\nAdditional Context (from vector DB):\n"
                for rel_sec in related_sections:
                    verification_context += f"{rel_sec['text'][:1000]}\n"

            verified_qna = self._verify_with_llm(question, answer, verification_context, qna.get("input", question))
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
            f"Verify this legal Q&A for accuracy. If the answer is not correct according to the provided context, provide the corrected answer.\n"
            f"Use ONLY the provided legal context below. If the answer cannot be verified or justified from the context, set 'verifiable' to false. Do NOT hallucinate or make up information.\n"
            f"Return ONLY a JSON object: {{\"is_valid\": true/false, \"verifiable\": true/false, \"corrected_answer\": \"...\"}}.\n"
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
            verifiable = result.get("verifiable", None)
            if final_answer and len(final_answer.strip()) > 10:
                return {
                    "question": question,
                    "corrected_answer": final_answer,
                    "verifiable": verifiable
                }
        except Exception as e:
            print(f"⚠️ Verification failed for question: {question[:50]}... Error: {e}")
            # Keep original if verification fails
            return {
                "question": question,
                "corrected_answer": answer,
                "verifiable": None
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