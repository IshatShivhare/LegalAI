"""
Verifier Agent for validating Q&A accuracy with batch processing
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
    """Verify Q&A accuracy with RAG support using batch processing"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key"])
        self.max_batch_size = VERIFIER_CONFIG["max_batch_size"]  # Maximum characters per batch
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all Q&A pairs for a law and verify them in batches"""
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
        
        print(f"🔍 Preparing to verify {len(qna_list)} Q&A pairs in batches")
        
        # Prepare Q&A pairs with context
        prepared_qnas = self._prepare_qnas_with_context(qna_list)
        
        # Create batches
        batches = self._create_batches(prepared_qnas)
        print(f"📦 Created {len(batches)} batches for processing")
        
        # Process batches
        verified_pairs = []
        for batch_idx, batch in enumerate(batches, 1):
            print(f"🔄 Processing batch {batch_idx}/{len(batches)} ({len(batch)} Q&A pairs)")
            batch_results = self._verify_batch_with_llm(batch)
            if batch_results:
                verified_pairs.extend(batch_results)
                print(f"✅ Batch {batch_idx} processed successfully")
            else:
                print(f"❌ Batch {batch_idx} failed to process")
        
        # Save verified data
        if verified_pairs:
            self.save_verified_data(law_name, verified_pairs)
            print(f"✅ Verified {len(verified_pairs)} Q&A pairs for {law_name}")
        
        return verified_pairs
    
    def _prepare_qnas_with_context(self, qna_list: List[Dict]) -> List[Dict]:
        """Prepare Q&A pairs with their verification context"""
        prepared_qnas = []
        
        for i, qna in enumerate(qna_list, 1):
            print(f"🔄 Preparing Q&A {i}/{len(qna_list)}")
            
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
            
            prepared_qnas.append({
                "question": question,
                "answer": answer,
                "context": verification_context,
                "original_input": qna.get("input", question)
            })
        
        return prepared_qnas
    
    def _create_batches(self, prepared_qnas: List[Dict]) -> List[List[Dict]]:
        """Create smart batches ensuring complete Q&A units and optimal size utilization"""
        batches = []
        current_batch = []
        current_batch_size = 0
        
        # Base prompt size (approximate)
        base_prompt_size = len(self._get_base_prompt())
        max_qna_per_batch = VERIFIER_CONFIG.get("max_qna_per_batch", 10)
        
        for qna in prepared_qnas:
            # Calculate size of this Q&A unit
            qna_text = f"Question: {qna['question']}\nAnswer: {qna['answer']}\nContext: {qna['context']}\n\n"
            qna_size = len(qna_text)
            
            # Check multiple conditions for starting a new batch
            estimated_total_size = base_prompt_size + current_batch_size + qna_size
            would_exceed_size = estimated_total_size > self.max_batch_size
            would_exceed_count = len(current_batch) >= max_qna_per_batch
            
            # Start new batch if any condition is met
            if (would_exceed_size or would_exceed_count) and current_batch:
                batches.append(current_batch)
                current_batch = [qna]
                current_batch_size = qna_size
            else:
                # Add to current batch
                current_batch.append(qna)
                current_batch_size += qna_size
        
        # Add the last batch if it has content
        if current_batch:
            batches.append(current_batch)
        
        return batches
    
    def _get_base_prompt(self) -> str:
        """Get the base prompt template for size estimation"""
        return (
            "You are a legal verification agent. Your task is to verify whether the provided answer is accurate according to the provided legal context.\n"
            "Instructions:\n"
            "- Use ONLY the provided legal context. Do NOT hallucinate or add external knowledge.\n"
            "- If the answer is incorrect, return a corrected version using the context with minimum tweaking.\n"
            "- If the answer is already correct, return it as-is.\n"
            "- If the context does NOT support or justify the answer, set \"verifiable\" to false.\n"
            "- Do NOT add phrases like 'according to the context' in the answer. Only return the corrected answer.\n\n"
            "Return ONLY a JSON array of objects: [{\"question_index\": 0, \"is_valid\": true/false, \"verifiable\": true/false, \"corrected_answer\": \"...\"}].\n\n"
            "Q&A Pairs to verify:\n"
        )
    
    def _verify_batch_with_llm(self, batch: List[Dict]) -> Optional[List[Dict]]:
        """Verify a batch of Q&A pairs with Gemini LLM with retry logic"""
        # Build the batch prompt
        prompt = self._get_base_prompt()
        
        # Add each Q&A pair to the prompt
        for idx, qna in enumerate(batch):
            prompt += f"=== Q&A {idx} ===\n"
            prompt += f"Question: {qna['question']}\n"
            prompt += f"Answer: {qna['answer']}\n"
            prompt += f"Legal Context: {qna['context']}\n\n"
        
        # Retry logic: attempt up to 2 times
        max_retries = 2
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=VERIFIER_CONFIG["temperature"])
                )
                
                response_text = response.text.strip() if hasattr(response, 'text') else ""
                
                # Extract JSON from response
                if "```json" in response_text:
                    response_text = response_text.split("```json")[1].split("```", 1)[0]
                
                results = json.loads(response_text)
                
                # Process results and match them back to original Q&A pairs
                verified_pairs = []
                for result in results:
                    try:
                        idx = result.get("question_index", 0)
                        if 0 <= idx < len(batch):
                            original_qna = batch[idx]
                            final_answer = result.get("corrected_answer", original_qna["answer"]) if not result.get("is_valid", True) else original_qna["answer"]
                            verifiable = result.get("verifiable", None)
                            
                            if final_answer and len(final_answer.strip()) > 10:
                                verified_pairs.append({
                                    "question": original_qna["question"],
                                    "answer": final_answer,
                                    "verifiable": verifiable
                                })
                    except Exception as e:
                        print(f"⚠️ Error processing result for index {result.get('question_index', 'unknown')}: {e}")
                        continue
                
                return verified_pairs
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"⚠️ Batch verification attempt {attempt + 1} failed. Error: {e}")
                    print(f"🔄 Retrying... (attempt {attempt + 2}/{max_retries})")
                    continue
                else:
                    print(f"❌ Batch verification failed after {max_retries} attempts. Error: {e}")
                    # Fallback: keep original answers if batch verification fails
                    fallback_pairs = []
                    for qna in batch:
                        fallback_pairs.append({
                            "question": qna["question"],
                            "answer": qna["answer"],
                            "verifiable": None
                        })
                    return fallback_pairs
    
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