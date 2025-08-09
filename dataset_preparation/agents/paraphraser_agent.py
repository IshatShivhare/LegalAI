"""
Paraphrase Agent for generating question variations with chunking and retry logic
"""
import os
import json
import time
from typing import List, Dict, Optional, Tuple
from sentence_transformers import util
from google import genai
from google.genai import types

from dataset_preparation.config.settings import PARAPHRASER_CONFIG, LLM_CONFIG, EMBEDDING_MODEL
from dataset_preparation.utils.file_utils import save_jsonl, load_jsonl, get_processed_path, load_json

class ParaphraseAgent:
    """Generate paraphrases with better filtering, chunking, and retry logic"""
    PARAPHRASING_INSTRUCTIONS = """
You are a specialized AI assistant for generating high-quality, structured JSON data. Your sole task is to create paraphrases for a list of questions.

**TASK:**
For each question in the provided list, generate exactly 3 distinct paraphrases.

**RULES:**
1.  **Maintain Meaning:** Each paraphrase must have the exact same meaning as the original question and expect the identical answer.
2.  **Vary Structure:** Use different vocabulary and sentence structures for each paraphrase.
3.  **JSON Output ONLY:** Your entire response must be a single, valid JSON array.
4.  **NO EXTRA TEXT:** Do not include explanations, apologies, or any text before the opening bracket `[` or after the closing bracket `]`. Do not use Markdown code blocks (e.g., ```json ... ```).

**FORMATTING:**
The output must be a JSON array, where each element is another array containing the 3 paraphrased strings for the corresponding input question.

**Required Output Format:**
[["paraphrase1_q1", "paraphrase2_q1", "paraphrase3_q1"], ["paraphrase1_q2", "paraphrase2_q2", "paraphrase3_q2"]]
"""
    def __init__(self):
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key2"])
        self.embedder = EMBEDDING_MODEL
        self.max_tokens_per_chunk = PARAPHRASER_CONFIG.get("max_tokens_per_chunk", 30000)
        self.chunk_size = PARAPHRASER_CONFIG.get("chunk_size", 50)
        self.max_questions_per_batch = PARAPHRASER_CONFIG.get("max_questions_per_batch", 50)
        self.batch_token_limit = PARAPHRASER_CONFIG.get("batch_token_limit", 500000)
        self.retry_attempts = PARAPHRASER_CONFIG.get("retry_attempts", 1)
        self.retry_delay = PARAPHRASER_CONFIG.get("retry_delay", 2.0)

    
    def process(self, law_name: str) -> List[Dict]:
        """Process all verified Q&A pairs for a law and generate paraphrases"""
        print(f"🔄 Paraphrasing Q&A for {law_name}")
        
        # Check if already processed
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        if os.path.exists(output_path):
            print(f"📂 Loading existing paraphrased data for {law_name}")
            return self.load_paraphrased_data(law_name)
        
        # Load verified Q&A data from verifier
        verifier_path = get_processed_path("verifier", law_name, "jsonl")
        if not os.path.exists(verifier_path):
            print(f"❌ No verified data found for {law_name}. Run verifier first.")
            return []
        
        validated_qnas = load_jsonl(verifier_path)
        if not validated_qnas:
            print(f"⚠️ No verified Q&A pairs found for {law_name}")
            return []
        
        # Convert from question/answer format to input/output format
        converted_qnas = []
        for qna in validated_qnas:
            if isinstance(qna, dict) and 'question' in qna and 'answer' in qna:
                converted_qnas.append({
                    "input": f"Question: {qna['question']}",
                    "output": qna['answer']
                })
            elif isinstance(qna, dict) and 'input' in qna and 'output' in qna:
                # Already in correct format
                converted_qnas.append(qna)
        
        if not converted_qnas:
            print(f"⚠️ No valid Q&A pairs found after conversion for {law_name}")
            return []
        
        print(f"🔄 Processing {len(converted_qnas)} Q&A pairs in chunks")
        all_pairs = []

        # Process in chunks
        chunks = self._create_chunks(converted_qnas)
        
        for chunk_idx, chunk in enumerate(chunks, 1):
            print(f"🔄 Processing chunk {chunk_idx}/{len(chunks)} ({len(chunk)} Q&A pairs)")
            
            # Generate paraphrases for the chunk (no sections needed)
            chunk_paraphrases = self._process_chunk(chunk)
            
            if chunk_paraphrases:
                all_pairs.extend(chunk_paraphrases)
                print(f"✅ Generated {len(chunk_paraphrases)} Q&A pairs from chunk {chunk_idx}")
            else:
                print(f"⚠️ No paraphrases generated for chunk {chunk_idx}")
            
            # Small delay between chunks to avoid rate limits
            if chunk_idx < len(chunks):
                time.sleep(1)

        # Filter similar questions
        filtered_pairs = self._filter_similar_questions(all_pairs, threshold=PARAPHRASER_CONFIG["similarity_threshold"])
        
        # Save paraphrased data
        if filtered_pairs:
            self.save_paraphrased_data(law_name, filtered_pairs)
            print(f"✅ Generated {len(filtered_pairs)} unique Q&A pairs for {law_name}")
            
            # Print statistics to console
            self.print_statistics(law_name)
        
        return filtered_pairs
    
    def _create_chunks(self, qnas: List[Dict]) -> List[List[Dict]]:
        """Create chunks of Q&A pairs for batch processing with token and question limits"""
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for qna in qnas:
            # Estimate tokens for this Q&A pair (rough approximation: 1 token ≈ 4 characters)
            question = self._extract_question_only(qna["input"])
            answer = qna["output"]
            estimated_tokens = (len(question) + len(answer)) // 4
            
            # Check if adding this Q&A would exceed limits
            if (len(current_chunk) >= self.max_questions_per_batch or 
                current_tokens + estimated_tokens > self.max_tokens_per_chunk):
                # Start a new chunk
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = [qna]
                current_tokens = estimated_tokens
            else:
                # Add to current chunk
                current_chunk.append(qna)
                current_tokens += estimated_tokens
        
        # Add the last chunk if it has content
        if current_chunk:
            chunks.append(current_chunk)
        
        print(f"📊 Created {len(chunks)} chunks with max {self.max_questions_per_batch} questions per batch and max {self.max_tokens_per_chunk} tokens per chunk")
        return chunks
    
    def _process_chunk(self, chunk: List[Dict]) -> List[Dict]:
        """Process a chunk of Q&A pairs to generate paraphrases"""
        chunk_pairs = []
        
        # Add original Q&A pairs first (preserve original context if exists)
        for qna in chunk:
            chunk_pairs.append(qna)
        
        # Generate paraphrases for the chunk
        paraphrases = self._generate_chunk_paraphrases(chunk)
        
        if paraphrases:
            # Process paraphrases and create Q&A pairs
            for i, qna in enumerate(chunk):
                if i < len(paraphrases) and paraphrases[i]:
                    answer = qna["output"]
                    # Get original context if it exists
                    original_context = self._extract_context_from_input(qna["input"])
                    
                    for para_q in paraphrases[i]:
                        if isinstance(para_q, str) and len(para_q.strip()) > 10:
                            # Use same context as original question
                            input_text = f"{original_context}Question: {para_q}" if original_context else f"Question: {para_q}"
                            chunk_pairs.append({
                                "input": input_text,
                                "output": answer
                            })
        
        return chunk_pairs
    
    def _generate_chunk_paraphrases(self, chunk: List[Dict]) -> List[List[str]]:
        """Generate paraphrases for a chunk of questions with retry logic"""
        # Extract only the questions without context
        questions = []
        for qna in chunk:
            question = self._extract_question_only(qna["input"])
            questions.append(question)
        
        # Check if batch exceeds token limit
        estimated_tokens = self._estimate_batch_tokens(questions)
        if estimated_tokens > self.batch_token_limit:
            print(f"⚠️ Batch estimated tokens ({estimated_tokens}) exceeds limit ({self.batch_token_limit}). Reducing batch size.")
            # Reduce batch size by half and try again
            half_size = len(questions) // 2
            if half_size == 0:
                print("❌ Cannot process batch - too large even when halved")
                return []
            
            # Process first half
            first_half_chunk = chunk[:half_size]
            first_half_questions = questions[:half_size]
            first_half_result = self._generate_chunk_paraphrases(first_half_chunk)
            
            # Process second half
            second_half_chunk = chunk[half_size:]
            second_half_questions = questions[half_size:]
            second_half_result = self._generate_chunk_paraphrases(second_half_chunk)
            
            # Combine results
            return first_half_result + second_half_result
        
        prompt = self._create_batch_prompt(questions)
        
        # Try to generate paraphrases with retry
        for attempt in range(self.retry_attempts + 1):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=PARAPHRASER_CONFIG["temperature"],
                        max_output_tokens=PARAPHRASER_CONFIG["max_tokens"]
                    )
                )
                
                response_text = response.text.strip() if hasattr(response, 'text') else ""
                paraphrases = self._parse_batch_response(response_text, len(questions))
                
                if paraphrases and len(paraphrases) == len(questions):
                    return paraphrases
                else:
                    print(f"⚠️ Incomplete response, got {len(paraphrases) if paraphrases else 0} paraphrases for {len(questions)} questions")
                    
            except Exception as e:
                print(f"⚠️ Attempt {attempt + 1} failed: {e}")
                if attempt < self.retry_attempts:
                    print(f"🔄 Retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                else:
                    print(f"❌ All attempts failed for chunk")
        
        return []
    
    def _create_batch_prompt(self, questions: List[str]) -> str:
        """Create a batch prompt for multiple questions without context"""
        numbered_questions = "".join(f"{i}. {q}\n" for i, q in enumerate(questions, 1))
        return (
            self.PARAPHRASING_INSTRUCTIONS
            + "**Input Questions:**"
            + numbered_questions
        )
    
    def _estimate_batch_tokens(self, questions: List[str]) -> int:
        """Estimate the total tokens in a batch including prompt and questions"""
        question_tokens = sum(len(q) // 4 for q in questions)
        total_tokens = (len(self.PARAPHRASING_INSTRUCTIONS) // 4) + question_tokens + 100
        return total_tokens
    
    def _parse_batch_response(self, response_text: str, expected_count: int) -> List[List[str]]:
        """Parse the batch response from the LLM"""
        try:
            # Clean the response
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```", 1)[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```", 1)[0]
            
            # Parse JSON
            paraphrases = json.loads(response_text.strip())
            
            # Validate structure
            if not isinstance(paraphrases, list):
                print("⚠️ Response is not a list")
                return []
            
            # Ensure all elements are lists of strings
            validated_paraphrases = []
            for i, para_list in enumerate(paraphrases):
                if isinstance(para_list, list):
                    # Filter valid strings
                    valid_paras = [p for p in para_list if isinstance(p, str) and len(p.strip()) > 10]
                    validated_paraphrases.append(valid_paras)
                else:
                    print(f"⚠️ Element {i} is not a list")
                    validated_paraphrases.append([])
            
            return validated_paraphrases
            
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parsing failed: {e}")
            return []
        except Exception as e:
            print(f"⚠️ Response parsing failed: {e}")
            return []
    
    def _extract_question_only(self, input_text: str) -> str:
        """Extract only the question part from input, removing any context"""
        if "Question:" in input_text:
            return input_text.split("Question:")[-1].strip()
        return input_text.strip()
    
    def _extract_context_from_input(self, input_text: str) -> str:
        """Extract context part from input (everything before 'Question:')"""
        if "Question:" in input_text:
            context = input_text.split("Question:")[0].strip()
            return context + "\n\n" if context else ""
        return ""
    
    def _filter_similar_questions(self, qna_list: List[Dict], threshold: float = 0.9) -> List[Dict]:
        """Filter out similar questions using embeddings"""
        if not qna_list:
            return []
        
        print(f"🔄 Filtering {len(qna_list)} Q&A pairs for similarity (threshold: {threshold})")
        filtered = []
        seen_embeddings = []

        for qna in qna_list:
            question = self._extract_question_only(qna['input'])
            emb = self.embedder.encode(question, convert_to_tensor=True)
            
            is_similar = False
            for prev_emb in seen_embeddings:
                similarity = util.cos_sim(emb, prev_emb)[0][0].item()
                if similarity >= threshold:
                    is_similar = True
                    break
            
            if not is_similar:
                filtered.append(qna)
                seen_embeddings.append(emb)
        
        print(f"✅ Filtered to {len(filtered)} unique Q&A pairs")
        return filtered
    
    def save_paraphrased_data(self, law_name: str, paraphrased_qnas: List[Dict]) -> bool:
        """Save paraphrased Q&A data to JSONL file"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        
        # Ensure all entries have the correct format for fine-tuning
        formatted_data = []
        for qna in paraphrased_qnas:
            formatted_entry = {
                "input": qna.get("input", "").strip(),
                "output": qna.get("output", "").strip()
            }
            if formatted_entry["input"] and formatted_entry["output"]:
                formatted_data.append(formatted_entry)
        
        success = save_jsonl(formatted_data, output_path)
        if success:
            print(f"📁 Saved {len(formatted_data)} Q&A pairs to {output_path}")
        
        return success
    
    def load_paraphrased_data(self, law_name: str) -> List[Dict]:
        """Load previously paraphrased Q&A data"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        data = load_jsonl(output_path)
        
        # Convert from question/answer format to input/output format if needed
        converted_data = []
        for item in data:
            if isinstance(item, dict):
                if 'question' in item and 'answer' in item:
                    converted_data.append({
                        "input": f"Question: {item['question']}",
                        "output": item['answer']
                    })
                elif 'input' in item and 'output' in item:
                    converted_data.append(item)
        
        print(f"📂 Loaded {len(converted_data)} paraphrased Q&A pairs from {output_path}")
        return converted_data
    
    def get_statistics(self, law_name: str) -> Dict:
        """Get statistics about the paraphrased data"""
        data = self.load_paraphrased_data(law_name)
        
        if not data:
            return {"total_pairs": 0, "avg_input_length": 0, "avg_output_length": 0, "avg_question_length": 0}
        
        total_pairs = len(data)
        avg_input_length = sum(len(item["input"]) for item in data) / total_pairs
        avg_output_length = sum(len(item["output"]) for item in data) / total_pairs
        
        # Calculate average question length (excluding "Question: " prefix)
        question_lengths = []
        for item in data:
            question = self._extract_question_only(item["input"])
            question_lengths.append(len(question))
        avg_question_length = sum(question_lengths) / len(question_lengths) if question_lengths else 0
        
        return {
            "total_pairs": total_pairs,
            "avg_input_length": avg_input_length,
            "avg_output_length": avg_output_length,
            "avg_question_length": avg_question_length
        }
    
    def print_statistics(self, law_name: str) -> None:
        """Print statistics about the paraphrased data to console"""
        stats = self.get_statistics(law_name)
        
        print(f"\n📊 Paraphraser Statistics for {law_name}:")
        print(f"   Total Q&A pairs: {stats['total_pairs']}")
        print(f"   Average input length: {stats['avg_input_length']:.1f} characters")
        print(f"   Average output length: {stats['avg_output_length']:.1f} characters")
        print(f"   Average question length: {stats['avg_question_length']:.1f} characters")
        print(f"   Output file: {get_processed_path('paraphraser', law_name, 'jsonl')}")