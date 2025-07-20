"""
Paraphrase Agent for generating question variations
"""
import os
import json
from typing import List, Dict, Optional
from sentence_transformers import util
from google import genai
from google.genai import types

from dataset_preparation.config.settings import PARAPHRASER_CONFIG, LLM_CONFIG, EMBEDDING_MODEL
from dataset_preparation.utils.file_utils import save_jsonl, load_jsonl, get_processed_path, load_json

class ParaphraseAgent:
    """Generate paraphrases with better filtering"""
    
    def __init__(self):
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key"])
        self.embedder = EMBEDDING_MODEL
    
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
        
        # Load sections for context
        extractor_path = get_processed_path("extractor", law_name)
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        print(f"🔄 Paraphrasing {len(validated_qnas)} Q&A pairs")
        all_pairs = []

        for i, qna in enumerate(validated_qnas, 1):
            print(f"🔄 Paraphrasing Q&A {i}/{len(validated_qnas)}")
            
            original_question = qna["input"].split("Question:")[-1].strip()
            answer = qna["output"]

            # Add original question first
            all_pairs.append(qna)
            
            # Generate paraphrases
            paraphrases = self._generate_paraphrases(original_question)
            
            # Find relevant section for context
            section_context = ""
            for section in sections:
                if section.get('section_id') in qna["input"]:
                    section_context = f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nContext:\n{section['text'][:4000]}\n\n"
                    # Add related schedules if available
                    from vector_db_manager.core.vector_db import VectorDatabase
                    # Assume self.vector_db is available or create a temp one if not
                    try:
                        vector_db = getattr(self, 'vector_db', None)
                        if vector_db is None:
                            vector_db = VectorDatabase()
                        related_sections = vector_db.query(section['title'], n_results=1)
                        for rel_sec in related_sections:
                            if 'related_schedules' in rel_sec and rel_sec['related_schedules']:
                                section_context += "Related Schedules:\n"
                                for sched in rel_sec['related_schedules']:
                                    section_context += f"- {sched.get('title', 'N/A')}: {sched.get('text', '')[:500]}...\n"
                    except Exception as e:
                        pass
                    break
            
            for para_q in paraphrases:
                if isinstance(para_q, str) and len(para_q.strip()) > 10:
                    all_pairs.append({
                        "input": f"{section_context}Question: {para_q}",
                        "output": answer
                    })

        # Filter similar questions
        filtered_pairs = self._filter_similar_questions(all_pairs, threshold=PARAPHRASER_CONFIG["similarity_threshold"])
        
        # Save paraphrased data
        if filtered_pairs:
            self.save_paraphrased_data(law_name, filtered_pairs)
            print(f"✅ Generated {len(filtered_pairs)} unique Q&A pairs for {law_name}")
        
        return filtered_pairs
    
    def _generate_paraphrases(self, question: str) -> List[str]:
        """Generate paraphrases for a question using Gemini"""
        prompt = (
            f"Generate 2-3 paraphrased versions of this legal question. Keep the same meaning and legal context.\n"
            f"Return ONLY a JSON array of strings: [\"question1\", \"question2\", \"question3\"]\n\n"
            f"Original Question: {question}"
        )
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=PARAPHRASER_CONFIG["temperature"])
            )
            response_text = response.text.strip() if hasattr(response, 'text') else ""
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```", 1)[0]
            paraphrases = json.loads(response_text)
            return paraphrases if isinstance(paraphrases, list) else []
        except Exception as e:
            print(f"⚠️ Paraphrasing failed: {e}")
            return []
    
    def _filter_similar_questions(self, qna_list: List[Dict], threshold: float = 0.9) -> List[Dict]:
        """Filter out similar questions using embeddings"""
        if not qna_list:
            return []
        
        filtered = []
        seen_embeddings = []

        for qna in qna_list:
            question = qna['input'].split("Question:")[-1].strip() if "Question:" in qna['input'] else qna['input']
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
        
        return filtered
    
    def save_paraphrased_data(self, law_name: str, paraphrased_qnas: List[Dict]) -> bool:
        """Save paraphrased Q&A data to file"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        return save_jsonl(paraphrased_qnas, output_path)
    
    def load_paraphrased_data(self, law_name: str) -> List[Dict]:
        """Load previously paraphrased Q&A data"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        data = load_jsonl(output_path)
        print(f"📂 Loaded {len(data)} paraphrased Q&A pairs from {output_path}")
        return data 