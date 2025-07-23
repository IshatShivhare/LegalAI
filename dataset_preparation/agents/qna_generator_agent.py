"""
Q&A Generator Agent for creating training data with word-count-based chunking
"""
import os
import json
from typing import List, Dict, Optional
from google import genai
from google.genai import types

from dataset_preparation.config.settings import QNA_GENERATOR_CONFIG, LLM_CONFIG
from dataset_preparation.utils.file_utils import save_jsonl, load_jsonl, get_processed_path, load_json
from vector_db_manager.core.vector_db import VectorDatabase

class QnAGeneratorAgent:
    """Generate Q&A with RAG context using word-count-based chunking"""
    
    def __init__(self, vector_db: VectorDatabase, max_words_per_chunk: int = QNA_GENERATOR_CONFIG["max_context_length"]):
        self.vector_db = vector_db
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key"])
        self.max_words_per_chunk = max_words_per_chunk
    
    def _count_words(self, text: str) -> int:
        """Count words in text"""
        return len(text.split()) if text else 0
    
    def _get_section_word_count(self, section: Dict) -> int:
        """Calculate total word count for a section including all text fields and schedules if present"""
        word_count = 0
        word_count += self._count_words(section.get('title', ''))
        word_count += self._count_words(section.get('text', ''))
        word_count += self._count_words(section.get('metadata', ''))
        # Add schedule word count if present
        if 'schedule' in section and section['schedule']:
            # schedule can be a list of dicts
            for sched in section['schedule']:
                word_count += self._count_words(sched.get('title', ''))
                word_count += self._count_words(sched.get('text', ''))
        return word_count
    
    def _create_chunks_by_word_count(self, sections: List[Dict]) -> List[List[Dict]]:
        """Create chunks based on word count, ensuring no section is split"""
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for section in sections:
            section_word_count = self._get_section_word_count(section)
            
            # If adding this section would exceed limit, start new chunk
            # Exception: if current chunk is empty, add the section anyway (even if it's large)
            if (current_chunk and 
                current_word_count + section_word_count > self.max_words_per_chunk):
                
                chunks.append(current_chunk)
                current_chunk = [section]
                current_word_count = section_word_count
            else:
                current_chunk.append(section)
                current_word_count += section_word_count
        
        # Add the last chunk if it has sections
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all sections for a law and generate Q&A pairs in word-count-based chunks"""
        print(f"🤖 Generating Q&A for {law_name} (max {self.max_words_per_chunk} words per chunk)")
        
        # Check if already processed
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        if os.path.exists(output_path):
            print(f"📂 Loading existing Q&A data for {law_name}")
            return self.load_qna_data(law_name)
        
        # Load sections from extractor
        extractor_path = get_processed_path("extractor", law_name)
        if not os.path.exists(extractor_path):
            print(f"❌ No extracted data found for {law_name}. Run extractor first.")
            return []
        
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        if not sections:
            print(f"⚠️ No sections found for {law_name}")
            return []
        
        # Filter out sections with insufficient content
        valid_sections = []
        total_words = 0
        for section in sections:
            if section.get('text') and len(section['text'].strip()) >= 20:
                word_count = self._get_section_word_count(section)
                valid_sections.append(section)
                total_words += word_count
        
        print(f"📄 Processing {len(valid_sections)} valid sections ({total_words:,} total words)")
        
        # Create chunks based on word count
        chunks = self._create_chunks_by_word_count(valid_sections)
        print(f"📦 Created {len(chunks)} chunks:")
        
        # Display chunk statistics
        for i, chunk in enumerate(chunks, 1):
            chunk_words = sum(self._get_section_word_count(s) for s in chunk)
            section_ids = [s.get('section_id', 'N/A') for s in chunk]
            print(f"   Chunk {i}: {len(chunk)} sections, {chunk_words:,} words - {', '.join(section_ids[:3])}{'...' if len(section_ids) > 3 else ''}")
        
        all_qnas = []
        
        # Process each chunk
        for chunk_idx, chunk in enumerate(chunks, 1):
            print(f"\n🔄 Processing chunk {chunk_idx}/{len(chunks)}")
            
            chunk_qnas = self.process_sections_chunk(chunk, law_name, chunk_idx)
            if chunk_qnas:
                all_qnas.extend(chunk_qnas)
                print(f"✅ Generated {len(chunk_qnas)} Q&A pairs for chunk {chunk_idx}")
            else:
                print(f"⚠️ No Q&A pairs generated for chunk {chunk_idx}")
        
        # Save Q&A data
        if all_qnas:
            self.save_qna_data(law_name, all_qnas)
            print(f"\n✅ Generated total {len(all_qnas)} Q&A pairs for {law_name}")
            print(f"📊 Average {len(all_qnas)/len(chunks):.1f} Q&A pairs per chunk")
        else:
            print(f"❌ No Q&A pairs generated for {law_name}")
        
        return all_qnas
    
    def process_sections_chunk(self, sections_chunk: List[Dict], law_name: str, chunk_num: int) -> List[Dict]:
        """Generate Q&A for multiple sections at once using Gemini"""
        if not sections_chunk:
            return []
        
        chunk_words = sum(self._get_section_word_count(s) for s in sections_chunk)
        section_ids = [s.get('section_id', 'unknown') for s in sections_chunk]
        print(f"🤖 Generating Q&A for {len(sections_chunk)} sections ({chunk_words:,} words): {', '.join(section_ids)}")
        
        # Build comprehensive context from all sections in chunk
        context_parts = []
        
        for idx, section in enumerate(sections_chunk, 1):
            # Get related sections using RAG for each section
            try:
                related_sections = self.vector_db.query(
                    f"{section['title']} {section['text'][:500]}", 
                    n_results=2
                )
            except Exception as e:
                print(f"⚠️ RAG query failed for section {section.get('section_id')}: {e}")
                related_sections = []
            
            section_context = f"\n--- SECTION {idx} ---\n"
            section_context += f"Act: {section['act']}\n"
            section_context += f"Section ID: {section.get('section_id', 'N/A')}\n"
            section_context += f"Title: {section['title']}\n"
            
            if section.get('metadata'):
                section_context += f"Metadata: {section['metadata']}\n"
            # Add schedule if present
            if section.get('schedule'):
                section_context += "Schedules:\n"
                for sched in section['schedule']:
                    sched_title = sched.get('title', 'N/A')
                    sched_text = sched.get('text', '')
                    section_context += f"- {sched_title}: {sched_text[:1000]}...\n"
            
            # Use full text for smaller sections, truncate larger ones
            section_text = section['text']
            section_words = self._count_words(section_text)
            if section_words > 2000:
                section_context += f"Content ({section_words} words - showing key excerpts):\n"
                section_context += f"{section_text[:4000]}\n"
                if len(section_text) > 4000:
                    section_context += f"...\n[Section continues with {section_words - self._count_words(section_text[:4000])} more words]\n"
            else:
                section_context += f"Content:\n{section_text}\n"
            
            # Add related schedules if available
            if related_sections:
                for rel_sec in related_sections:
                    if 'related_schedules' in rel_sec and rel_sec['related_schedules']:
                        section_context += "\nRelated Schedules:\n"
                        for sched in rel_sec['related_schedules']:
                            section_context += f"- {sched.get('title', 'N/A')}: {sched.get('text', '')[:500]}...\n"
            
            # Add related sections if available
            if related_sections:
                section_context += "\nRelated Sections:\n"
                for rel_sec in related_sections:
                    if rel_sec.get('section_id') != section.get('section_id'):
                        rel_metadata = rel_sec.get('metadata', '')
                        section_context += f"- {rel_sec.get('title', 'N/A')}: "
                        if rel_metadata:
                            section_context += f"[Metadata: {rel_metadata}] "
                        section_context += f"{rel_sec.get('text', '')[:500]}...\n"
            context_parts.append(section_context)
        
        full_context = "\n".join(context_parts)
        context_word_count = self._count_words(full_context)
        
        # Create comprehensive prompt for multiple sections
        prompt = (
            f"You are a legal expert creating training data. Based on the following {len(sections_chunk)} sections from "
            f"'{law_name}' generate comprehensive question-answer pairs for each section"
            f"that cover all important concepts, legal principles, practical applications, and edge cases across ALL sections provided.\n\n"
            f"For each section, create multiple varied questions that could be asked by legal practitioners, "
            f"students, or laypeople to cover the entire section thoroughly. Include:\n"
            f"- Definitional questions about key terms and concepts\n"
            f"- Practical application questions with realistic scenarios\n"
            f"- Comparative questions between different sections\n"
            f"- Edge case and exception questions\n"
            f"- Cross-reference questions that connect multiple sections\n"
            f"- Procedural questions about how provisions work in practice\n\n"
            f"IMPORTANT: Return ONLY a valid JSON array with this exact structure:\n"
            f'[{{"question": "specific question text", "answer": "comprehensive answer"}}, ...]\n\n'
            f"Each answer should be detailed, accurate, and reference the specific section(s) it comes from.\n\n"
            f"Context:\n{full_context}"
        )

        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=QNA_GENERATOR_CONFIG["temperature"],
                )
            )
            response_text = response.text if (hasattr(response, 'text') and isinstance(response.text, str)) else ""
            response_text = response_text.strip() if isinstance(response_text, str) else ""
            
            if not response_text:
                print(f"⚠️ Empty response from Gemini for chunk {chunk_num} of {law_name}")
                return []
            
            # Clean response and extract JSON
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```", 1)[0]
            elif "```" in response_text:
                response_text = response_text.split("```", 1)[1].split("```", 1)[0]
            response_text = response_text.strip() if isinstance(response_text, str) else ""
            # Clean control characters before parsing JSON
            response_text = self._clean_control_characters(response_text)
            # Attempt to repair malformed JSON (trim to last complete bracket)
            import re
            match = re.search(r'\]\s*$', response_text)
            if not match:
                # Try to trim to last closing bracket
                last_bracket = response_text.rfind(']')
                if last_bracket != -1:
                    response_text = response_text[:last_bracket+1]
            # Try parsing JSON
            try:
                raw_qnas = json.loads(response_text)
            except json.JSONDecodeError as e:
                print(f"⚠️ JSON parsing failed for chunk {chunk_num} of {law_name}: {e}")
                print(f"Raw response (first 1000 chars): {response_text[:1000]}...")
                print(f"Prompt used (first 500 chars): {prompt[:500]}...")
                return []
            
            if not isinstance(raw_qnas, list):
                raw_qnas = [raw_qnas]
            
            # Convert to SFT format with enhanced context
            sft_qnas = []
            for item in raw_qnas:
                if not all(key in item for key in ['question', 'answer']):
                    continue
                answer = item.get('answer')
                if not isinstance(answer, str) or len(answer.strip()) < 15:
                    continue
                question = item.get('question', '')
                if not isinstance(question, str) or len(question.strip()) < 5:
                    continue
                # Only keep question and answer fields
                sft_qnas.append({
                    "question": question.strip(),
                    "answer": answer.strip()
                })
            
            print(f"✅ Generated {len(sft_qnas)} Q&A pairs from {len(sections_chunk)} sections ({chunk_words:,} words)")
            return sft_qnas
            
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parsing failed: {e}")
            print(f"Raw response (first 500 chars): {response_text[:500]}...")
            return []
        except Exception as e:
            print(f"⚠️ Q&A generation failed: {e}")
            return []
    
    def save_qna_data(self, law_name: str, qnas: List[Dict]) -> bool:
        """Save Q&A data to file"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        return save_jsonl(qnas, output_path)
    
    def load_qna_data(self, law_name: str) -> List[Dict]:
        """Load previously generated Q&A data"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        data = load_jsonl(output_path)
        print(f"📂 Loaded {len(data)} Q&A pairs from {output_path}")
        return data
    
    def set_max_words_per_chunk(self, max_words: int):
        """Update the maximum words per chunk for processing"""
        self.max_words_per_chunk = max(1000, max_words)  # Ensure minimum of 1000 words
        print(f"📝 Max words per chunk updated to {self.max_words_per_chunk:,}")
    
    def get_chunk_statistics(self, law_name: str) -> Dict:
        """Get statistics about how sections would be chunked"""
        extractor_path = get_processed_path("extractor", law_name)
        if not os.path.exists(extractor_path):
            return {"error": f"No extracted data found for {law_name}"}
        
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        valid_sections = [s for s in sections if s.get('text') and len(s['text'].strip()) >= 20]
        chunks = self._create_chunks_by_word_count(valid_sections)
        
        stats = {
            "total_sections": len(valid_sections),
            "total_chunks": len(chunks),
            "total_words": sum(self._get_section_word_count(s) for s in valid_sections),
            "chunks_info": []
        }
        
        for i, chunk in enumerate(chunks, 1):
            chunk_words = sum(self._get_section_word_count(s) for s in chunk)
            stats["chunks_info"].append({
                "chunk_number": i,
                "sections_count": len(chunk),
                "word_count": chunk_words,
                "section_ids": [s.get('section_id', 'N/A') for s in chunk]
            })
        
        return stats

    def _clean_control_characters(self, s: str) -> str:
        """Remove invalid control characters from a string (except \n, \r, \t)"""
        import re
        # Remove all control chars except \n, \r, \t
        return re.sub(r'[\x00-\x09\x0b\x0c\x0e-\x1f]', '', s)