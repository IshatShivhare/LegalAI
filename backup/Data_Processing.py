import os
from dotenv import load_dotenv
import json
import re
import uuid
import fitz  # PyMuPDF
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
from google import genai
from google.genai import types
import chromadb
from chromadb.config import Settings
import numpy as np
import pickle
from pathlib import Path
import logging
import time

# === Setup Logging ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# === Config ===
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
YOUR_SITE_URL = "<YOUR_SITE_URL>"
YOUR_SITE_NAME = "<YOUR_SITE_NAME>"

# === Embedding Setup ===
MODEL_NAME = 'all-MiniLM-L6-v2'
embedder = SentenceTransformer(MODEL_NAME)

# === Client Setup ===
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)
client2 = genai.Client(api_key=GEMINI_API_KEY)

OPENROUTER_HEADERS = {
    "HTTP-Referer": YOUR_SITE_URL,
    "X-Title": YOUR_SITE_NAME
}

# === Enhanced ChromaDB Setup ===
class VectorDatabase:
    def __init__(self, persist_directory: str = "./vector_db", collection_name: str = "law_sections"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        try:
            self.collection = self.client.get_collection(name=collection_name)
            logger.info(f"📂 Loaded existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Legal sections for RAG retrieval"}
            )
            logger.info(f"🆕 Created new collection: {collection_name}")

    def reset_collection(self):
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info("🗑️ Deleted existing collection")
        except:
            pass
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Legal sections for RAG retrieval"}
        )

    def add_sections(self, sections: List[Dict]):
        if not sections:
            logger.warning("⚠️ No sections provided to store")
            return False
        documents = []
        metadatas = []
        ids = []
        for section in sections:
            text_content = section.get('text', '').strip()
            if not text_content or len(text_content) < 10:
                logger.debug(f"Skipping section {section.get('section_id', 'unknown')}: insufficient content")
                continue
            act_safe = section.get('act', 'unknown').replace(' ', '_')[:50]
            section_id = str(section.get('section_id', 'unknown')).replace(' ', '_')[:20]
            doc_id = f"{act_safe}_{section_id}_{uuid.uuid4().hex[:8]}"
            metadata = {
                "act": section.get("act", ""),
                "section_id": str(section.get("section_id", "")),
                "title": section.get("title", ""),
                "text_length": len(text_content),
                "metadata": section.get("metadata", ""),
            }
            documents.append(text_content)
            metadatas.append(metadata)
            ids.append(doc_id)
        if not documents:
            logger.warning("⚠️ No valid documents to store after filtering")
            return False
        try:
            batch_size = 100
            total_stored = 0
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i+batch_size]
                batch_metas = metadatas[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                self.collection.add(
                    documents=batch_docs,
                    metadatas=batch_metas,
                    ids=batch_ids
                )
                total_stored += len(batch_docs)
                logger.debug(f"Stored batch: {total_stored}/{len(documents)} documents")
            logger.info(f"✅ Successfully stored {total_stored} sections in vector database")
            return True
        except Exception as e:
            logger.error(f"⚠️ Error storing in vector DB: {e}")
            return False

    def query(self, query: str, n_results: int = 3, filter_dict: Dict = None) -> List[Dict]:
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances'],
                where=filter_dict
            )
            retrieved_sections = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i]
                    distance = results['distances'][0][i]
                    retrieved_sections.append({
                        'text': doc,
                        'act': metadata.get('act', ''),
                        'section_id': metadata.get('section_id', ''),
                        'title': metadata.get('title', ''),
                        'metadata': metadata.get('metadata', {}),
                        'similarity_score': 1 - distance
                    })
            return retrieved_sections
        except Exception as e:
            logger.error(f"⚠️ Error retrieving from vector DB: {e}")
            return []
    
    def get_collection_stats(self):
        try:
            count = self.collection.count()
            return {"total_documents": count}
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"total_documents": 0}

# === Utility Functions ===
def save_jsonl(data: List[Dict], path: str):
    """Save data in JSONL format"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            json.dump(item, f, ensure_ascii=False)
            f.write('\n')

def load_jsonl(path: str) -> List[Dict]:
    """Load data from JSONL format"""
    data = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
    return data

def save_json(data: Dict, path: str):
    """Save data in JSON format"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_json(path: str) -> Dict:
    """Load data from JSON format"""
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def get_law_name_from_path(law_path: str) -> str:
    """Extract law name from file path"""
    return os.path.splitext(os.path.basename(law_path))[0]

def get_processed_path(agent_name: str, law_name: str, file_type: str = "json") -> str:
    """Generate path for processed data"""
    return f"./data/processed/{agent_name}/{law_name}.{file_type}"

def filter_similar_questions(qna_list: List[Dict], threshold: float = 0.9) -> List[Dict]:
    """Filter out similar questions using embeddings"""
    if not qna_list:
        return []
    
    filtered = []
    seen_embeddings = []

    for qna in qna_list:
        question = qna['input'].split("Question:")[-1].strip() if "Question:" in qna['input'] else qna['input']
        emb = embedder.encode(question, convert_to_tensor=True)
        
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

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep legal punctuation
    text = re.sub(r'[^\w\s\.\,\;\:\(\)\-\[\]]', '', text)
    return text.strip()

# === Agent Classes ===
class ExtractorAgent:
    """Simple legal document processor with overlapping chunks to capture cut-off sections"""
    
    def __init__(self):
        self.max_chunk_size = 15000  # Characters per chunk
        self.overlap_size = 3000     # Overlap between chunks to catch cut-off sections
        self.rate_limit_delay = 1.0  # Simple rate limiting
    
    def process(self, law_path: str, law_name: str) -> List[Dict]:
        """Process a law PDF and return all sections"""
        logger.info(f"📖 Processing {law_name}...")
        
        # Check if already processed
        output_path = get_processed_path("extractor", law_name)
        if os.path.exists(output_path):
            logger.info(f"📂 Loading existing extracted data for {law_name}")
            return self.load_extracted_data(law_name)
        
        try:
            # Extract text from PDF
            full_text = self._extract_text_from_pdf(law_path)
            if not full_text:
                logger.warning(f"⚠️ No text extracted from {law_path}")
                return []
            
            logger.info(f"📄 Extracted {len(full_text)} characters from PDF")
            
            # Create overlapping chunks
            chunks = self._create_overlapping_chunks(full_text)
            logger.info(f"📦 Created {len(chunks)} overlapping chunks")
            
            # Process each chunk
            all_sections = []
            for i, chunk in enumerate(chunks):
                logger.info(f"🔄 Processing chunk {i+1}/{len(chunks)}")
                
                sections = self._process_chunk(chunk, law_name, i+1)
                if sections:
                    all_sections.extend(sections)
                
                # Simple rate limiting
                if i < len(chunks) - 1:
                    time.sleep(self.rate_limit_delay)
            
            # Merge partial sections and remove duplicates
            merged_sections = self._merge_and_deduplicate(all_sections)
            
            # Save extracted data
            self.save_extracted_data(law_name, merged_sections)
            
            logger.info(f"✅ Extracted {len(merged_sections)} sections from {law_name}")
            return merged_sections
            
        except Exception as e:
            logger.error(f"❌ Error processing {law_name}: {e}")
            return []
    
    def save_extracted_data(self, law_name: str, sections: List[Dict]):
        """Save extracted sections to file"""
        output_data = {
            "law_name": law_name,
            "extraction_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_sections": len(sections),
            "sections": sections
        }
        
        output_path = get_processed_path("extractor", law_name)
        save_json(output_data, output_path)
        logger.info(f"💾 Saved extracted data to {output_path}")
    
    def load_extracted_data(self, law_name: str) -> List[Dict]:
        """Load previously extracted sections"""
        output_path = get_processed_path("extractor", law_name)
        data = load_json(output_path)
        
        if data and "sections" in data:
            logger.info(f"📂 Loaded {len(data['sections'])} sections from {output_path}")
            return data["sections"]
        else:
            logger.warning(f"⚠️ No valid extracted data found at {output_path}")
            return []
    
    def _extract_text_from_pdf(self, law_path: str) -> str:
        """Extract text from PDF"""
        try:
            with fitz.open(law_path) as doc:
                full_text = ""
                for page in doc:
                    page_text = page.get_text()
                    if page_text.strip():
                        full_text += page_text + "\n"
                return full_text.strip()
        except Exception as e:
            logger.error(f"Error reading PDF {law_path}: {e}")
            return ""
    
    def _create_overlapping_chunks(self, text: str) -> List[str]:
        """Create overlapping chunks to ensure no sections are lost"""
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.max_chunk_size
            
            # Get chunk
            chunk = text[start:end]
            
            # If not the last chunk, try to break at section boundary or sentence
            if end < len(text):
                # Look for the last section start pattern in the chunk
                section_pattern = r'\n\s*\d+[A-Z]?\.\s+'
                matches = list(re.finditer(section_pattern, chunk))
                
                if matches:
                    # Break after the last complete section in this chunk
                    last_section_start = matches[-1].start()
                    if last_section_start > self.max_chunk_size * 0.6:  # Only if section is in latter part
                        chunk = chunk[:last_section_start]
                        end = start + last_section_start
                else:
                    # Fall back to breaking at last newline
                    last_newline = chunk.rfind('\n')
                    if last_newline > self.max_chunk_size * 0.8:
                        chunk = chunk[:last_newline]
                        end = start + last_newline
            
            chunks.append(chunk)
            
            # Calculate next start position with overlap
            if end >= len(text):
                break
            
            # Move start forward, but with overlap
            start = end - self.overlap_size
            
            # Ensure we don't go backwards
            if start < 0:
                start = 0
        
        return chunks
    
    def _process_chunk(self, chunk_text: str, law_name: str, chunk_num: int) -> List[Dict]:
        """Process a single chunk with Gemini LLM"""
        prompt = self._get_extraction_prompt(law_name, chunk_text, chunk_num)
        
        try:
            response = client2.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            
            response_text = response.text.strip()
            sections = self._parse_response(response_text)
            
            # Add chunk metadata to each section
            for section in sections:
                section['chunk_number'] = chunk_num
                section['chunk_position'] = self._determine_section_position(section, chunk_text)
            
            return sections
            
        except Exception as e:
            logger.error(f"❌ LLM processing failed for chunk {chunk_num}: {e}")
            return []
    
    def _get_extraction_prompt(self, law_name: str, chunk_text: str, chunk_num: int) -> str:
        """Generate extraction prompt for LLM"""
        return f"""Extract ALL legal sections from this document chunk, including partial sections.

Act Name: {law_name}
Chunk Number: {chunk_num}

INSTRUCTIONS:
1. Find sections starting with numbers + dot (e.g., "1.", "2.", "15A.")
2. Extract BOTH complete AND partial sections
3. For partial sections, extract what you can see
4. Mark each section as complete or partial
5. Preserve exact text content

Return valid JSON:
{{
  "sections": [
    {{
      "act": "{law_name}",
      "section_id": "section number",
      "title": "section title/heading(usually the fist part of each section)", 
      "text": "section text (complete or partial; do not include the section number again here)",
      "metadata": "any additional information like illustrations, explanations or state-amendments",
      "is_complete": true/false,
      "is_partial_start": true/false,
      "is_partial_end": true/false
    }}
  ]
}}

RULES:
- Mark "is_complete": false for any section that appears cut off
- Mark "is_partial_start": true if section starts mid-way through
- Mark "is_partial_end": true if section ends abruptly  
- Use empty string "" for missing fields
- Extract exact text, don't summarize
- Add metadata if there are any illustrations, state-amendments or explanations
- Do not add any special characters in the text

Document chunk:
{chunk_text}"""
    
    def _determine_section_position(self, section: Dict, chunk_text: str) -> str:
        """Determine if section appears at start, middle, or end of chunk"""
        section_text = section.get('text', '')
        if not section_text:
            return 'unknown'
        
        # Find where this section appears in the chunk
        section_start = chunk_text.find(section_text[:100])  # Use first 100 chars to find position
        
        chunk_length = len(chunk_text)
        
        if section_start < chunk_length * 0.1:
            return 'start'
        elif section_start > chunk_length * 0.9:
            return 'end'
        else:
            return 'middle'
    
    def _parse_response(self, response_text: str) -> List[Dict]:
        """Parse LLM response and extract sections"""
        try:
            # Clean response text
            json_text = response_text.strip()
            
            # Extract JSON from code blocks if present
            if "```json" in json_text:
                json_text = json_text.split("```json")[1].split("```")[0]
            elif "```" in json_text:
                json_text = json_text.split("```")[1].split("```")[0]
            
            json_text = json_text.strip()
            
            # Parse JSON
            data = json.loads(json_text)
            
            # Validate structure
            if not isinstance(data, dict) or 'sections' not in data:
                logger.warning("Invalid response structure")
                return []
            
            sections = data['sections']
            if not isinstance(sections, list):
                logger.warning("Sections is not a list")
                return []
            
            # Validate each section
            valid_sections = []
            for section in sections:
                if self._is_valid_section(section):
                    # Set default values for new fields
                    section.setdefault('is_complete', True)
                    section.setdefault('is_partial_start', False)
                    section.setdefault('is_partial_end', False)
                    valid_sections.append(section)
                else:
                    logger.debug(f"Skipping invalid section: {section}")
            
            return valid_sections
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            return []
        except Exception as e:
            logger.error(f"Response parsing error: {e}")
            return []
    
    def _is_valid_section(self, section: Dict) -> bool:
        """Validate section has required fields"""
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
    
    def _merge_and_deduplicate(self, sections: List[Dict]) -> List[Dict]:
        """Merge partial sections and remove duplicates"""
        # Group sections by section_id
        sections_by_id = {}
        for section in sections:
            section_id = section['section_id']
            if section_id not in sections_by_id:
                sections_by_id[section_id] = []
            sections_by_id[section_id].append(section)
        
        merged_sections = []
        
        for section_id, section_list in sections_by_id.items():
            if len(section_list) == 1:
                # Single section, just add it
                merged_sections.append(section_list[0])
            else:
                # Multiple sections with same ID - merge them
                merged_section = self._merge_duplicate_sections(section_list)
                if merged_section:
                    merged_sections.append(merged_section)
        
        # Sort by section number for better organization
        merged_sections.sort(key=lambda x: self._extract_section_number(x['section_id']))
        
        logger.info(f"🔗 Merged {len(sections)} raw sections into {len(merged_sections)} unique sections")
        return merged_sections
    
    def _merge_duplicate_sections(self, section_list: List[Dict]) -> Dict:
        """Merge multiple versions of the same section"""
        # Sort by chunk number to process in order
        section_list.sort(key=lambda x: x.get('chunk_number', 0))
        
        # Find the most complete version
        complete_sections = [s for s in section_list if s.get('is_complete', True)]
        
        if complete_sections:
            # Use the first complete section
            best_section = complete_sections[0]
            logger.debug(f"Using complete version of section {best_section['section_id']}")
        else:
            # Try to merge partial sections
            logger.debug(f"Merging partial sections for {section_list[0]['section_id']}")
            best_section = self._merge_partial_sections(section_list)
        
        # Clean up the merged section
        if 'chunk_number' in best_section:
            del best_section['chunk_number']
        if 'chunk_position' in best_section:
            del best_section['chunk_position']
        
        return best_section
    
    def _merge_partial_sections(self, section_list: List[Dict]) -> Dict:
        """Merge partial sections into one complete section"""
        # Start with the first section as base
        merged = section_list[0].copy()
        
        # Combine text from all sections, removing duplicates
        all_text = []
        seen_text_parts = set()
        
        for section in section_list:
            text = section.get('text', '').strip()
            if text:
                # Split into sentences to avoid duplicating text
                sentences = re.split(r'(?<=[.!?])\s+', text)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if sentence and sentence not in seen_text_parts:
                        seen_text_parts.add(sentence)
                        all_text.append(sentence)
        
        # Reconstruct the merged text
        merged['text'] = ' '.join(all_text)
        merged['is_complete'] = True
        merged['is_partial_start'] = False
        merged['is_partial_end'] = False
        merged['metadata'] = f"Merged from {len(section_list)} partial sections"
        
        logger.debug(f"Merged {len(section_list)} partial sections for {merged['section_id']}")
        return merged
    
    def _extract_section_number(self, section_id: str) -> float:
        """Extract numeric part of section ID for sorting"""
        try:
            # Extract number part (handle cases like "15A", "2B", etc.)
            match = re.match(r'(\d+)', section_id)
            if match:
                return float(match.group(1))
            return float('inf')  # Put non-numeric sections at end
        except:
            return float('inf')      

class QnAGeneratorAgent:
    """Generate Q&A with RAG context"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
    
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
            response = client.chat.completions.create(
                # extra_headers=OPENROUTER_HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=5000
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
    
    def save_qna_data(self, law_name: str, qnas: List[Dict]):
        """Save Q&A data to file"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        save_jsonl(qnas, output_path)
        logger.info(f"💾 Saved Q&A data to {output_path}")
    
    def load_qna_data(self, law_name: str) -> List[Dict]:
        """Load previously generated Q&A data"""
        output_path = get_processed_path("qna_generator", law_name, "jsonl")
        data = load_jsonl(output_path)
        logger.info(f"📂 Loaded {len(data)} Q&A pairs from {output_path}")
        return data

class VerifierAgent:
    """Verify Q&A accuracy with RAG support"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all Q&A pairs for a law and verify them"""
        logger.info(f"🔍 Verifying Q&A for {law_name}")
        
        # Check if already processed
        output_path = get_processed_path("verifier", law_name, "jsonl")
        if os.path.exists(output_path):
            logger.info(f"📂 Loading existing verified data for {law_name}")
            return self.load_verified_data(law_name)
        
        # Load Q&A data from qna_generator
        qna_path = get_processed_path("qna_generator", law_name, "jsonl")
        if not os.path.exists(qna_path):
            logger.error(f"❌ No Q&A data found for {law_name}. Run qna_generator first.")
            return []
        
        qna_list = load_jsonl(qna_path)
        if not qna_list:
            logger.warning(f"⚠️ No Q&A pairs found for {law_name}")
            return []
        
        # Load sections for context
        extractor_path = get_processed_path("extractor", law_name)
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        logger.info(f"🔍 Verifying {len(qna_list)} Q&A pairs")
        verified_pairs = []

        for i, qna in enumerate(qna_list, 1):
            logger.info(f"🔄 Verifying Q&A {i}/{len(qna_list)}")
            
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
            logger.info(f"✅ Verified {len(verified_pairs)} Q&A pairs for {law_name}")
        
        return verified_pairs
    
    def _verify_with_llm(self, question: str, answer: str, context: str, original_input: str) -> Optional[Dict]:
        """Verify single Q&A with LLM"""
        prompt = (
            f"Verify this legal Q&A for accuracy. If incorrect, provide the corrected answer.\n"
            f"Return ONLY a JSON object: {{\"is_valid\": true/false, \"corrected_answer\": \"...\", \"explanation\": \"...\"}}\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            f"Legal Context:\n{context}"
        )

        try:
            response = client.chat.completions.create(
                # extra_headers=OPENROUTER_HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1500
            )

            response_text = response.choices[0].message.content.strip()
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
                
            result = json.loads(response_text)
            
            final_answer = result.get("corrected_answer", answer) if not result.get("is_valid", True) else answer
            
            if final_answer and len(final_answer.strip()) > 10:
                return {
                    "input": original_input,
                    "output": final_answer
                }

        except Exception as e:
            logger.warning(f"⚠️ Verification failed for question: {question[:50]}... Error: {e}")
            # Keep original if verification fails
            return {
                "input": original_input,
                "output": answer
            }
        
        return None
    
    def save_verified_data(self, law_name: str, verified_qnas: List[Dict]):
        """Save verified Q&A data to file"""
        output_path = get_processed_path("verifier", law_name, "jsonl")
        save_jsonl(verified_qnas, output_path)
        logger.info(f"💾 Saved verified data to {output_path}")
    
    def load_verified_data(self, law_name: str) -> List[Dict]:
        """Load previously verified Q&A data"""
        output_path = get_processed_path("verifier", law_name, "jsonl")
        data = load_jsonl(output_path)
        logger.info(f"📂 Loaded {len(data)} verified Q&A pairs from {output_path}")
        return data

class ParaphraseAgent:
    """Generate paraphrases with better filtering"""
    
    def process(self, law_name: str) -> List[Dict]:
        """Process all verified Q&A pairs for a law and generate paraphrases"""
        logger.info(f"🔄 Paraphrasing Q&A for {law_name}")
        
        # Check if already processed
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        if os.path.exists(output_path):
            logger.info(f"📂 Loading existing paraphrased data for {law_name}")
            return self.load_paraphrased_data(law_name)
        
        # Load verified Q&A data from verifier
        verifier_path = get_processed_path("verifier", law_name, "jsonl")
        if not os.path.exists(verifier_path):
            logger.error(f"❌ No verified data found for {law_name}. Run verifier first.")
            return []
        
        validated_qnas = load_jsonl(verifier_path)
        if not validated_qnas:
            logger.warning(f"⚠️ No verified Q&A pairs found for {law_name}")
            return []
        
        # Load sections for context
        extractor_path = get_processed_path("extractor", law_name)
        extractor_data = load_json(extractor_path)
        sections = extractor_data.get("sections", [])
        
        logger.info(f"🔄 Paraphrasing {len(validated_qnas)} Q&A pairs")
        all_pairs = []

        for i, qna in enumerate(validated_qnas, 1):
            logger.info(f"🔄 Paraphrasing Q&A {i}/{len(validated_qnas)}")
            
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
                    break
            
            for para_q in paraphrases:
                if isinstance(para_q, str) and len(para_q.strip()) > 10:
                    all_pairs.append({
                        "input": f"{section_context}Question: {para_q}",
                        "output": answer
                    })

        # Filter similar questions
        filtered_pairs = filter_similar_questions(all_pairs, threshold=0.85)
        
        # Save paraphrased data
        if filtered_pairs:
            self.save_paraphrased_data(law_name, filtered_pairs)
            logger.info(f"✅ Generated {len(filtered_pairs)} unique Q&A pairs for {law_name}")
        
        return filtered_pairs
    
    def _generate_paraphrases(self, question: str) -> List[str]:
        """Generate paraphrases for a question"""
        prompt = (
            f"Generate 2-3 paraphrased versions of this legal question. Keep the same meaning and legal context.\n"
            f"Return ONLY a JSON array of strings: [\"question1\", \"question2\", \"question3\"]\n\n"
            f"Original Question: {question}"
        )

        try:
            response = client.chat.completions.create(
                # extra_headers=OPENROUTER_HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=1000
            )

            response_text = response.choices[0].message.content.strip()
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
                
            paraphrases = json.loads(response_text)
            return paraphrases if isinstance(paraphrases, list) else []

        except Exception as e:
            logger.warning(f"⚠️ Paraphrasing failed: {e}")
            return []
    
    def save_paraphrased_data(self, law_name: str, paraphrased_qnas: List[Dict]):
        """Save paraphrased Q&A data to file"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        save_jsonl(paraphrased_qnas, output_path)
        logger.info(f"💾 Saved paraphrased data to {output_path}")
    
    def load_paraphrased_data(self, law_name: str) -> List[Dict]:
        """Load previously paraphrased Q&A data"""
        output_path = get_processed_path("paraphraser", law_name, "jsonl")
        data = load_jsonl(output_path)
        logger.info(f"📂 Loaded {len(data)} paraphrased Q&A pairs from {output_path}")
        return data

# === Main Pipeline ===
class RAGSFTPipeline:
    """Main pipeline orchestrator with improved error handling and performance"""
    
    def __init__(self, vector_db_path: str = "./vector_db"):
        self.vector_db = VectorDatabase(persist_directory=vector_db_path)
        self.extractor = ExtractorAgent()
        self.qna_generator = QnAGeneratorAgent(self.vector_db)
        self.verifier = VerifierAgent(self.vector_db)
        self.paraphraser = ParaphraseAgent()
    
    def run(self, laws: List[str], reset_db: bool = False, start_from: str = "extractor"):
        """Run the complete multi-agent pipeline with file-based data flow"""
        logger.info("🚀 Starting Multi-Agent Legal Dataset Pipeline with RAG")
        
        if reset_db:
            self.vector_db.reset_collection()
        
        # Define agent order
        agents = ["extractor", "qna_generator", "verifier", "paraphraser"]
        
        # Find starting point
        if start_from not in agents:
            logger.error(f"❌ Invalid start_from: {start_from}. Must be one of {agents}")
            return None
        
        start_index = agents.index(start_from)
        agents_to_run = agents[start_index:]
        
        logger.info(f"🔄 Running agents: {agents_to_run}")
        
        all_results = {}
        
        for law_path in laws:
            if not os.path.exists(law_path):
                logger.error(f"❌ File not found: {law_path}")
                continue
                
            law_name = get_law_name_from_path(law_path)
            logger.info(f"\n📘 Processing law: {law_name}")

            try:
                # Step 1: Extract sections (if starting from extractor)
                if "extractor" in agents_to_run:
                    logger.info(f"📖 Running ExtractorAgent for {law_name}")
                    flat_sections = self.extractor.process(law_path, law_name)
                    if not flat_sections:
                        logger.error(f"❌ No sections extracted from {law_name}")
                        continue
                    
                    # Store in vector database
                    storage_success = self.vector_db.add_sections(flat_sections)
                    if not storage_success:
                        logger.warning("⚠️ Issues storing sections in vector DB, continuing anyway")
                    
                    # Get updated stats
                    stats = self.vector_db.get_collection_stats()
                    logger.info(f"📊 Vector DB now contains {stats['total_documents']} documents")
                
                # Step 2: Generate Q&A pairs
                if "qna_generator" in agents_to_run:
                    logger.info(f"🤖 Running QnAGeneratorAgent for {law_name}")
                    qna_pairs = self.qna_generator.process(law_name)
                    if not qna_pairs:
                        logger.warning(f"⚠️ No Q&A pairs generated for {law_name}")
                
                # Step 3: Verify Q&A pairs
                if "verifier" in agents_to_run:
                    logger.info(f"🔍 Running VerifierAgent for {law_name}")
                    verified_pairs = self.verifier.process(law_name)
                    if not verified_pairs:
                        logger.warning(f"⚠️ No Q&A pairs verified for {law_name}")
                
                # Step 4: Paraphrase Q&A pairs
                if "paraphraser" in agents_to_run:
                    logger.info(f"🔄 Running ParaphraseAgent for {law_name}")
                    final_pairs = self.paraphraser.process(law_name)
                    if final_pairs:
                        # Save final results
                        summary = self._save_final_results(law_name, final_pairs)
                        all_results[law_name] = summary
                    else:
                        logger.warning(f"⚠️ No final Q&A pairs for {law_name}")
                    
            except Exception as e:
                logger.error(f"❌ Error processing {law_name}: {e}")
                continue
        
        # Save overall pipeline summary
        if all_results:
            return self._save_pipeline_summary(all_results)
        
        return None
    
    def _save_final_results(self, law_name: str, final_qnas: List[Dict]) -> Dict:
        """Save final results and return summary"""
        # Create output directory
        os.makedirs("./dataset", exist_ok=True)
        
        # Save final Q&A pairs
        output_path = f"./dataset/{law_name}_qna_final.jsonl"
        save_jsonl(final_qnas, output_path)
        logger.info(f"💾 Saved {len(final_qnas)} final Q&A pairs to {output_path}")
        
        # Load extractor data for summary
        extractor_data = load_json(get_processed_path("extractor", law_name))
        sections = extractor_data.get("sections", [])
        
        # Create summary
        summary = {
            "law_name": law_name,
            "structure": {
                "total_sections": len(sections),
                "sections_with_content": len([s for s in sections if s.get('text', '').strip()])
            },
            "processing": {
                "total_qna_pairs": len(final_qnas),
                "vector_db_documents": self.vector_db.get_collection_stats()['total_documents']
            },
            "files": {
                "qna_output": output_path,
                "extractor_data": get_processed_path("extractor", law_name),
                "qna_generator_data": get_processed_path("qna_generator", law_name, "jsonl"),
                "verifier_data": get_processed_path("verifier", law_name, "jsonl"),
                "paraphraser_data": get_processed_path("paraphraser", law_name, "jsonl")
            },
            "metadata": {
                "embedding_model": MODEL_NAME,
                "sections_summary": [
                    {
                        "section_id": section.get('section_id', ''),
                        "title": section.get('title', ''),
                        "text_length": len(section.get('text', '')),
                        "metadata": section.get('metadata', ''),
                    }
                    for section in sections[:10]  # Limit to first 10 for summary
                ]
            }
        }
        
        # Save detailed summary
        summary_path = f"./dataset/{law_name}_summary.json"
        save_json(summary, summary_path)
        logger.info(f"📊 Summary saved to {summary_path}")
        
        return summary
    
    def _save_pipeline_summary(self, all_results: Dict) -> Dict:
        """Save overall pipeline summary"""
        pipeline_summary = {
            "pipeline_info": {
                "total_laws_processed": len(all_results),
                "total_qna_pairs": sum(r['processing']['total_qna_pairs'] for r in all_results.values()),
                "total_sections": sum(r['structure']['total_sections'] for r in all_results.values())
            },
            "configuration": {
                "vector_db_path": self.vector_db.persist_directory,
                "embedding_model": MODEL_NAME,
                "processed_data_path": "./data/processed"
            },
            "results": all_results
        }
        
        with open("./dataset/pipeline_summary.json", 'w', encoding='utf-8') as f:
            json.dump(pipeline_summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\n🎯 Pipeline Summary:")
        logger.info(f"   Laws processed: {pipeline_summary['pipeline_info']['total_laws_processed']}")
        logger.info(f"   Total sections: {pipeline_summary['pipeline_info']['total_sections']}")
        logger.info(f"   Total Q&A pairs: {pipeline_summary['pipeline_info']['total_qna_pairs']}")
        logger.info(f"   Vector DB: {pipeline_summary['configuration']['vector_db_path']}")
        logger.info(f"   Processed data: {pipeline_summary['configuration']['processed_data_path']}")
        
        return pipeline_summary

# === Usage Example ===
if __name__ == "__main__":
    # Setup
    laws = [
        "./data/raw/indian_contract_act_1872-pages-deleted.pdf",
        # Add more PDF paths here
    ]
    
    # Ensure directories exist
    os.makedirs("./dataset", exist_ok=True)
    os.makedirs("./vector_db", exist_ok=True)
    os.makedirs("./data/processed", exist_ok=True)
    
    # Run pipeline
    pipeline = RAGSFTPipeline(vector_db_path="./vector_db")
    
    # Run complete pipeline from start
    # pipeline.run(laws, reset_db=True, start_from="extractor")
    
    # Or run from a specific agent (useful for resuming)
    # pipeline.run(laws, reset_db=False, start_from="qna_generator")
    # pipeline.run(laws, reset_db=False, start_from="verifier")
    # pipeline.run(laws, reset_db=False, start_from="paraphraser")
    
    # Example: Run complete pipeline
    pipeline.run(laws, reset_db=True, start_from="extractor")