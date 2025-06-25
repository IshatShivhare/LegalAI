import os
from dotenv import load_dotenv
import json
import re
import uuid
import fitz  # PyMuPDF
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
import chromadb
from chromadb.config import Settings
import numpy as np
import pickle
from pathlib import Path
import logging

# === Setup Logging ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# === Config ===
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
YOUR_SITE_URL = "<YOUR_SITE_URL>"
YOUR_SITE_NAME = "<YOUR_SITE_NAME>"

# === Embedding Setup ===
MODEL_NAME = 'all-MiniLM-L6-v2'
embedder = SentenceTransformer(MODEL_NAME)

# === OpenRouter Setup ===
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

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
                "preamble": section.get("preamble", "")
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
                        'preamble': metadata.get('preamble', ''),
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
    """Extracts and structures legal sections from PDF with chunking for large documents"""
    
    def __init__(self):
        self.max_text_length = 25000  # Reduced for better LLM handling
        self.overlap_size = 2000  # Overlap between chunks to avoid cutting sections
    
    def process(self, law_path: str, law_name: str) -> List[Dict]:
        """Process a law PDF and return flattened sections with chunking support"""
        logger.info(f"📖 Extracting sections from {law_name}...")
        
        try:
            # Extract full text from PDF
            full_text = self._extract_text_from_pdf(law_path)
            if not full_text:
                logger.warning(f"⚠️ No text extracted from {law_path}")
                return []
            
            logger.info(f"📄 Extracted {len(full_text.split())} words from PDF")
            
            # Extract preamble first
            preamble = self._extract_preamble(full_text)
            logger.info(f"📝 Extracted preamble: {len(preamble)} characters")
            
            # Split document into section-aware chunks
            sections = self._extract_sections_chunked(full_text, law_name, preamble)
            
            logger.info(f"✅ Successfully extracted {len(sections)} sections from {law_name}")
            return sections
            
        except Exception as e:
            logger.error(f"❌ Error in extractor agent: {e}")
            return []
    
    def _extract_text_from_pdf(self, law_path: str) -> str:
        """Extract text from PDF with error handling"""
        try:
            with fitz.open(law_path) as doc:
                full_text = ""
                for page_num, page in enumerate(doc):
                    try:
                        page_text = page.get_text()
                        if page_text.strip():
                            full_text += f"\n{page_text}"
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num + 1}: {e}")
                        continue
                        
                return full_text.strip()
                
        except Exception as e:
            logger.error(f"Error opening PDF {law_path}: {e}")
            return ""
    
    def _extract_preamble(self, full_text: str) -> str:
        """Extract preamble from the beginning of the document"""
        lines = full_text.split('\n')
        preamble_lines = []
        
        # Look for the first section (number followed by dot)
        section_pattern = r'^\s*\d+\.\s+'
        
        for line in lines:
            if re.match(section_pattern, line.strip()):
                break
            preamble_lines.append(line)
        
        preamble = '\n'.join(preamble_lines).strip()
        
        # Clean up preamble - remove excessive whitespace and page markers
        preamble = re.sub(r'\n\s*\n\s*\n', '\n\n', preamble)
        preamble = re.sub(r'--- Page \d+ ---', '', preamble)
        
        return preamble
    
    def _extract_sections_chunked(self, full_text: str, law_name: str, preamble: str) -> List[Dict]:
        """Extract sections using intelligent chunking to handle large documents"""
        
        # First, identify all section boundaries
        section_boundaries = self._find_section_boundaries(full_text)
        
        if not section_boundaries:
            logger.warning("No section boundaries found, processing as single chunk")
            return self._process_single_chunk(full_text, law_name, preamble)
        
        logger.info(f"📍 Found {len(section_boundaries)} section boundaries")
        
        # Group sections into chunks that respect size limits
        chunks = self._create_section_chunks(full_text, section_boundaries)
        
        all_sections = []
        for i, chunk in enumerate(chunks):
            logger.info(f"🔄 Processing chunk {i+1}/{len(chunks)} ({len(chunk.split())} words)")
            
            chunk_sections = self._process_chunk_with_llm(chunk, law_name, preamble)
            if chunk_sections:
                all_sections.extend(chunk_sections)
        
        return all_sections
    
    def _find_section_boundaries(self, text: str) -> List[Tuple[int, str]]:
        """Find all section boundaries in the text"""
        lines = text.split('\n')
        boundaries = []
        
        # Pattern for section headers: number followed by dot
        section_pattern = r'^\s*(\d+)\.\s+(.+?)$'
        
        for i, line in enumerate(lines):
            match = re.match(section_pattern, line.strip())
            if match:
                section_num = match.group(1)
                section_title = match.group(2).strip()
                boundaries.append((i, f"{section_num}. {section_title}"))
        
        return boundaries
    
    def _create_section_chunks(self, text: str, boundaries: List[Tuple[int, str]]) -> List[str]:
        """Create chunks that respect section boundaries and size limits"""
        lines = text.split('\n')
        chunks = []
        current_chunk_lines = []
        current_size = 0
        
        for i, (boundary_line_idx, section_header) in enumerate(boundaries):
            # Determine end of current section
            if i + 1 < len(boundaries):
                next_boundary = boundaries[i + 1][0]
                section_lines = lines[boundary_line_idx:next_boundary]
            else:
                section_lines = lines[boundary_line_idx:]
            
            section_text = '\n'.join(section_lines)
            section_size = len(section_text)
            
            # If adding this section would exceed limit, save current chunk
            if current_size + section_size > self.max_text_length and current_chunk_lines:
                chunks.append('\n'.join(current_chunk_lines))
                current_chunk_lines = []
                current_size = 0
            
            # Add section to current chunk
            current_chunk_lines.extend(section_lines)
            current_size += section_size
        
        # Add final chunk if not empty
        if current_chunk_lines:
            chunks.append('\n'.join(current_chunk_lines))
        
        return chunks
    
    def _process_chunk_with_llm(self, chunk_text: str, law_name: str, preamble: str) -> List[Dict]:
        """Process a single chunk with LLM"""
        
        prompt = self._get_chunk_extraction_prompt(law_name, chunk_text, preamble)
        
        try:
            response = client.chat.completions.create(
                model="google/gemini-2.0-flash-exp:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            
            response_text = response.choices[0].message.content.strip()
            parsed_response = self._parse_llm_response(response_text)
            
            if parsed_response and 'sections' in parsed_response:
                return parsed_response['sections']
            else:
                logger.warning("No valid sections found in chunk response")
                return []
                
        except Exception as e:
            logger.error(f"⚠️ LLM processing failed for chunk: {e}")
            return []
    
    def _process_single_chunk(self, text: str, law_name: str, preamble: str) -> List[Dict]:
        """Fallback for when no section boundaries are found"""
        
        # Truncate if too long
        if len(text) > self.max_text_length:
            text = text[:self.max_text_length] + "\n[TEXT TRUNCATED]"
        
        return self._process_chunk_with_llm(text, law_name, preamble)
    
    def _get_chunk_extraction_prompt(self, law_name: str, chunk_text: str, preamble: str) -> str:
        return f"""You are an AI legal document processor. Extract ALL sections from this chunk of a legal document.

IMPORTANT CONTEXT:
- Act Name: {law_name}
- Preamble: {preamble[:500]}{"..." if len(preamble) > 500 else ""}

CRITICAL: Return ONLY a valid JSON object with this EXACT structure:
{{
  "sections": [
    {{
      "act": "{law_name}",
      "section_id": "section number (e.g., '1', '2', '15A')",
      "title": "section title or heading",
      "text": "complete text content of the section including sub-sections",
      "metadata": "any relevant metadata like illustrations, amendments, etc.",
      "preamble": "{preamble[:200]}{"..." if len(preamble) > 200 else ""}"
    }}
  ]
}}

EXTRACTION RULES:
1. Look for sections starting with numbers followed by a dot (e.g., "1.", "2.", "15A.")
2. Extract the complete text of each section including all sub-sections and clauses
3. Include section title/heading after the number
4. Preserve all legal text - do not summarize
5. Include any metadata like illustrations, state amendments, effective dates
6. If a field is empty, use empty string ""
7. Ensure valid JSON - escape quotes and special characters

Document chunk to analyze:
{chunk_text}"""
    
    def _parse_llm_response(self, response_text: str) -> Optional[Dict]:
        """Parse and validate LLM response"""
        try:
            json_text = response_text
            if "```json" in json_text:
                json_text = json_text.split("```json")[1].split("```")[0]
            elif "```" in json_text:
                json_text = json_text.split("```")[1].split("```")[0]
            json_text = json_text.strip()
            
            structured = json.loads(json_text)
            
            if not self._validate_structure(structured):
                logger.warning("⚠️ Invalid structure returned by LLM")
                return None
                
            return structured
            
        except json.JSONDecodeError as e:
            logger.error(f"⚠️ LLM JSON decode failed: {e}")
            return self._attempt_json_repair(response_text)
        except Exception as e:
            logger.error(f"⚠️ Error parsing LLM response: {e}")
            return None
    
    def _validate_structure(self, structured: Dict) -> bool:
        """Validate the structure returned by LLM"""
        if not isinstance(structured, dict):
            return False
            
        if 'sections' not in structured:
            return False
        
        if not isinstance(structured['sections'], list):
            return False
        
        # Validate each section has required fields
        for section in structured['sections']:
            if not isinstance(section, dict):
                return False
            required_fields = ['act', 'section_id', 'title', 'text']
            for field in required_fields:
                if field not in section:
                    logger.warning(f"Missing required field in section: {field}")
                    return False
        
        return True
    
    def _attempt_json_repair(self, response_text: str) -> Optional[Dict]:
        """Attempt to repair common JSON issues"""
        try:
            # Remove common prefixes/suffixes
            text = response_text.strip()
            
            # Find JSON boundaries
            start_idx = text.find('{')
            end_idx = text.rfind('}')
            
            if start_idx != -1 and end_idx != -1:
                json_text = text[start_idx:end_idx+1]
                # Try to fix common issues
                json_text = json_text.replace('\n', '\\n')
                json_text = json_text.replace('\t', '\\t')
                return json.loads(json_text)
                
        except Exception:
            pass
        
        logger.error("Could not repair JSON response")
        return None
    
class QnAGeneratorAgent:
    """Generate Q&A with RAG context"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
    
    def process(self, section: Dict) -> List[Dict]:
        logger.info(f"🤖 Generating Q&A for section {section.get('section_id', 'unknown')}")
        
        # Get related sections using RAG
        related_sections = self.vector_db.query(
            f"{section['title']} {section['text'][:500]}", 
            n_results=2
        )
        
        # Build context with related sections
        context = f"Preamble:\n{section.get('preamble', '')}\n\nPrimary Section:\n{section['text'][:3000]}\n\n"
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
                        "input": f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nPreamble: {section.get('preamble', '')}\nContext:\n{section['text'][:4000]}\n\nQuestion: {item['question']}",
                        "output": item["answer"]
                    })
            
            logger.info(f"✅ Generated {len(sft_qnas)} Q&A pairs")
            return sft_qnas
            
        except Exception as e:
            logger.error(f"⚠️ Q&A generation failed: {e}")
            return []

class VerifierAgent:
    """Verify Q&A accuracy with RAG support"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
    
    def process(self, qna_list: List[Dict], section: Dict) -> List[Dict]:
        if not qna_list:
            return []
            
        logger.info(f"🔍 Verifying {len(qna_list)} Q&A pairs")
        verified_pairs = []

        for qna in qna_list:
            question = qna["input"].split("Question:")[-1].strip()
            answer = qna["output"]

            # Get additional context for verification
            related_sections = self.vector_db.query(question, n_results=2)
            verification_context = section['text'][:3000]
            
            if related_sections:
                verification_context += "\n\nAdditional Context:\n"
                for rel_sec in related_sections[:1]:
                    verification_context += f"{rel_sec['text'][:1000]}\n"

            verified_qna = self._verify_with_llm(question, answer, verification_context, section)
            if verified_qna:
                verified_pairs.append(verified_qna)

        logger.info(f"✅ Verified {len(verified_pairs)} Q&A pairs")
        return verified_pairs
    
    def _verify_with_llm(self, question: str, answer: str, context: str, section: Dict) -> Optional[Dict]:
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
                    "input": f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nPreamble: {section.get('preamble', '')}\nContext:\n{section['text'][:4000]}\n\nQuestion: {question}",
                    "output": final_answer
                }

        except Exception as e:
            logger.warning(f"⚠️ Verification failed for question: {question[:50]}... Error: {e}")
            # Keep original if verification fails
            return {
                "input": f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nPreamble: {section.get('preamble', '')}\nContext:\n{section['text'][:4000]}\n\nQuestion: {question}",
                "output": answer
            }
        
        return None

class ParaphraseAgent:
    """Generate paraphrases with better filtering"""
    
    def process(self, validated_qnas: List[Dict], section: Dict) -> List[Dict]:
        if not validated_qnas:
            return []
            
        logger.info(f"🔄 Paraphrasing {len(validated_qnas)} Q&A pairs")
        all_pairs = []

        for qna in validated_qnas:
            original_question = qna["input"].split("Question:")[-1].strip()
            answer = qna["output"]

            # Add original question first
            all_pairs.append(qna)
            
            # Generate paraphrases
            paraphrases = self._generate_paraphrases(original_question)
            
            for para_q in paraphrases:
                if isinstance(para_q, str) and len(para_q.strip()) > 10:
                    all_pairs.append({
                        "input": f"Act: {section['act']}\nSection: {section['section_id']} - {section['title']}\nPreamble: {section.get('preamble', '')}\nContext:\n{section['text'][:4000]}\n\nQuestion: {para_q}",
                        "output": answer
                    })

        # Filter similar questions
        filtered_pairs = filter_similar_questions(all_pairs, threshold=0.85)
        logger.info(f"✅ Generated {len(filtered_pairs)} unique Q&A pairs after filtering")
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

# === Main Pipeline ===
class RAGSFTPipeline:
    """Main pipeline orchestrator with improved error handling and performance"""
    
    def __init__(self, vector_db_path: str = "./vector_db"):
        self.vector_db = VectorDatabase(persist_directory=vector_db_path)
        self.extractor = ExtractorAgent()
        self.qna_generator = QnAGeneratorAgent(self.vector_db)
        self.verifier = VerifierAgent(self.vector_db)
        self.paraphraser = ParaphraseAgent()
    
    def run(self, laws: List[str], reset_db: bool = False):
        """Run the complete multi-agent pipeline with improved flow"""
        logger.info("🚀 Starting Multi-Agent Legal Dataset Pipeline with RAG")
        
        if reset_db:
            self.vector_db.reset_collection()
        
        all_results = {}
        
        for law_path in laws:
            if not os.path.exists(law_path):
                logger.error(f"❌ File not found: {law_path}")
                continue
                
            law_name = os.path.splitext(os.path.basename(law_path))[0]
            logger.info(f"\n📘 Processing law: {law_name}")

            try:
                # Step 1: Extract and flatten sections
                flat_sections = self.extractor.process(law_path, law_name)
                if not flat_sections:
                    logger.error(f"❌ No sections extracted from {law_name}")
                    continue

                logger.info(f"📄 Extracted {len(flat_sections)} sections from {law_name}")

                # Step 2: Store in vector database
                storage_success = self.vector_db.add_sections(flat_sections)
                if not storage_success:
                    logger.warning("⚠️ Issues storing sections in vector DB, continuing anyway")
                
                # Step 3: Get updated stats
                stats = self.vector_db.get_collection_stats()
                logger.info(f"📊 Vector DB now contains {stats['total_documents']} documents")

                # Step 4: Generate Q&A pairs
                all_qnas = self._process_sections_for_qna(flat_sections)

                # Step 5: Save results
                if all_qnas:
                    summary = self._save_results(law_name, flat_sections, all_qnas, stats)
                    all_results[law_name] = summary
                else:
                    logger.error(f"❌ No Q&A pairs generated for {law_name}")
                    
            except Exception as e:
                logger.error(f"❌ Error processing {law_name}: {e}")
                continue
        
        # Save overall pipeline summary
        if all_results:
            return self._save_pipeline_summary(all_results)
        
        return None
    
    def _process_sections_for_qna(self, sections: List[Dict]) -> List[Dict]:
        """Process sections to generate Q&A pairs"""
        all_qnas = []
        total_sections = len(sections)
        
        for idx, section in enumerate(sections, 1):
            logger.info(f"\n📝 Processing section {idx}/{total_sections}: "
                       f"Section {section.get('section_id', 'N/A')} - {section.get('title', 'Untitled')}")
            
            # Skip sections with insufficient content
            if not section.get('text') or len(section['text'].strip()) < 20:
                logger.info("⏭️ Skipping section with insufficient content")
                continue
                
            try:
                # Generate Q&A
                qna_list = self.qna_generator.process(section)
                if not qna_list:
                    logger.info("⏭️ No Q&A generated for this section")
                    continue
                
                # Verify Q&A
                verified_qnas = self.verifier.process(qna_list, section)
                if not verified_qnas:
                    logger.info("⏭️ No Q&A passed verification")
                    continue
                
                # Paraphrase and finalize
                final_qnas = self.paraphraser.process(verified_qnas, section)
                if final_qnas:
                    all_qnas.extend(final_qnas)
                    logger.info(f"✅ Section complete: {len(final_qnas)} final Q&A pairs")
                else:
                    logger.info("⏭️ No Q&A survived paraphrasing")
                
            except Exception as e:
                logger.error(f"⚠️ Error processing section {idx}: {e}")
                continue
        
        logger.info(f"\n🎯 Total Q&A pairs generated: {len(all_qnas)}")
        return all_qnas
    
    def _save_results(self, law_name: str, sections: List[Dict], qnas: List[Dict], stats: Dict) -> Dict:
        """Save results and return summary"""
        # Create output directory
        os.makedirs("./dataset", exist_ok=True)
        
        # Save Q&A pairs
        output_path = f"./dataset/{law_name}_qna_final.jsonl"
        save_jsonl(qnas, output_path)
        logger.info(f"💾 Saved {len(qnas)} Q&A pairs to {output_path}")
        
        # Create summary
        summary = {
            "law_name": law_name,
            "structure": {
                "total_sections": len(sections),
                "sections_with_content": len([s for s in sections if s.get('text', '').strip()])
            },
            "processing": {
                "total_qna_pairs": len(qnas),
                "vector_db_documents": stats['total_documents']
            },
            "files": {
                "qna_output": output_path
            },
            "metadata": {
                "embedding_model": MODEL_NAME,
                "sections_summary": [
                    {
                        "section_id": section.get('section_id', ''),
                        "title": section.get('title', ''),
                        "text_length": len(section.get('text', '')),
                        "metadata": section.get('metadata', ''),
                        "preamble": section.get('preamble', '')
                    }
                    for section in sections[:10]  # Limit to first 10 for summary
                ]
            }
        }
        
        # Save detailed summary
        summary_path = f"./dataset/{law_name}_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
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
                "embedding_model": MODEL_NAME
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
        
        return pipeline_summary   

# === Usage Example ===
if __name__ == "__main__":
    # Setup
    laws = [
        "./Data/Raw/indian_contract_act_1872-pages-deleted.pdf",
        # Add more PDF paths here
    ]
    
    # Ensure directories exist
    os.makedirs("./dataset", exist_ok=True)
    os.makedirs("./vector_db", exist_ok=True)
    
    # Run pipeline
    pipeline = RAGSFTPipeline(vector_db_path="./vector_db")
    pipeline.run(laws, reset_db=True)  # Set reset_db=False to keep existing embeddings