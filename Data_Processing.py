import os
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
OPENROUTER_API_KEY = "<OPENROUTER_API_KEY>"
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
        
        # Create persistent client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize or get collection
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
        """Reset collection for fresh start"""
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
        """Store sections in ChromaDB with proper error handling"""
        if not sections:
            logger.warning("⚠️ No sections provided to store")
            return False
            
        documents = []
        metadatas = []
        ids = []
        
        for section in sections:
            # Validate section has required text content
            text_content = section.get('text', '').strip()
            if not text_content or len(text_content) < 10:
                logger.debug(f"Skipping section {section.get('section_id', 'unknown')}: insufficient content")
                continue
            
            # Generate unique ID
            act_safe = section.get('act', 'unknown').replace(' ', '_')[:50]
            section_id = str(section.get('section_id', 'unknown')).replace(' ', '_')[:20]
            doc_id = f"{act_safe}_{section_id}_{uuid.uuid4().hex[:8]}"
            
            # Prepare metadata with safe defaults
            metadata = {
                "act": section.get("act", ""),
                "part_number": section.get("part", {}).get("number", "") if section.get("part") else "",
                "part_title": section.get("part", {}).get("title", "") if section.get("part") else "",
                "chapter_number": section.get("chapter", {}).get("number", "") if section.get("chapter") else "",
                "chapter_title": section.get("chapter", {}).get("title", "") if section.get("chapter") else "",
                "section_id": str(section.get("section_id", "")),
                "title": section.get("title", ""),
                "text_length": len(text_content),
                "preamble": section.get("preamble", "")
            }
            
            # Add any additional metadata
            if section.get("metadata"):
                metadata["additional_metadata"] = str(section["metadata"])
            
            documents.append(text_content)
            metadatas.append(metadata)
            ids.append(doc_id)
        
        if not documents:
            logger.warning("⚠️ No valid documents to store after filtering")
            return False
        
        try:
            # Add in batches to avoid memory issues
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
        """Retrieve relevant sections from ChromaDB"""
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
                    
                    # Reconstruct the original section format
                    part_info = None
                    if metadata.get('part_number') or metadata.get('part_title'):
                        part_info = {
                            "number": metadata.get('part_number', ''),
                            "title": metadata.get('part_title', '')
                        }
                    
                    chapter_info = None
                    if metadata.get('chapter_number') or metadata.get('chapter_title'):
                        chapter_info = {
                            "number": metadata.get('chapter_number', ''),
                            "title": metadata.get('chapter_title', '')
                        }
                    
                    retrieved_sections.append({
                        'text': doc,
                        'act': metadata.get('act', ''),
                        'part': part_info,
                        'chapter': chapter_info,
                        'section_id': metadata.get('section_id', ''),
                        'title': metadata.get('title', ''),
                        'metadata': metadata.get('additional_metadata', {}),
                        'preamble': metadata.get('preamble', ''),
                        'similarity_score': 1 - distance
                    })
            
            return retrieved_sections
            
        except Exception as e:
            logger.error(f"⚠️ Error retrieving from vector DB: {e}")
            return []
    
    def get_collection_stats(self):
        """Get collection statistics"""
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
    """Extracts and structures legal sections from PDF and flattens to the new format"""
    
    def __init__(self):
        self.max_text_length = 50000 
    
    def process(self, law_path: str, law_name: str) -> List[Dict]:
        """Process a law PDF and return flattened sections"""
        logger.info(f"📖 Extracting sections from {law_name}...")
        
        try:
            # Extract full text from PDF
            full_text = self._extract_text_from_pdf(law_path)
            if not full_text:
                logger.warning(f"⚠️ No text extracted from {law_path}")
                return []
            
            # Process with LLM to get structured format
            structured_law = self._process_with_llm(full_text, law_name)
            if not structured_law:
                logger.warning(f"⚠️ LLM processing failed for {law_name}")
                return []
            
            # Flatten to section format
            flat_sections = self._flatten_sections(structured_law)
            
            logger.info(f"✅ Successfully extracted {len(flat_sections)} sections from {law_name}")
            return flat_sections
            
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
                            full_text += f"\n--- Page {page_num + 1} ---\n{page_text}"
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num + 1}: {e}")
                        continue
                        
                return full_text.strip()
                
        except Exception as e:
            logger.error(f"Error opening PDF {law_path}: {e}")
            return ""
    
    def _process_with_llm(self, full_text: str, law_name: str) -> Optional[Dict]:
        """Process entire document with LLM to extract hierarchical structure"""
        
        # Clean and truncate text if necessary
        text_to_process = clean_text(full_text)
        if len(text_to_process) > self.max_text_length:
            logger.warning(f"Text truncated from {len(text_to_process)} to {self.max_text_length} characters")
            text_to_process = text_to_process[:self.max_text_length] + "\n[TEXT TRUNCATED]"
        
        prompt = self._get_extraction_prompt(law_name, text_to_process)
        
        try:
            response = client.chat.completions.create(
                # extra_headers=OPENROUTER_HEADERS,
                model="google/gemini-2.0-flash-exp:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            
            response_text = response.choices[0].message.content.strip()
            return self._parse_llm_response(response_text)
                
        except Exception as e:
            logger.error(f"⚠️ LLM processing failed: {e}")
            return None
    
    def _get_extraction_prompt(self, law_name: str, text_to_process: str) -> str:
        """Generate the extraction prompt for the LLM"""
        return f"""You are an AI legal document processor. Analyze the following legal document and structure it hierarchically.

CRITICAL: Return ONLY a valid JSON object with this EXACT structure:

{{
    "law_name": "{law_name}",
    "preamble": "document preamble or introduction",
    "parts": [
        {{
            "part_number": "part identifier or number",
            "part_title": "title of the part",
            "chapters": [
                {{
                    "chapter_number": "chapter identifier or number",
                    "chapter_title": "title of the chapter",
                    "sections": [
                        {{
                            "section_number": "section identifier or number",
                            "section_name": "name or title of the section",
                            "text": "complete text content of the section",
                            "metadata": "any relevant metadata like amendments, dates, etc."
                        }}
                    ]
                }}
            ]
        }}
    ],
    "schedules": [
        {{
            "schedule_number": "schedule identifier",
            "schedule_title": "title of the schedule",
            "content": "complete content of the schedule",
            "metadata": "any relevant metadata"
        }}
    ]
}}

EXTRACTION RULES:
1. If no parts exist, create ONE part: {{"part_number": "1", "part_title": "Main"}}
2. If no chapters exist, create ONE chapter: {{"chapter_number": "1", "chapter_title": "General"}}
3. Extract ALL identifiable sections with their complete text
4. Look for schedules, annexures, or appendices at the end
5. Preserve all legal text - do not summarize or truncate
6. Extract metadata like effective dates, amendments, jurisdiction
7. Ensure valid JSON format - escape quotes and special characters
8. If a field is empty, use empty string ""

Document to analyze:
{text_to_process}"""
    
    def _parse_llm_response(self, response_text: str) -> Optional[Dict]:
        """Parse and validate LLM response"""
        try:
            # Clean JSON response
            json_text = response_text
            if "```json" in json_text:
                json_text = json_text.split("```json")[1].split("```")[0]
            elif "```" in json_text:
                json_text = json_text.split("```")[1].split("```")[0]
            
            json_text = json_text.strip()
            
            # Parse JSON
            structured = json.loads(json_text)
            
            # Validate structure
            if not self._validate_structure(structured):
                logger.warning("⚠️ Invalid structure returned by LLM")
                return None
                
            return structured
                    
        except json.JSONDecodeError as e:
            logger.error(f"⚠️ LLM JSON decode failed: {e}")
            # Try to fix common JSON issues
            return self._attempt_json_repair(response_text)
        except Exception as e:
            logger.error(f"⚠️ Error parsing LLM response: {e}")
            return None
    
    def _validate_structure(self, structured: Dict) -> bool:
        """Validate the structure returned by LLM"""
        required_fields = ["law_name", "parts"]
        for field in required_fields:
            if field not in structured:
                logger.warning(f"Missing required field: {field}")
                return False
        
        # Ensure parts is a list
        if not isinstance(structured["parts"], list):
            logger.warning("Parts field must be a list")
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
                return json.loads(json_text)
                
        except Exception:
            pass
        
        logger.error("Could not repair JSON response")
        return None
    
    def _flatten_sections(self, structured_law: Dict) -> List[Dict]:
        """Convert hierarchical structure to flat section list optimized for vector DB"""
        flat_sections = []
        
        # Extract basic info
        act_name = structured_law.get("law_name", "Unknown Act")
        preamble = structured_law.get("preamble", "")
        
        # Process parts and chapters
        parts = structured_law.get("parts", [])
        if not parts:
            # Create default structure if none exists
            parts = [{"part_number": "1", "part_title": "Main", "chapters": []}]
        
        for part in parts:
            part_info = {
                "number": str(part.get("part_number", "")),
                "title": part.get("part_title", "")
            }
            
            chapters = part.get("chapters", [])
            if not chapters:
                # Create default chapter if none exists
                chapters = [{"chapter_number": "1", "chapter_title": "General", "sections": []}]
            
            for chapter in chapters:
                chapter_info = {
                    "number": str(chapter.get("chapter_number", "")),
                    "title": chapter.get("chapter_title", "")
                }
                
                # Process sections
                for section in chapter.get("sections", []):
                    section_text = section.get("text", "").strip()
                    if not section_text:
                        continue
                    
                    flat_sections.append({
                        "act": act_name,
                        "part": part_info,
                        "chapter": chapter_info,
                        "section_id": str(section.get("section_number", "")),
                        "title": section.get("section_name", ""),
                        "text": section_text,
                        "metadata": section.get("metadata", ""),
                        "preamble": preamble
                    })
        
        # Process schedules as separate sections
        for schedule in structured_law.get("schedules", []):
            schedule_content = schedule.get("content", "").strip()
            if not schedule_content:
                continue
                
            flat_sections.append({
                "act": act_name,
                "part": None,  # Schedules don't belong to parts
                "chapter": None,  # Schedules don't belong to chapters
                "section_id": str(schedule.get("schedule_number", "Schedule")),
                "title": schedule.get("schedule_title", "Schedule"),
                "text": schedule_content,
                "metadata": schedule.get("metadata", ""),
                "preamble": preamble
            })
        
        logger.info(f"Flattened {len(flat_sections)} sections from hierarchical structure")
        return flat_sections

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
        context = f"Primary Section:\n{section['text'][:3000]}\n\n"
        if related_sections:
            context += "Related Sections:\n"
            for rel_sec in related_sections:
                if rel_sec['section_id'] != section.get('section_id'):
                    context += f"- {rel_sec['title']}: {rel_sec['text'][:500]}...\n"
        
        prompt = (
            f"You are a legal expert creating training data. Based on the following content from "
            f"Act: '{section['act']}', Chapter: '{section['chapter']}', generate 5-7 real-life or factual-based legal questions "
            f"that practitioners or laymen might ask, with accurate answers.\n\n"
            f"Return ONLY a valid JSON array: [{{\"question\": \"...\", \"answer\": \"...\"}}, ...]\n\n"
            f"Context:\n{context}"
        )

        try:
            response = client.chat.completions.create(
                extra_headers=OPENROUTER_HEADERS,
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
                        "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text'][:2000]}\n\nQuestion: {item['question']}",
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
            verification_context = section['text'][:2000]
            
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
                extra_headers=OPENROUTER_HEADERS,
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
                    "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text'][:2000]}\n\nQuestion: {question}",
                    "output": final_answer
                }

        except Exception as e:
            logger.warning(f"⚠️ Verification failed for question: {question[:50]}... Error: {e}")
            # Keep original if verification fails
            return {
                "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text'][:2000]}\n\nQuestion: {question}",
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
                        "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text'][:2000]}\n\nQuestion: {para_q}",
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
                extra_headers=OPENROUTER_HEADERS,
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
                        "part": section.get('part', {}).get('number', '') if section.get('part') else '',
                        "chapter": section.get('chapter', {}).get('number', '') if section.get('chapter') else '',
                        "text_length": len(section.get('text', ''))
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
        "./laws/sample_act.pdf",
        # Add more PDF paths here
    ]
    
    # Ensure directories exist
    os.makedirs("./dataset", exist_ok=True)
    os.makedirs("./vector_db", exist_ok=True)
    
    # Run pipeline
    pipeline = RAGSFTPipeline(vector_db_path="./vector_db")
    pipeline.run(laws, reset_db=True)  # Set reset_db=False to keep existing embeddings