import os
import json
import re
import uuid
import fitz  # PyMuPDF
from typing import List, Dict, Optional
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
        documents = []
        metadatas = []
        ids = []
        
        for section in sections:
            if not section.get('text') or len(section['text'].strip()) < 10:
                continue  # Skip empty or very short sections
                
            doc_id = f"{section['act']}_{section['section_id']}_{uuid.uuid4().hex[:6]}"
            
            metadata = {
                "act": section["act"],
                "chapter": section.get("chapter", ""),
                "section_id": str(section["section_id"]),
                "title": section.get("title", ""),
                "text_length": len(section["text"])
            }
            
            documents.append(section["text"])
            metadatas.append(metadata)
            ids.append(doc_id)
        
        if documents:
            try:
                # Add in batches to avoid memory issues
                batch_size = 100
                for i in range(0, len(documents), batch_size):
                    batch_docs = documents[i:i+batch_size]
                    batch_metas = metadatas[i:i+batch_size]
                    batch_ids = ids[i:i+batch_size]
                    
                    self.collection.add(
                        documents=batch_docs,
                        metadatas=batch_metas,
                        ids=batch_ids
                    )
                
                logger.info(f"✅ Stored {len(documents)} sections in vector database")
                return True
            except Exception as e:
                logger.error(f"⚠️ Error storing in vector DB: {e}")
                return False
        else:
            logger.warning("⚠️ No valid documents to store")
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
                    
                    retrieved_sections.append({
                        'text': doc,
                        'metadata': metadata,
                        'similarity_score': 1 - distance,  # Convert distance to similarity
                        'act': metadata.get('act', ''),
                        'chapter': metadata.get('chapter', ''),
                        'section_id': metadata.get('section_id', ''),
                        'title': metadata.get('title', '')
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

def split_into_sections(full_text: str, act_name: str) -> List[Dict]:
    """Enhanced section splitting with better pattern matching"""
    # Clean the text first
    full_text = clean_text(full_text)
    
    # Multiple patterns for different document structures
    chapter_patterns = [
        r"(CHAPTER\s+[IVXLCDM]+\b[^\n]*)",
        r"(Chapter\s+\d+[^\n]*)",
        r"(PART\s+[IVXLCDM]+[^\n]*)",
        r"(Part\s+\d+[^\n]*)"
    ]
    
    section_patterns = [
        r"(\d+\.\s[^\n]*)",
        r"(Section\s+\d+[^\n]*)",
        r"(\(\d+\)[^\n]*)"
    ]
    
    # Try different patterns
    splits = None
    used_pattern = None
    
    for pattern in chapter_patterns:
        splits = re.split(pattern, full_text, flags=re.IGNORECASE)
        if len(splits) > 3:  # Found meaningful splits
            used_pattern = pattern
            break
    
    if not splits or len(splits) <= 1:
        # Fallback: split by sections only
        for pattern in section_patterns:
            splits = re.split(pattern, full_text, flags=re.IGNORECASE)
            if len(splits) > 3:
                used_pattern = pattern
                break
    
    structured = []
    
    if splits and len(splits) > 1:
        # Process splits
        preface = splits[0].strip()
        if preface and len(preface) > 50:
            structured.append({
                "act": act_name,
                "chapter": "Introduction",
                "section_id": "0",
                "title": "Preface",
                "text": preface
            })

        for i in range(1, len(splits), 2):
            if i + 1 < len(splits):
                heading = splits[i].strip()
                content = splits[i + 1].strip()
                
                if content and len(content) > 30:
                    structured.append({
                        "act": act_name,
                        "chapter": heading,
                        "section_id": f"sec_{i//2}",
                        "title": heading,
                        "text": content
                    })
    else:
        # Fallback: treat entire text as one section
        if full_text and len(full_text) > 100:
            structured.append({
                "act": act_name,
                "chapter": "Main Content",
                "section_id": "1",
                "title": act_name,
                "text": full_text
            })

    logger.info(f"📑 Extracted {len(structured)} sections using pattern: {used_pattern}")
    return structured

# === Agent Classes ===
class ExtractorAgent:
    """Extracts and structures legal sections from PDF"""
    
    def process(self, law_path: str, law_name: str) -> List[Dict]:
        logger.info(f"📖 Extracting sections from {law_name}...")
        
        try:
            with fitz.open(law_path) as doc:
                full_text = "\n".join(page.get_text() for page in doc)
            
            if not full_text.strip():
                logger.warning(f"⚠️ No text extracted from {law_path}")
                return []
                
            structured_sections = split_into_sections(full_text, law_name)
            
            # Process sections with LLM for better structuring
            final_output = []
            for idx, sec in enumerate(structured_sections):
                if not sec.get('text') or len(sec['text'].strip()) < 50:
                    continue
                
                processed_section = self._process_with_llm(sec, idx)
                if processed_section:
                    final_output.append(processed_section)
            
            logger.info(f"✅ Processed {len(final_output)} sections")
            return final_output
            
        except Exception as e:
            logger.error(f"❌ Error in extractor agent: {e}")
            return []
    
    def _process_with_llm(self, section: Dict, idx: int) -> Optional[Dict]:
        """Process section with LLM for better structuring"""
        prompt = (
            "You are an AI legal document processor. Clean and structure this legal section.\n"
            "Return ONLY a valid JSON object with these fields: act, chapter, section_id, title, text\n"
            "Preserve all legal content but clean formatting issues.\n\n"
            f"Act: {section['act']}\nChapter: {section['chapter']}\nSection ID: {section['section_id']}\n"
            f"Title: {section['title']}\nText:\n{section['text'][:3000]}"
        )
        
        try:
            response = client.chat.completions.create(
                extra_headers=HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=2000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Clean and parse JSON
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            try:
                structured = json.loads(response_text.strip())
                return structured if isinstance(structured, dict) else section
            except json.JSONDecodeError:
                return section
                
        except Exception as e:
            logger.warning(f"⚠️ LLM processing failed for section {idx + 1}: {e}")
            return section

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
            f"Act: '{section['act']}', Chapter: '{section['chapter']}', generate 3-5 realistic legal questions "
            f"that practitioners might ask, with accurate answers.\n\n"
            f"Return ONLY a valid JSON array: [{{\"question\": \"...\", \"answer\": \"...\"}}, ...]\n\n"
            f"Context:\n{context}"
        )

        try:
            response = client.chat.completions.create(
                extra_headers=HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2000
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
                extra_headers=HEADERS,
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
                extra_headers=HEADERS,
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
    """Main pipeline orchestrator"""
    
    def __init__(self, vector_db_path: str = "./vector_db"):
        self.vector_db = VectorDatabase(persist_directory=vector_db_path)
        self.extractor = ExtractorAgent()
        self.qna_generator = QnAGeneratorAgent(self.vector_db)
        self.verifier = VerifierAgent(self.vector_db)
        self.paraphraser = ParaphraseAgent()
    
    def run(self, laws: List[str], reset_db: bool = False):
        """Run the complete multi-agent pipeline"""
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

            # Step 1: Extract sections
            structured_sections = self.extractor.process(law_path, law_name)
            if not structured_sections:
                logger.error(f"❌ No sections extracted from {law_name}")
                continue

            # Step 2: Store in vector database
            success = self.vector_db.add_sections(structured_sections)
            if not success:
                logger.warning("⚠️ Failed to store some sections in vector DB")
            
            # Step 3: Test RAG functionality
            stats = self.vector_db.get_collection_stats()
            logger.info(f"📊 Vector DB now contains {stats['total_documents']} documents")

            # Step 4: Generate Q&A with all agents
            all_qnas = []
            for i, section in enumerate(structured_sections):
                logger.info(f"\n📝 Processing section {i+1}/{len(structured_sections)}: {section.get('title', 'Untitled')[:50]}...")
                
                if not section.get('text') or len(section['text'].strip()) < 100:
                    logger.info("⏭️ Skipping short section")
                    continue
                    
                try:
                    # Generate Q&A
                    qna_list = self.qna_generator.process(section)
                    if not qna_list:
                        continue
                    
                    # Verify Q&A
                    verified_qnas = self.verifier.process(qna_list, section)
                    if not verified_qnas:
                        continue
                    
                    # Paraphrase and filter
                    final_qnas = self.paraphraser.process(verified_qnas, section)
                    all_qnas.extend(final_qnas)
                    
                    logger.info(f"✅ Section complete: {len(final_qnas)} final Q&A pairs")
                    
                except Exception as e:
                    logger.error(f"⚠️ Error processing section: {e}")
                    continue

            # Step 5: Save results
            if all_qnas:
                output_path = f"./dataset/{law_name}_qna_final.jsonl"
                save_jsonl(all_qnas, output_path)
                logger.info(f"\n🎉 Pipeline complete! Saved {len(all_qnas)} Q&A pairs to {output_path}")
                
                # Save structured sections for reference
                sections_path = f"./dataset/{law_name}_sections.json"
                with open(sections_path, 'w', encoding='utf-8') as f:
                    json.dump(structured_sections, f, indent=2, ensure_ascii=False)
                
                # Save summary
                summary = {
                    "law_name": law_name,
                    "total_sections": len(structured_sections),
                    "total_qna_pairs": len(all_qnas),
                    "vector_db_documents": stats['total_documents'],
                    "output_file": output_path,
                    "sections_file": sections_path,
                    "embedding_model": MODEL_NAME
                }
                
                summary_path = f"./dataset/{law_name}_summary.json"
                with open(summary_path, 'w') as f:
                    json.dump(summary, f, indent=2)
                logger.info(f"📊 Summary saved to {summary_path}")
                
                all_results[law_name] = summary
            else:
                logger.error(f"❌ No Q&A pairs generated for {law_name}")
        
        # Save overall pipeline summary
        if all_results:
            pipeline_summary = {
                "total_laws_processed": len(all_results),
                "total_qna_pairs": sum(r['total_qna_pairs'] for r in all_results.values()),
                "vector_db_path": self.vector_db.persist_directory,
                "embedding_model": MODEL_NAME,
                "results": all_results
            }
            
            with open("./dataset/pipeline_summary.json", 'w') as f:
                json.dump(pipeline_summary, f, indent=2)
            
            logger.info(f"\n🎯 Pipeline Summary:")
            logger.info(f"   Laws processed: {pipeline_summary['total_laws_processed']}")
            logger.info(f"   Total Q&A pairs: {pipeline_summary['total_qna_pairs']}")
            logger.info(f"   Vector DB: {pipeline_summary['vector_db_path']}")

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