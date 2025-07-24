"""
Vector Database management for legal sections
"""
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
import re

from vector_db_manager.config.settings import VECTOR_DB_CONFIG, VECTOR_DB_DIR, MAX_DOC_LENGTH
from vector_db_manager.utils.db_utils import (
    generate_document_id, 
    validate_section_data, 
    prepare_metadata,
    filter_sections_by_quality
)

class VectorDatabase:
    """Enhanced ChromaDB wrapper for legal sections storage and retrieval"""
    
    def __init__(self, persist_directory: str = None, collection_name: str = None):
        self.persist_directory = persist_directory or str(VECTOR_DB_DIR)
        self.collection_name = collection_name or VECTOR_DB_CONFIG["collection_name"]
        
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"📂 Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Legal sections for RAG retrieval"}
            )
            print(f"🆕 Created new collection: {self.collection_name}")

    def reset_collection(self) -> bool:
        """Reset the collection by deleting and recreating it"""
        try:
            self.client.delete_collection(name=self.collection_name)
            print("🗑️ Deleted existing collection")
        except:
            pass
        
        try:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Legal sections for RAG retrieval"}
            )
            print("🆕 Created new collection")
            return True
        except Exception as e:
            print(f"Error creating collection: {e}")
            return False

    def add_sections(self, sections: List[Dict]) -> bool:
        """Add sections to the vector database, chunking if too large"""
        if not sections:
            print("⚠️ No sections provided to store")
            return False
        
        # Filter sections by quality
        valid_sections = filter_sections_by_quality(sections)
        
        if not valid_sections:
            print("⚠️ No valid sections to store after filtering")
            return False
        
        documents = []
        metadatas = []
        ids = []
        
        for section in valid_sections:
            doc_id_base = generate_document_id(section.get('act', 'unknown'), section.get('section_id', 'unknown'))
            metadata = prepare_metadata(section)
            # Combine section text with schedules if present
            doc_text = section['text']
            if 'schedule' in section and section['schedule']:
                doc_text += "\n\nSchedules:\n"
                for sched in section['schedule']:
                    sched_title = sched.get('title', 'N/A')
                    sched_text = sched.get('text', '')
                    doc_text += f"- {sched_title}: {sched_text[:1000]}...\n"
            # Chunk if too large
            if len(doc_text) > MAX_DOC_LENGTH:
                # Split into chunks, preserving important info
                chunks = []
                start = 0
                while start < len(doc_text):
                    end = min(start + MAX_DOC_LENGTH, len(doc_text))
                    chunk_text = doc_text[start:end]
                    # Try to break at a sentence boundary if possible
                    if end < len(doc_text):
                        last_period = chunk_text.rfind('.')
                        if last_period != -1 and last_period > MAX_DOC_LENGTH // 2:
                            end = start + last_period + 1
                            chunk_text = doc_text[start:end]
                    chunks.append(chunk_text)
                    start = end
                for idx, chunk in enumerate(chunks):
                    chunk_meta = metadata.copy()
                    chunk_meta['chunk_number'] = idx + 1
                    chunk_meta['is_chunked'] = True
                    chunk_meta['total_chunks'] = len(chunks)
                    documents.append(chunk)
                    metadatas.append(chunk_meta)
                    ids.append(f"{doc_id_base}_chunk{idx+1}")
            else:
                documents.append(doc_text)
                metadatas.append(metadata)
                ids.append(doc_id_base)
        
        try:
            batch_size = VECTOR_DB_CONFIG["batch_size"]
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
            
            print(f"✅ Successfully stored {total_stored} sections in vector database")
            return True
            
        except Exception as e:
            print(f"⚠️ Error storing in vector DB: {e}")
            return False

    def get_schedules_for_act(self, act_name: str) -> List[Dict]:
        """Retrieve all schedules for a given act (schedules have 'schedule' in metadata)"""
        try:
            results = self.collection.get(
                include=['documents', 'metadatas'],
                where={"act": act_name}
            )
            schedules = []
            if results and 'documents' in results and results['documents']:
                for i, doc in enumerate(results['documents']):
                    metadata = results['metadatas'][i]
                    if 'schedule' in str(metadata.get('metadata', '')).lower():
                        schedules.append({
                            'text': doc,
                            'act': metadata.get('act', ''),
                            'section_id': metadata.get('section_id', ''),
                            'title': metadata.get('title', ''),
                            'metadata': metadata.get('metadata', {}),
                        })
            return schedules
        except Exception as e:
            print(f"⚠️ Error retrieving schedules for act {act_name}: {e}")
            return []

    def query(self, query: str, n_results: int = None, filter_dict: Dict = None) -> List[Dict]:
        """Query the vector database for similar sections, including related schedules if present"""
        n_results = n_results or VECTOR_DB_CONFIG["n_results"]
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
                    section_dict = {
                        'text': doc,
                        'act': metadata.get('act', ''),
                        'section_id': metadata.get('section_id', ''),
                        'title': metadata.get('title', ''),
                        'metadata': metadata.get('metadata', {}),
                        'similarity_score': 1 - distance
                    }
                    # Attach related schedules if any
                    act_name = section_dict['act']
                    schedules = self.get_schedules_for_act(act_name)
                    if schedules:
                        section_dict['related_schedules'] = schedules
                    retrieved_sections.append(section_dict)
            return retrieved_sections
        except Exception as e:
            print(f"⚠️ Error retrieving from vector DB: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        try:
            count = self.collection.count()
            return {"total_documents": count}
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"total_documents": 0}
    
    def delete_sections_by_act(self, act_name: str) -> bool:
        """Delete all sections for a specific act"""
        try:
            # Get all documents and filter by act
            results = self.collection.get(
                include=['metadatas'],
                where={"act": act_name}
            )
            
            if results['ids']:
                # Delete by IDs
                self.collection.delete(ids=results['ids'])
                print(f"✅ Deleted {len(results['ids'])} sections for act: {act_name}")
                return True
            else:
                print(f"ℹ️ No sections found for act: {act_name}")
                return True
                
        except Exception as e:
            print(f"Error deleting sections for act {act_name}: {e}")
            return False 