"""
Vector Database management for legal sections with Cross-Encoder Reranking
"""
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
import re
from sentence_transformers import CrossEncoder
import torch

from vector_db_manager.config.settings import VECTOR_DB_CONFIG, VECTOR_DB_DIR, MAX_DOC_LENGTH
from vector_db_manager.utils.db_utils import (
    generate_document_id, 
    validate_section_data, 
    prepare_metadata,
    filter_sections_by_quality
)

class VectorDatabase:
    """Enhanced ChromaDB wrapper for legal sections storage and retrieval with Cross-Encoder reranking"""
    
    def __init__(self, persist_directory: str = None, collection_name: str = None, 
                 use_reranking: bool = True, cross_encoder_model: str = None):
        self.persist_directory = persist_directory or str(VECTOR_DB_DIR)
        self.collection_name = collection_name or VECTOR_DB_CONFIG["collection_name"]
        self.use_reranking = use_reranking
        
        # --- GPU UTILIZATION CHANGE ---
        # Determine the device to use for the CrossEncoder model
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"✅ Cross-Encoder will run on device: {self.device.upper()}")
        
        # Initialize cross-encoder for reranking if enabled
        self.cross_encoder = None
        if self.use_reranking:
            try:
                cross_encoder_model = cross_encoder_model or VECTOR_DB_CONFIG.get("cross_encoder_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                # Pass the selected device to the model
                self.cross_encoder = CrossEncoder(cross_encoder_model, device=self.device)
                print(f"🔄 Loaded cross-encoder: {cross_encoder_model}")
            except Exception as e:
                print(f"⚠️ Failed to load cross-encoder: {e}")
                print("📋 Falling back to standard retrieval without reranking")
                self.use_reranking = False
        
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

    def _rerank_sections(self, query: str, sections: List[Dict]) -> List[Dict]:
        """Rerank sections using cross-encoder"""
        if not self.cross_encoder or not sections:
            return sections
        
        try:
            # Prepare query-document pairs for cross-encoder
            query_doc_pairs = []
            for section in sections:
                # Use title + text for better reranking context
                doc_text = f"{section.get('title', '')} {section.get('text', '')}"
                query_doc_pairs.append([query, doc_text])
            
            # Get reranking scores
            scores = self.cross_encoder.predict(query_doc_pairs)
            
            # Add reranking scores to sections and sort
            for i, section in enumerate(sections):
                section['rerank_score'] = float(scores[i])
            
            # Sort by reranking score (higher is better)
            reranked_sections = sorted(sections, key=lambda x: x['rerank_score'], reverse=True)
            
            print(f"🔄 Reranked {len(sections)} sections using cross-encoder")
            return reranked_sections
            
        except Exception as e:
            print(f"⚠️ Error during reranking: {e}")
            return sections

    def query(self, query: str, n_results: int = None, filter_dict: Dict = None, 
              use_reranking: bool = None) -> List[Dict]:
        """Query the vector database for similar sections, with optional cross-encoder reranking"""
        # Override instance setting if explicitly provided
        if use_reranking is None:
            use_reranking = self.use_reranking
            
        # Determine retrieval count based on whether we're using reranking
        final_n_results = n_results or VECTOR_DB_CONFIG["n_results"]
        
        if use_reranking and self.cross_encoder:
            # Retrieve more documents for reranking
            retrieval_n_results = VECTOR_DB_CONFIG.get("rerank_retrieval_count", 7)
        else:
            # Direct retrieval without reranking
            retrieval_n_results = final_n_results
            
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=retrieval_n_results,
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
            
            # Apply reranking if enabled
            if use_reranking and self.cross_encoder and retrieved_sections:
                retrieved_sections = self._rerank_sections(query, retrieved_sections)
                print(f"🎯 Applied cross-encoder reranking")
            
            # Return top n_results after reranking (if applicable)
            final_sections = retrieved_sections[:final_n_results]
            
            print(f"📤 Returning {len(final_sections)} sections (reranking: {'✅' if use_reranking and self.cross_encoder else '❌'})")
            return final_sections
            
        except Exception as e:
            print(f"⚠️ Error retrieving from vector DB: {e}")
            return []
    
    def query_batch(self, queries: List[str], n_results: int = None, filter_dict: Dict = None, 
                    use_reranking: bool = None) -> List[List[Dict]]:
        """
        Query the vector database for a batch of similar sections, with optional cross-encoder reranking.
        This is much more efficient for processing multiple queries at once.
        """
        if not queries:
            return []

        # Override instance setting if explicitly provided
        if use_reranking is None:
            use_reranking = self.use_reranking
            
        final_n_results = n_results or VECTOR_DB_CONFIG["n_results"]
        
        if use_reranking and self.cross_encoder:
            retrieval_n_results = VECTOR_DB_CONFIG.get("rerank_retrieval_count", 7)
        else:
            retrieval_n_results = final_n_results
            
        try:
            # 1. Perform a single batch query to ChromaDB
            results = self.collection.query(
                query_texts=queries,
                n_results=retrieval_n_results,
                include=['documents', 'metadatas', 'distances'],
                where=filter_dict
            )
            
            # 2. Process the results and prepare for reranking
            all_retrieved_sections = []
            rerank_pairs = []
            query_indices = [] # To map reranked results back to original queries

            for i, query in enumerate(queries):
                query_sections = []
                if results['documents'] and results['documents'][i]:
                    for j, doc in enumerate(results['documents'][i]):
                        metadata = results['metadatas'][i][j]
                        distance = results['distances'][i][j]
                        section_dict = {
                            'text': doc,
                            'act': metadata.get('act', ''),
                            'section_id': metadata.get('section_id', ''),
                            'title': metadata.get('title', ''),
                            'metadata': metadata.get('metadata', {}),
                            'similarity_score': 1 - distance
                        }
                        query_sections.append(section_dict)
                        
                        # If reranking, prepare the pair
                        if use_reranking and self.cross_encoder:
                            doc_text = f"{section_dict.get('title', '')} {section_dict.get('text', '')}"
                            rerank_pairs.append([query, doc_text])
                            query_indices.append(i) # Track which query this pair belongs to
                
                all_retrieved_sections.append(query_sections)

            # 3. Perform a single batch reranking if enabled
            if use_reranking and self.cross_encoder and rerank_pairs:
                print(f"🔄 Reranking {len(rerank_pairs)} query-document pairs in a single batch...")
                
                # Get all scores in one go
                scores = self.cross_encoder.predict(rerank_pairs, show_progress_bar=True)
                
                # Assign scores back to the original documents
                pair_idx = 0
                for i in range(len(all_retrieved_sections)):
                    for section in all_retrieved_sections[i]:
                        # Check if the current section corresponds to a reranked pair
                        if pair_idx < len(query_indices) and query_indices[pair_idx] == i:
                            section['rerank_score'] = float(scores[pair_idx])
                            pair_idx += 1
                        else:
                            section['rerank_score'] = -1.0 # Default score if not reranked

                    # Sort sections for the current query by the new rerank score
                    all_retrieved_sections[i] = sorted(
                        all_retrieved_sections[i], 
                        key=lambda x: x['rerank_score'], 
                        reverse=True
                    )
                print("🎯 Batch reranking complete.")

            # 4. Trim results to the final desired count
            final_batch_results = [sections[:final_n_results] for sections in all_retrieved_sections]
            
            print(f"📤 Returning contexts for {len(final_batch_results)} queries (reranking: {'✅' if use_reranking and self.cross_encoder else '❌'})")
            return final_batch_results
            
        except Exception as e:
            print(f"⚠️ Error retrieving from vector DB in batch: {e}")
            return [[] for _ in queries] # Return empty lists for each query on error

    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        try:
            count = self.collection.count()
            stats = {
                "total_documents": count,
                "reranking_enabled": self.use_reranking,
                "cross_encoder_model": getattr(self.cross_encoder, 'model_name', None) if self.cross_encoder else None
            }
            return stats
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"total_documents": 0, "reranking_enabled": False, "cross_encoder_model": None}
    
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
    
    def toggle_reranking(self, enable: bool) -> bool:
        """Toggle reranking on/off dynamically"""
        if enable and not self.cross_encoder:
            try:
                cross_encoder_model = VECTOR_DB_CONFIG.get("cross_encoder_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                self.cross_encoder = CrossEncoder(cross_encoder_model)
                self.use_reranking = True
                print(f"🔄 Enabled reranking with model: {cross_encoder_model}")
                return True
            except Exception as e:
                print(f"⚠️ Failed to enable reranking: {e}")
                return False
        else:
            self.use_reranking = enable
            print(f"🔄 Reranking {'enabled' if enable else 'disabled'}")
            return True