"""
Main Dataset Preparation Pipeline
"""
import os
import json
import logging
import time
from typing import List, Dict, Optional
from pathlib import Path

from dataset_preparation.config.settings import DATASET_DIR, LOGS_DIR
from vector_db_manager.core.vector_db import VectorDatabase
from dataset_preparation.agents.extractor_agent import ExtractorAgent
from dataset_preparation.agents.qna_generator_agent import QnAGeneratorAgent
from dataset_preparation.agents.verifier_agent import VerifierAgent
from dataset_preparation.agents.paraphraser_agent import ParaphraseAgent
from dataset_preparation.utils.file_utils import save_json, save_jsonl, get_law_name_from_path

logger = logging.getLogger(__name__)

class DatasetPipeline:
    """Main pipeline orchestrator for legal dataset preparation"""
    
    def __init__(self, vector_db_path: str = None):
        self.vector_db = VectorDatabase(persist_directory=vector_db_path)
        self.extractor = ExtractorAgent()
        self.qna_generator = QnAGeneratorAgent(self.vector_db)
        self.verifier = VerifierAgent(self.vector_db)
        self.paraphraser = ParaphraseAgent()
    
    def run(self, laws: List[str], reset_db: bool = False, start_from: str = "extractor") -> Optional[Dict]:
        """Run the complete multi-agent pipeline with file-based data flow"""
        logger.info("🚀 Starting Dataset Preparation Pipeline")
        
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
        os.makedirs(DATASET_DIR, exist_ok=True)
        
        # Save final Q&A pairs
        output_path = DATASET_DIR / f"{law_name}_qna_final.jsonl"
        save_jsonl(final_qnas, str(output_path))
        logger.info(f"💾 Saved {len(final_qnas)} final Q&A pairs to {output_path}")
        
        # Load extractor data for summary
        from dataset_preparation.utils.file_utils import load_json, get_processed_path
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
                "qna_output": str(output_path),
                "extractor_data": get_processed_path("extractor", law_name),
                "qna_generator_data": get_processed_path("qna_generator", law_name, "jsonl"),
                "verifier_data": get_processed_path("verifier", law_name, "jsonl"),
                "paraphraser_data": get_processed_path("paraphraser", law_name, "jsonl")
            },
            "metadata": {
                "embedding_model": "all-MiniLM-L6-v2",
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
        summary_path = DATASET_DIR / f"{law_name}_summary.json"
        save_json(summary, str(summary_path))
        logger.info(f"📊 Summary saved to {summary_path}")
        
        return summary
    
    def _save_extraction_results(self, law_name: str, sections: List[Dict]) -> Dict:
        """Save extraction results and return summary"""
        # Create output directory
        os.makedirs(DATASET_DIR, exist_ok=True)
        
        # Load extractor data for summary
        from dataset_preparation.utils.file_utils import load_json, get_processed_path
        extractor_data = load_json(get_processed_path("extractor", law_name))
        
        # Create summary
        summary = {
            "law_name": law_name,
            "structure": {
                "total_sections": len(sections),
                "sections_with_content": len([s for s in sections if s.get('text', '').strip()])
            },
            "processing": {
                "vector_db_documents": self.vector_db.get_collection_stats()['total_documents']
            },
            "files": {
                "extractor_data": get_processed_path("extractor", law_name),
            },
            "metadata": {
                "embedding_model": "all-MiniLM-L6-v2",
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
        summary_path = DATASET_DIR / f"{law_name}_extraction_summary.json"
        save_json(summary, str(summary_path))
        logger.info(f"📊 Extraction summary saved to {summary_path}")
        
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
                "embedding_model": "all-MiniLM-L6-v2",
                "processed_data_path": "./data/processed"
            },
            "results": all_results
        }
        
        summary_path = DATASET_DIR / "pipeline_summary.json"
        save_json(pipeline_summary, str(summary_path))
        
        logger.info(f"\n🎯 Pipeline Summary:")
        logger.info(f"   Laws processed: {pipeline_summary['pipeline_info']['total_laws_processed']}")
        logger.info(f"   Total sections: {pipeline_summary['pipeline_info']['total_sections']}")
        logger.info(f"   Total Q&A pairs: {pipeline_summary['pipeline_info']['total_qna_pairs']}")
        logger.info(f"   Vector DB: {pipeline_summary['configuration']['vector_db_path']}")
        logger.info(f"   Processed data: {pipeline_summary['configuration']['processed_data_path']}")
        
        return pipeline_summary
    
    def get_pipeline_status(self, law_name: str) -> Dict:
        """Get the processing status for a specific law"""
        from dataset_preparation.utils.file_utils import get_processed_path
        
        status = {
            "law_name": law_name,
            "extractor": os.path.exists(get_processed_path("extractor", law_name)),
            "qna_generator": os.path.exists(get_processed_path("qna_generator", law_name, "jsonl")),
            "verifier": os.path.exists(get_processed_path("verifier", law_name, "jsonl")),
            "paraphraser": os.path.exists(get_processed_path("paraphraser", law_name, "jsonl")),
            "final_dataset": os.path.exists(DATASET_DIR / f"{law_name}_qna_final.jsonl")
        }
        
        return status 