"""
Main Dataset Preparation Pipeline
"""
import os
from typing import List, Dict, Optional
from pathlib import Path

from dataset_preparation.config.settings import DATASET_DIR, PROCESSED_DATA_DIR
from vector_db_manager.core.vector_db import VectorDatabase
from dataset_preparation.agents.extractor_agent import ExtractorAgent
from dataset_preparation.agents.qna_generator_agent import QnAGeneratorAgent
from dataset_preparation.agents.verifier_agent import VerifierAgent
from dataset_preparation.agents.paraphraser_agent import ParaphraseAgent
from dataset_preparation.utils.file_utils import save_json, load_json, save_jsonl, load_jsonl, get_law_name_from_path, get_processed_path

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
        print("🚀 Starting Dataset Preparation Pipeline")
        
        if reset_db:
            self.vector_db.reset_collection()
        
        # Define agent order
        agents = ["extractor", "qna_generator", "verifier", "paraphraser"]
        
        # Find starting point
        if start_from not in agents:
            print(f"❌ Invalid start_from: {start_from}. Must be one of {agents}")
            return None
        
        start_index = agents.index(start_from)
        agents_to_run = agents[start_index:1] #currently only extraction
        
        print(f"🔄 Running agents: {agents_to_run}")
        
        all_results = {}
        
        for law_path in laws:
            if not os.path.exists(law_path):
                print(f"❌ File not found: {law_path}")
                continue
                
            law_name = get_law_name_from_path(law_path)
            print(f"\n📘 Processing law: {law_name}")

            try:
                # Step 1: Extract sections (if starting from extractor)
                if "extractor" in agents_to_run:
                    print(f"📖 Running ExtractorAgent for {law_name}")
                    flat_sections = self.extractor.process(law_path, law_name)
                    if not flat_sections:
                        print(f"❌ No sections extracted from {law_name}")
                        continue
                    
                    # Note: Vector database storage is now handled separately via update_vector_database()
                    print(f"✅ Extracted {len(flat_sections)} sections from {law_name}")
                    print(f"💾 Sections saved to extractor file (not automatically added to vector DB)")
                
                # Step 2: Generate Q&A pairs
                if "qna_generator" in agents_to_run:
                    print(f"🤖 Running QnAGeneratorAgent for {law_name}")
                    qna_pairs = self.qna_generator.process(law_name)
                    if not qna_pairs:
                        print(f"⚠️ No Q&A pairs generated for {law_name}")
                
                # Step 3: Verify Q&A pairs
                if "verifier" in agents_to_run:
                    print(f"🔍 Running VerifierAgent for {law_name}")
                    verified_pairs = self.verifier.process(law_name)
                    if not verified_pairs:
                        print(f"⚠️ No Q&A pairs verified for {law_name}")
                
                # Step 4: Paraphrase Q&A pairs
                if "paraphraser" in agents_to_run:
                    print(f"🔄 Running ParaphraseAgent for {law_name}")
                    final_pairs = self.paraphraser.process(law_name)
                    if final_pairs:
                        # Save final results
                        summary = self._save_final_results(law_name, final_pairs)
                        all_results[law_name] = summary
                    else:
                        print(f"⚠️ No final Q&A pairs for {law_name}")
                    
            except Exception as e:
                print(f"❌ Error processing {law_name}: {e}")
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
        print(f"💾 Saved {len(final_qnas)} final Q&A pairs to {output_path}")
        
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
        print(f"📊 Summary saved to {summary_path}")
        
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
        print(f"📊 Extraction summary saved to {summary_path}")
        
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
        
        print(f"\n🎯 Pipeline Summary:")
        print(f"   Laws processed: {pipeline_summary['pipeline_info']['total_laws_processed']}")
        print(f"   Total sections: {pipeline_summary['pipeline_info']['total_sections']}")
        print(f"   Total Q&A pairs: {pipeline_summary['pipeline_info']['total_qna_pairs']}")
        print(f"   Vector DB: {pipeline_summary['configuration']['vector_db_path']}")
        print(f"   Processed data: {pipeline_summary['configuration']['processed_data_path']}")
        
        return pipeline_summary
    
    def get_pipeline_status(self, law_name: str) -> Dict:
        """Get processing status for a specific law"""
        
        status = {"law_name": law_name}
        
        # Check extractor
        extractor_path = get_processed_path("extractor", law_name)
        extractor_data = load_json(extractor_path)
        status["extractor"] = bool(extractor_data.get("sections"))
        
        # Check QnA generator
        qna_path = get_processed_path("qna_generator", law_name, "jsonl")
        qna_data = load_jsonl(qna_path)
        status["qna_generator"] = len(qna_data) > 0
        
        # Check verifier
        verifier_path = get_processed_path("verifier", law_name, "jsonl")
        verifier_data = load_jsonl(verifier_path)
        status["verifier"] = len(verifier_data) > 0
        
        # Check paraphraser
        paraphraser_path = get_processed_path("paraphraser", law_name, "jsonl")
        paraphraser_data = load_jsonl(paraphraser_path)
        status["paraphraser"] = len(paraphraser_data) > 0
        
        return status

    def update_vector_database(self, reset_db: bool = False, specific_laws: List[str] = None) -> Dict:
        """Update vector database from extractor files"""
        print("🔄 Starting Vector Database Update")
        
        if reset_db:
            print("🗑️ Resetting vector database")
            self.vector_db.reset_collection()
        
        # Get all extractor files
        from dataset_preparation.config.settings import PROCESSED_DATA_DIR
        from dataset_preparation.utils.file_utils import load_json
        
        extractor_dir = PROCESSED_DATA_DIR / "extractor"
        if not extractor_dir.exists():
            print("❌ No extractor directory found")
            return {"error": "No extractor directory found"}
        
        # Get all JSON files in extractor directory
        extractor_files = list(extractor_dir.glob("*.json"))
        
        if specific_laws:
            # Filter to only specified laws
            filtered_files = []
            for file_path in extractor_files:
                law_name = file_path.stem
                if law_name in specific_laws:
                    filtered_files.append(file_path)
            extractor_files = filtered_files
            print(f"📁 Processing {len(extractor_files)} specified law files")
        else:
            print(f"📁 Processing all {len(extractor_files)} extractor files")
        
        if not extractor_files:
            print("❌ No extractor files found to process")
            return {"error": "No extractor files found"}
        
        results = {
            "total_files_processed": 0,
            "total_sections_added": 0,
            "files_processed": [],
            "errors": []
        }
        
        for file_path in extractor_files:
            law_name = file_path.stem
            print(f"\n📘 Processing: {law_name}")
            
            try:
                # Load extractor data
                extractor_data = load_json(str(file_path))
                sections = extractor_data.get("sections", [])
                
                if not sections:
                    print(f"⚠️ No sections found in {law_name}")
                    results["errors"].append(f"No sections found in {law_name}")
                    continue
                
                # Add sections to vector database
                storage_success = self.vector_db.add_sections(sections)
                
                if storage_success:
                    results["total_files_processed"] += 1
                    results["total_sections_added"] += len(sections)
                    results["files_processed"].append({
                        "law_name": law_name,
                        "sections_added": len(sections),
                        "file_path": str(file_path)
                    })
                    print(f"✅ Added {len(sections)} sections from {law_name}")
                else:
                    results["errors"].append(f"Failed to store sections for {law_name}")
                    print(f"❌ Failed to store sections for {law_name}")
                    
            except Exception as e:
                error_msg = f"Error processing {law_name}: {str(e)}"
                results["errors"].append(error_msg)
                print(f"❌ {error_msg}")
        
        # Get final stats
        stats = self.vector_db.get_collection_stats()
        results["vector_db_stats"] = stats
        
        print(f"\n📊 Vector Database Update Complete!")
        print(f"   Files processed: {results['total_files_processed']}")
        print(f"   Total sections added: {results['total_sections_added']}")
        print(f"   Vector DB total documents: {stats['total_documents']}")
        
        if results["errors"]:
            print(f"   Errors: {len(results['errors'])}")
            for error in results["errors"]:
                print(f"     - {error}")
        
        return results

    def list_extractor_files(self) -> List[str]:
        """List all available extractor files"""
        
        extractor_dir = PROCESSED_DATA_DIR / "extractor"
        if not extractor_dir.exists():
            return []
        
        extractor_files = list(extractor_dir.glob("*.json"))
        return [file_path.stem for file_path in extractor_files]

    def update_specific_laws_in_vector_db(self, law_names: List[str], reset_db: bool = False) -> Dict:
        """Update specific laws in vector database by deleting existing and re-adding"""
        print("🔄 Starting Selective Vector Database Update")
        
        if reset_db:
            print("🗑️ Resetting vector database")
            self.vector_db.reset_collection()
            return self.update_vector_database(reset_db=False, specific_laws=law_names)
        
        results = {
            "total_files_processed": 0,
            "total_sections_added": 0,
            "files_processed": [],
            "errors": []
        }
        
        for law_name in law_names:
            print(f"\n📘 Processing: {law_name}")
            
            try:
                # First, delete existing sections for this law
                print(f"🗑️ Deleting existing sections for {law_name}")
                self.vector_db.delete_sections_by_act(law_name)
                
                # Load extractor data
                from dataset_preparation.config.settings import PROCESSED_DATA_DIR
                from dataset_preparation.utils.file_utils import load_json
                
                extractor_path = PROCESSED_DATA_DIR / "extractor" / f"{law_name}.json"
                if not extractor_path.exists():
                    print(f"❌ No extractor file found for {law_name}")
                    results["errors"].append(f"No extractor file found for {law_name}")
                    continue
                
                extractor_data = load_json(str(extractor_path))
                sections = extractor_data.get("sections", [])
                
                if not sections:
                    print(f"⚠️ No sections found in {law_name}")
                    results["errors"].append(f"No sections found in {law_name}")
                    continue
                
                # Add sections to vector database
                storage_success = self.vector_db.add_sections(sections)
                
                if storage_success:
                    results["total_files_processed"] += 1
                    results["total_sections_added"] += len(sections)
                    results["files_processed"].append({
                        "law_name": law_name,
                        "sections_added": len(sections),
                        "file_path": str(extractor_path)
                    })
                    print(f"✅ Updated {len(sections)} sections for {law_name}")
                else:
                    results["errors"].append(f"Failed to store sections for {law_name}")
                    print(f"❌ Failed to store sections for {law_name}")
                    
            except Exception as e:
                error_msg = f"Error processing {law_name}: {str(e)}"
                results["errors"].append(error_msg)
                print(f"❌ {error_msg}")
        
        # Get final stats
        stats = self.vector_db.get_collection_stats()
        results["vector_db_stats"] = stats
        
        print(f"\n📊 Selective Vector Database Update Complete!")
        print(f"   Files processed: {results['total_files_processed']}")
        print(f"   Total sections added: {results['total_sections_added']}")
        print(f"   Vector DB total documents: {stats['total_documents']}")
        
        if results["errors"]:
            print(f"   Errors: {len(results['errors'])}")
            for error in results["errors"]:
                print(f"     - {error}")
        
        return results 