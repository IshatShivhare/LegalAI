#!/usr/bin/env python3
"""
Test script for the file-based pipeline approach.
This demonstrates how each agent saves its output and the next agent loads from it.
"""

import os
from Data_Processing import RAGSFTPipeline, get_processed_path, load_json, load_jsonl

def test_file_based_pipeline():
    """Test the file-based pipeline with different starting points"""
    
    # Setup
    laws = [
        "./data/raw/indian_contract_act_1872-pages-deleted.pdf",
    ]
    
    # Ensure directories exist
    os.makedirs("./dataset", exist_ok=True)
    os.makedirs("./vector_db", exist_ok=True)
    os.makedirs("./data/processed", exist_ok=True)
    
    pipeline = RAGSFTPipeline(vector_db_path="./vector_db")
    
    print("🚀 Testing File-Based Pipeline")
    print("=" * 50)
    
    # Test 1: Run complete pipeline
    print("\n1️⃣ Running complete pipeline from extractor...")
    result = pipeline.run(laws, reset_db=True, start_from="extractor")
    
    if result:
        print(f"✅ Complete pipeline finished successfully!")
        print(f"   Total laws processed: {result['pipeline_info']['total_laws_processed']}")
        print(f"   Total Q&A pairs: {result['pipeline_info']['total_qna_pairs']}")
    
    # Test 2: Check intermediate files
    print("\n2️⃣ Checking intermediate files...")
    law_name = "indian_contract_act_1872-pages-deleted"
    
    # Check extractor output
    extractor_path = get_processed_path("extractor", law_name)
    if os.path.exists(extractor_path):
        extractor_data = load_json(extractor_path)
        print(f"   📂 Extractor: {extractor_data.get('total_sections', 0)} sections")
    
    # Check qna_generator output
    qna_path = get_processed_path("qna_generator", law_name, "jsonl")
    if os.path.exists(qna_path):
        qna_data = load_jsonl(qna_path)
        print(f"   🤖 QnA Generator: {len(qna_data)} Q&A pairs")
    
    # Check verifier output
    verifier_path = get_processed_path("verifier", law_name, "jsonl")
    if os.path.exists(verifier_path):
        verifier_data = load_jsonl(verifier_path)
        print(f"   🔍 Verifier: {len(verifier_data)} verified Q&A pairs")
    
    # Check paraphraser output
    paraphraser_path = get_processed_path("paraphraser", law_name, "jsonl")
    if os.path.exists(paraphraser_path):
        paraphraser_data = load_jsonl(paraphraser_path)
        print(f"   🔄 Paraphraser: {len(paraphraser_data)} final Q&A pairs")
    
    # Test 3: Resume from a specific agent
    print("\n3️⃣ Testing resume from verifier...")
    result = pipeline.run(laws, reset_db=False, start_from="verifier")
    
    if result:
        print(f"✅ Resume from verifier finished successfully!")
    
    print("\n🎯 File-based pipeline test completed!")
    print("\n📁 Check the following directories for intermediate outputs:")
    print("   ./data/processed/extractor/     - Extracted sections")
    print("   ./data/processed/qna_generator/ - Generated Q&A pairs")
    print("   ./data/processed/verifier/      - Verified Q&A pairs")
    print("   ./data/processed/paraphraser/   - Final paraphrased Q&A pairs")
    print("   ./dataset/                      - Final outputs and summaries")

if __name__ == "__main__":
    test_file_based_pipeline() 