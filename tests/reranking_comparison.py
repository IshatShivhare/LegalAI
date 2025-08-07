"""
RAG Evaluation Test - Hit Rate and MRR Comparison
Tests retrieval performance with and without cross-encoder reranking
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import time
from dataclasses import dataclass
import statistics

# Add the vector_db_manager to path
sys.path.append(str(Path(__file__).parent / "vector_db_manager"))

from vector_db_manager.core.vector_db import VectorDatabase

@dataclass
class TestResult:
    """Container for test results"""
    hit_rate: float
    mrr: float
    avg_retrieval_time: float
    total_questions: int
    successful_retrievals: int
    failed_retrievals: int
    detailed_results: List[Dict]

class RAGEvaluator:
    """Evaluates RAG system performance with Hit Rate and MRR metrics"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
        
    def normalize_reference(self, reference: str) -> str:
        """Normalize reference format for comparison"""
        # Remove common variations and clean up
        ref = reference.lower().strip()
        ref = ref.replace("section", "").replace("sec", "").strip()
        # Remove extra spaces and normalize
        ref = " ".join(ref.split())
        return ref
    
    def extract_section_info(self, section_dict: Dict) -> str:
        """Extract comparable section information from retrieved section"""
        act = section_dict.get('act', '').lower().strip()
        section_id = str(section_dict.get('section_id', '')).lower().strip()
        
        # Create a comparable string
        section_info = f"{act} {section_id}".strip()
        return section_info
    
    def is_reference_match(self, retrieved_section: Dict, reference: str) -> bool:
        """Check if retrieved section matches the reference"""
        normalized_ref = self.normalize_reference(reference)
        section_info = self.extract_section_info(retrieved_section)
        
        # Direct match
        if normalized_ref == section_info:
            return True
        
        # Check if reference components are contained in section info
        ref_parts = normalized_ref.split()
        section_parts = section_info.split()
        
        # Check if all significant parts of reference are in section info
        matches = 0
        for ref_part in ref_parts:
            if len(ref_part) > 2:  # Ignore very short words
                for section_part in section_parts:
                    if ref_part in section_part or section_part in ref_part:
                        matches += 1
                        break
        
        # Consider it a match if most significant parts match
        significant_parts = len([p for p in ref_parts if len(p) > 2])
        if significant_parts > 0 and matches >= significant_parts * 0.7:
            return True
        
        return False
    
    def calculate_metrics(self, test_data: List[Dict], retrieved_results: List[List[Dict]], 
                         retrieval_times: List[float]) -> TestResult:
        """Calculate Hit Rate and MRR from test results"""
        total_questions = len(test_data)
        hits = 0
        reciprocal_ranks = []
        successful_retrievals = 0
        failed_retrievals = 0
        detailed_results = []
        
        for i, (question_data, retrieved_sections) in enumerate(zip(test_data, retrieved_results)):
            question = question_data.get('question', '')
            reference = question_data.get('reference', '')
            
            result_detail = {
                'question_id': i,
                'question': question,
                'reference': reference,
                'retrieved_count': len(retrieved_sections),
                'hit': False,
                'rank': None,
                'retrieval_time': retrieval_times[i] if i < len(retrieval_times) else 0
            }
            
            if not retrieved_sections:
                failed_retrievals += 1
                reciprocal_ranks.append(0)
                detailed_results.append(result_detail)
                continue
            
            successful_retrievals += 1
            
            # Check for hits and calculate rank
            hit_found = False
            for rank, section in enumerate(retrieved_sections, 1):
                if self.is_reference_match(section, reference):
                    hits += 1
                    reciprocal_ranks.append(1.0 / rank)
                    result_detail['hit'] = True
                    result_detail['rank'] = rank
                    hit_found = True
                    break
            
            if not hit_found:
                reciprocal_ranks.append(0)
            
            detailed_results.append(result_detail)
        
        # Calculate final metrics
        hit_rate = hits / total_questions if total_questions > 0 else 0
        mrr = sum(reciprocal_ranks) / total_questions if total_questions > 0 else 0
        avg_retrieval_time = statistics.mean(retrieval_times) if retrieval_times else 0
        
        return TestResult(
            hit_rate=hit_rate,
            mrr=mrr,
            avg_retrieval_time=avg_retrieval_time,
            total_questions=total_questions,
            successful_retrievals=successful_retrievals,
            failed_retrievals=failed_retrievals,
            detailed_results=detailed_results
        )
    
    def run_evaluation(self, test_data: List[Dict], n_results: int = 5, 
                      use_reranking: bool = True) -> TestResult:
        """Run evaluation on test data"""
        print(f"\n🧪 Running evaluation with reranking: {'✅' if use_reranking else '❌'}")
        print(f"📊 Test questions: {len(test_data)}")
        print(f"🔍 Retrieving top {n_results} results per query")
        
        retrieved_results = []
        retrieval_times = []
        
        for i, question_data in enumerate(test_data):
            question = question_data.get('question', '')
            
            if not question.strip():
                print(f"⚠️ Empty question at index {i}, skipping...")
                retrieved_results.append([])
                retrieval_times.append(0)
                continue
            
            # Measure retrieval time
            start_time = time.time()
            
            try:
                sections = self.vector_db.query(
                    query=question,
                    n_results=n_results,
                    use_reranking=use_reranking
                )
                retrieval_time = time.time() - start_time
                
                retrieved_results.append(sections)
                retrieval_times.append(retrieval_time)
                
                if (i + 1) % 10 == 0:
                    print(f"📈 Processed {i + 1}/{len(test_data)} questions...")
                    
            except Exception as e:
                print(f"❌ Error processing question {i}: {e}")
                retrieved_results.append([])
                retrieval_times.append(0)
        
        # Calculate metrics
        result = self.calculate_metrics(test_data, retrieved_results, retrieval_times)
        
        return result

def load_test_data(json_file_path: str) -> List[Dict]:
    """Load test data from JSON file"""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different JSON structures
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'questions' in data:
            return data['questions']
        else:
            print(f"⚠️ Unexpected JSON structure in {json_file_path}")
            return []
            
    except FileNotFoundError:
        print(f"❌ Test file not found: {json_file_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in {json_file_path}: {e}")
        return []
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return []

def print_results(result: TestResult, reranking_enabled: bool):
    """Print formatted results"""
    rerank_status = "WITH Cross-Encoder" if reranking_enabled else "WITHOUT Cross-Encoder"
    
    print(f"\n{'='*60}")
    print(f"📊 RESULTS - {rerank_status}")
    print(f"{'='*60}")
    print(f"📈 Hit Rate (HR@{5}):        {result.hit_rate:.4f} ({result.hit_rate*100:.2f}%)")
    print(f"🎯 Mean Reciprocal Rank:    {result.mrr:.4f}")
    print(f"⏱️  Average Retrieval Time:  {result.avg_retrieval_time:.4f}s")
    print(f"✅ Successful Retrievals:   {result.successful_retrievals}/{result.total_questions}")
    print(f"❌ Failed Retrievals:       {result.failed_retrievals}/{result.total_questions}")
    
    if result.successful_retrievals > 0:
        success_rate = result.successful_retrievals / result.total_questions
        print(f"📊 Retrieval Success Rate:  {success_rate:.4f} ({success_rate*100:.2f}%)")

def save_detailed_results(result: TestResult, filename: str, reranking_enabled: bool):
    """Save detailed results to JSON file"""
    output_data = {
        "evaluation_summary": {
            "reranking_enabled": reranking_enabled,
            "hit_rate": result.hit_rate,
            "mrr": result.mrr,
            "avg_retrieval_time": result.avg_retrieval_time,
            "total_questions": result.total_questions,
            "successful_retrievals": result.successful_retrievals,
            "failed_retrievals": result.failed_retrievals
        },
        "detailed_results": result.detailed_results
    }
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"💾 Detailed results saved to: {filename}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")

def compare_results(result_with_reranking: TestResult, result_without_reranking: TestResult):
    """Compare results between with and without reranking"""
    print(f"\n{'='*60}")
    print("🔄 COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    hr_improvement = result_with_reranking.hit_rate - result_without_reranking.hit_rate
    mrr_improvement = result_with_reranking.mrr - result_without_reranking.mrr
    time_difference = result_with_reranking.avg_retrieval_time - result_without_reranking.avg_retrieval_time
    
    print(f"📈 Hit Rate Improvement:     {hr_improvement:+.4f} ({hr_improvement*100:+.2f}%)")
    print(f"🎯 MRR Improvement:          {mrr_improvement:+.4f}")
    print(f"⏱️  Time Overhead:           {time_difference:+.4f}s ({time_difference*1000:+.1f}ms)")
    
    print(f"\n📊 Relative Improvements:")
    if result_without_reranking.hit_rate > 0:
        hr_relative = (hr_improvement / result_without_reranking.hit_rate) * 100
        print(f"   Hit Rate: {hr_relative:+.1f}% relative improvement")
    
    if result_without_reranking.mrr > 0:
        mrr_relative = (mrr_improvement / result_without_reranking.mrr) * 100
        print(f"   MRR: {mrr_relative:+.1f}% relative improvement")

def main():
    """Main evaluation function"""
    print("🚀 Starting RAG Evaluation - Hit Rate & MRR Comparison")
    print("="*60)
    
    # Configuration
    TEST_FILE_PATH = "test_questions.json"  # Change this to your test file path
    N_RESULTS = 5  # Number of results to retrieve for evaluation
    
    # Check if test file exists
    if not os.path.exists(TEST_FILE_PATH):
        print(f"❌ Test file not found: {TEST_FILE_PATH}")
        print("📝 Please create a JSON file with the following structure:")
        print("""
[
    {
        "question": "What are the penalties for non-compliance?",
        "answer": "The penalties include fines and imprisonment...",
        "reference": "Companies Act 2013 Section 447"
    },
    {
        "question": "What is the definition of a company?",
        "answer": "A company means a company incorporated...",
        "reference": "Companies Act 2013 Section 2"
    }
]
        """)
        return
    
    # Load test data
    print(f"📂 Loading test data from: {TEST_FILE_PATH}")
    test_data = load_test_data(TEST_FILE_PATH)
    
    if not test_data:
        print("❌ No test data loaded. Please check your JSON file.")
        return
    
    print(f"✅ Loaded {len(test_data)} test questions")
    
    # Initialize vector database
    print("🔧 Initializing Vector Database...")
    try:
        vector_db = VectorDatabase(use_reranking=True)  # Initialize with reranking capability
        
        # Get database stats
        stats = vector_db.get_collection_stats()
        print(f"📊 Database stats: {stats['total_documents']} documents indexed")
        
        if stats['total_documents'] == 0:
            print("❌ No documents in vector database. Please index your legal sections first.")
            return
            
    except Exception as e:
        print(f"❌ Error initializing vector database: {e}")
        return
    
    # Initialize evaluator
    evaluator = RAGEvaluator(vector_db)
    
    # Run evaluation WITHOUT reranking
    print("\n" + "="*60)
    print("🔬 PHASE 1: Evaluation WITHOUT Cross-Encoder Reranking")
    print("="*60)
    
    result_without_reranking = evaluator.run_evaluation(
        test_data=test_data,
        n_results=N_RESULTS,
        use_reranking=False
    )
    
    print_results(result_without_reranking, reranking_enabled=False)
    
    # Save results
    save_detailed_results(
        result_without_reranking, 
        "evaluation_results_without_reranking.json",
        reranking_enabled=False
    )
    
    # Run evaluation WITH reranking (if available)
    if vector_db.cross_encoder:
        print("\n" + "="*60)
        print("🔬 PHASE 2: Evaluation WITH Cross-Encoder Reranking")
        print("="*60)
        
        result_with_reranking = evaluator.run_evaluation(
            test_data=test_data,
            n_results=N_RESULTS,
            use_reranking=True
        )
        
        print_results(result_with_reranking, reranking_enabled=True)
        
        # Save results
        save_detailed_results(
            result_with_reranking,
            "evaluation_results_with_reranking.json", 
            reranking_enabled=True
        )
        
        # Compare results
        compare_results(result_with_reranking, result_without_reranking)
        
    else:
        print("\n⚠️ Cross-encoder not available. Skipping reranking evaluation.")
    
    print(f"\n🎉 Evaluation completed!")
    print("📁 Check the generated JSON files for detailed results.")

if __name__ == "__main__":
    main()