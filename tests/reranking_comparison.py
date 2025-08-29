"""
Enhanced RAG Evaluation Test - Hit Rate and MRR Comparison
Tests retrieval performance with and without cross-encoder reranking using grounding dataset
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import time
from dataclasses import dataclass
import statistics
import re

# Add the vector_db_manager to path
sys.path.append(str(Path(__file__).parent.parent))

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

class EnhancedRAGEvaluator:
    """Evaluates RAG system performance with Hit Rate and MRR metrics using grounding dataset"""
    
    def __init__(self, vector_db: VectorDatabase):
        self.vector_db = vector_db
        
    def normalize_section_reference(self, section_text: str) -> str:
        """Extract and normalize section reference from exact section text"""
        # Extract section number from text like "Section 7(3):" or "Section 7:"
        section_match = re.search(r'Section\s+(\d+(?:\(\d+\))?)', section_text, re.IGNORECASE)
        if section_match:
            return section_match.group(1)
        
        # Fallback: just extract numbers
        number_match = re.search(r'(\d+(?:\(\d+\))?)', section_text)
        if number_match:
            return number_match.group(1)
        
        return section_text.lower().strip()
    
    def extract_act_from_section_text(self, section_text: str) -> Optional[str]:
        """Extract act name from section text or context"""
        # This is a simple extraction - you might need to enhance based on your data
        text_lower = section_text.lower()
        
        # Common patterns
        if 'companies act' in text_lower:
            return 'companies act'
        elif 'arbitration' in text_lower and 'conciliation' in text_lower:
            return 'arbitration and conciliation act'
        elif 'arbitration' in text_lower:
            return 'arbitration act'
        elif 'contract' in text_lower:
            return 'contract act'
        elif 'partnership' in text_lower:
            return 'partnership act'
        
        return None
    
    def is_section_match(self, retrieved_section: Dict, expected_sections: List[str], 
                        exact_section_texts: List[str], act_name: str) -> Tuple[bool, int]:
        """
        Check if retrieved section matches any of the expected sections
        Returns (is_match, rank) where rank is 1-based, 0 if no match
        """
        retrieved_act = retrieved_section.get('act', '').lower()
        retrieved_section_id = str(retrieved_section.get('section_id', '')).lower()
        retrieved_text = retrieved_section.get('text', '').lower()
        
        # Normalize act names for comparison
        act_lower = act_name.lower()
        
        # Check if acts match (fuzzy matching)
        act_match = False
        if 'arbitration' in act_lower and 'arbitration' in retrieved_act:
            act_match = True
        elif 'companies' in act_lower and 'companies' in retrieved_act:
            act_match = True
        elif 'contract' in act_lower and 'contract' in retrieved_act:
            act_match = True
        elif 'partnership' in act_lower and 'partnership' in retrieved_act:
            act_match = True
        else:
            # Fallback: check if any significant words overlap
            act_words = set(act_lower.split())
            retrieved_words = set(retrieved_act.split())
            if len(act_words.intersection(retrieved_words)) >= 1:
                act_match = True
        
        if not act_match:
            return False, 0
        
        # Check section ID match
        for expected_section in expected_sections:
            expected_normalized = expected_section.strip().lower()
            
            # Direct section ID match
            if expected_normalized == retrieved_section_id:
                return True, 1
            
            # Check if section ID contains the expected section
            if expected_normalized in retrieved_section_id or retrieved_section_id in expected_normalized:
                return True, 1
        
        # Check against exact section texts
        for section_text in exact_section_texts:
            section_ref = self.normalize_section_reference(section_text)
            if section_ref.lower() == retrieved_section_id or section_ref.lower() in retrieved_section_id:
                return True, 1
                
            # Also check if the retrieved text contains key phrases from expected text
            expected_text_clean = re.sub(r'Section\s+\d+(?:\(\d+\))?:', '', section_text, flags=re.IGNORECASE).strip()
            if len(expected_text_clean) > 20:  # Only for substantial text
                # Check if significant portion of expected text appears in retrieved text
                words_expected = set(expected_text_clean.lower().split())
                words_retrieved = set(retrieved_text.split())
                overlap = len(words_expected.intersection(words_retrieved))
                overlap_ratio = overlap / len(words_expected) if words_expected else 0
                
                if overlap_ratio > 0.5:  # 50% word overlap threshold
                    return True, 1
        
        return False, 0
    
    def calculate_metrics_for_results(self, test_data: List[Dict], all_retrieved_results: List[List[Dict]], 
                                    retrieval_times: List[float]) -> TestResult:
        """Calculate Hit Rate and MRR from test results"""
        total_questions = len(test_data)
        hits = 0
        reciprocal_ranks = []
        successful_retrievals = 0
        failed_retrievals = 0
        detailed_results = []
        
        for i, (question_data, retrieved_sections) in enumerate(zip(test_data, all_retrieved_results)):
            question = question_data.get('question', '')
            act_name = question_data.get('act', '')
            sections_cited = question_data.get('sections_cited', [])
            exact_section_texts = question_data.get('exact_section_texts', [])
            question_id = question_data.get('id', f'Q{i+1:03d}')
            
            result_detail = {
                'question_id': question_id,
                'question': question[:100] + "..." if len(question) > 100 else question,
                'act': act_name,
                'expected_sections': sections_cited,
                'retrieved_count': len(retrieved_sections),
                'hit': False,
                'rank': None,
                'retrieval_time': retrieval_times[i] if i < len(retrieval_times) else 0,
                'retrieved_sections': [
                    {
                        'act': section.get('act', ''),
                        'section_id': section.get('section_id', ''),
                        'similarity_score': section.get('similarity_score', 0),
                        'rerank_score': section.get('rerank_score', None)
                    }
                    for section in retrieved_sections[:3]  # Top 3 for analysis
                ]
            }
            
            if not retrieved_sections:
                failed_retrievals += 1
                reciprocal_ranks.append(0)
                detailed_results.append(result_detail)
                continue
            
            successful_retrievals += 1
            
            # Check for hits and calculate rank
            hit_found = False
            best_rank = float('inf')
            
            for rank, section in enumerate(retrieved_sections, 1):
                is_match, _ = self.is_section_match(
                    section, sections_cited, exact_section_texts, act_name
                )
                
                if is_match:
                    if rank < best_rank:
                        best_rank = rank
                        hit_found = True
            
            if hit_found:
                hits += 1
                reciprocal_ranks.append(1.0 / best_rank)
                result_detail['hit'] = True
                result_detail['rank'] = best_rank
            else:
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
        """Run evaluation on test data using batch processing for efficiency"""
        print(f"\n🧪 Running evaluation with reranking: {'✅' if use_reranking else '❌'}")
        print(f"📊 Test questions: {len(test_data)}")
        print(f"🔍 Retrieving top {n_results} results per query")
        
        # Extract all questions for batch processing
        questions = [data.get('question', '') for data in test_data]
        
        # Filter out empty questions
        valid_questions = []
        valid_indices = []
        for i, q in enumerate(questions):
            if q.strip():
                valid_questions.append(q)
                valid_indices.append(i)
        
        if not valid_questions:
            print("❌ No valid questions found!")
            return TestResult(0, 0, 0, 0, 0, len(test_data), [])
        
        print(f"✅ Processing {len(valid_questions)} valid questions...")
        
        # Measure total retrieval time
        start_time = time.time()
        
        try:
            # Use batch query for efficiency
            batch_results = self.vector_db.query_batch(
                queries=valid_questions,
                n_results=n_results,
                use_reranking=use_reranking
            )
            
            total_retrieval_time = time.time() - start_time
            avg_retrieval_time = total_retrieval_time / len(valid_questions)
            
            print(f"⏱️ Batch retrieval completed in {total_retrieval_time:.2f}s")
            print(f"📊 Average per query: {avg_retrieval_time:.4f}s")
            
        except Exception as e:
            print(f"❌ Error during batch retrieval: {e}")
            return TestResult(0, 0, 0, 0, 0, len(test_data), [])
        
        # Map results back to original indices
        all_retrieved_results = []
        retrieval_times = []
        
        for i in range(len(test_data)):
            if i in valid_indices:
                valid_idx = valid_indices.index(i)
                all_retrieved_results.append(batch_results[valid_idx])
                retrieval_times.append(avg_retrieval_time)
            else:
                all_retrieved_results.append([])
                retrieval_times.append(0)
        
        # Calculate metrics
        result = self.calculate_metrics_for_results(test_data, all_retrieved_results, retrieval_times)
        
        return result

def load_grounding_data(json_file_path: str) -> List[Dict]:
    """Load grounding dataset from JSON file"""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            print(f"✅ Loaded {len(data)} questions from grounding dataset")
            return data
        else:
            print(f"⚠️ Expected list format in grounding dataset")
            return []
            
    except FileNotFoundError:
        print(f"❌ Grounding file not found: {json_file_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in {json_file_path}: {e}")
        return []
    except Exception as e:
        print(f"❌ Error loading grounding data: {e}")
        return []

def print_results(result: TestResult, reranking_enabled: bool):
    """Print formatted results"""
    rerank_status = "WITH Cross-Encoder" if reranking_enabled else "WITHOUT Cross-Encoder"
    
    print(f"\n{'='*60}")
    print(f"📊 RESULTS - {rerank_status}")
    print(f"{'='*60}")
    print(f"📈 Hit Rate (HR@5):         {result.hit_rate:.4f} ({result.hit_rate*100:.2f}%)")
    print(f"🎯 Mean Reciprocal Rank:    {result.mrr:.4f}")
    print(f"⏱️  Average Retrieval Time:  {result.avg_retrieval_time:.4f}s")
    print(f"✅ Successful Retrievals:   {result.successful_retrievals}/{result.total_questions}")
    print(f"❌ Failed Retrievals:       {result.failed_retrievals}/{result.total_questions}")
    
    if result.successful_retrievals > 0:
        success_rate = result.successful_retrievals / result.total_questions
        print(f"📊 Retrieval Success Rate:  {success_rate:.4f} ({success_rate*100:.2f}%)")

def save_comparison_results(result_without_reranking: TestResult, result_with_reranking: TestResult, filename: str):
    """Save comparison results in a single JSON file"""
    # Calculate improvements
    hr_improvement = result_with_reranking.hit_rate - result_without_reranking.hit_rate
    mrr_improvement = result_with_reranking.mrr - result_without_reranking.mrr
    time_difference = result_with_reranking.avg_retrieval_time - result_without_reranking.avg_retrieval_time
    
    # Calculate relative improvements
    hr_relative = (hr_improvement / result_without_reranking.hit_rate * 100) if result_without_reranking.hit_rate > 0 else 0
    mrr_relative = (mrr_improvement / result_without_reranking.mrr * 100) if result_without_reranking.mrr > 0 else 0
    
    # Get wrong questions for both approaches
    wrong_without_reranking = [r for r in result_without_reranking.detailed_results if not r['hit']]
    wrong_with_reranking = [r for r in result_with_reranking.detailed_results if not r['hit']]
    
    output_data = {
        "comparison_summary": {
            "without_reranking": {
                "hit_rate": result_without_reranking.hit_rate,
                "hit_rate_percentage": result_without_reranking.hit_rate * 100,
                "mrr": result_without_reranking.mrr,
                "avg_retrieval_time": result_without_reranking.avg_retrieval_time,
                "total_questions": result_without_reranking.total_questions,
                "successful_retrievals": result_without_reranking.successful_retrievals,
                "failed_retrievals": result_without_reranking.failed_retrievals
            },
            "with_reranking": {
                "hit_rate": result_with_reranking.hit_rate,
                "hit_rate_percentage": result_with_reranking.hit_rate * 100,
                "mrr": result_with_reranking.mrr,
                "avg_retrieval_time": result_with_reranking.avg_retrieval_time,
                "total_questions": result_with_reranking.total_questions,
                "successful_retrievals": result_with_reranking.successful_retrievals,
                "failed_retrievals": result_with_reranking.failed_retrievals
            },
            "improvements": {
                "hit_rate_improvement": hr_improvement,
                "hit_rate_improvement_percentage": hr_improvement * 100,
                "mrr_improvement": mrr_improvement,
                "time_overhead_seconds": time_difference,
                "time_overhead_ms": time_difference * 1000,
                "hit_rate_relative_improvement_percent": hr_relative,
                "mrr_relative_improvement_percent": mrr_relative
            }
        },
        "wrong_questions": {
            "without_reranking": wrong_without_reranking,
            "with_reranking": wrong_with_reranking,
            "count_without_reranking": len(wrong_without_reranking),
            "count_with_reranking": len(wrong_with_reranking),
            "improvement_in_wrong_questions": len(wrong_without_reranking) - len(wrong_with_reranking)
        }
    }
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"💾 Combined comparison results saved to: {filename}")
    except Exception as e:
        print(f"❌ Error saving comparison results: {e}")

def save_detailed_results(result: TestResult, filename: str, reranking_enabled: bool):
    """Save detailed results to JSON file"""
    output_data = {
        "evaluation_summary": {
            "reranking_enabled": reranking_enabled,
            "hit_rate": result.hit_rate,
            "hit_rate_percentage": result.hit_rate * 100,
            "mrr": result.mrr,
            "avg_retrieval_time": result.avg_retrieval_time,
            "total_questions": result.total_questions,
            "successful_retrievals": result.successful_retrievals,
            "failed_retrievals": result.failed_retrievals,
            "success_rate": result.successful_retrievals / result.total_questions if result.total_questions > 0 else 0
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
    else:
        print("   Hit Rate: Cannot calculate relative improvement (baseline is 0)")
    
    if result_without_reranking.mrr > 0:
        mrr_relative = (mrr_improvement / result_without_reranking.mrr) * 100
        print(f"   MRR: {mrr_relative:+.1f}% relative improvement")
    else:
        print("   MRR: Cannot calculate relative improvement (baseline is 0)")
    
    # Performance summary
    print(f"\n🎯 Performance Summary:")
    print(f"   Reranking provides {'SIGNIFICANT' if hr_improvement > 0.1 else 'MODERATE' if hr_improvement > 0.05 else 'MINIMAL'} improvement")
    print(f"   Time overhead: {'ACCEPTABLE' if time_difference < 0.5 else 'HIGH'}")

def analyze_failure_cases(result: TestResult, sample_size: int = 5):
    """Analyze failure cases to understand what went wrong"""
    failed_cases = [r for r in result.detailed_results if not r['hit']]
    
    if not failed_cases:
        print("🎉 No failure cases to analyze!")
        return
    
    print(f"\n🔍 FAILURE ANALYSIS - Showing {min(sample_size, len(failed_cases))} cases:")
    print("-" * 60)
    
    for i, case in enumerate(failed_cases[:sample_size]):
        print(f"\n❌ Case {i+1}: {case['question_id']}")
        print(f"   Question: {case['question'][:150]}...")
        print(f"   Expected Act: {case['act']}")
        print(f"   Expected Sections: {case['expected_sections']}")
        print(f"   Retrieved Sections:")
        
        for j, section in enumerate(case['retrieved_sections']):
            sim_score = section.get('similarity_score', 0)
            rerank_score = section.get('rerank_score')
            rerank_info = f", Rerank: {rerank_score:.3f}" if rerank_score is not None else ""
            
            print(f"     {j+1}. {section['act']} Section {section['section_id']} (Sim: {sim_score:.3f}{rerank_info})")

def main():
    """Main evaluation function"""
    print("🚀 Starting Enhanced RAG Evaluation - Grounding Dataset Analysis")
    print("="*60)
    
    # Configuration
    GROUNDING_FILE_PATH = "./data/dataset/grounding.json"  # Adjust path as needed
    N_RESULTS = 5  # Number of results to retrieve for evaluation
    
    # Check if grounding file exists
    if not os.path.exists(GROUNDING_FILE_PATH):
        print(f"❌ Grounding file not found: {GROUNDING_FILE_PATH}")
        print("📝 Please ensure the grounding.json file exists at the specified path")
        print(f"📁 Expected path: {os.path.abspath(GROUNDING_FILE_PATH)}")
        return
    
    # Load grounding data
    print(f"📂 Loading grounding data from: {GROUNDING_FILE_PATH}")
    test_data = load_grounding_data(GROUNDING_FILE_PATH)
    
    if not test_data:
        print("❌ No test data loaded. Please check your grounding.json file.")
        return
    
    print(f"✅ Loaded {len(test_data)} test questions from grounding dataset")
    
    # Show sample data structure
    if test_data:
        sample = test_data[0]
        print(f"📋 Sample question structure:")
        print(f"   ID: {sample.get('id', 'N/A')}")
        print(f"   Act: {sample.get('act', 'N/A')}")
        print(f"   Sections cited: {sample.get('sections_cited', [])}")
        print(f"   Question: {sample.get('question', '')[:100]}...")
    
    # Initialize vector database
    print("\n🔧 Initializing Vector Database...")
    try:
        vector_db = VectorDatabase(use_reranking=True)  # Initialize with reranking capability
        
        # Get database stats
        stats = vector_db.get_collection_stats()
        print(f"📊 Database stats: {stats['total_documents']} documents indexed")
        print(f"🔄 Cross-encoder available: {'✅' if stats.get('cross_encoder_model') else '❌'}")
        
        if stats['total_documents'] == 0:
            print("❌ No documents in vector database. Please index your legal sections first.")
            return
            
    except Exception as e:
        print(f"❌ Error initializing vector database: {e}")
        return
    
    # Initialize evaluator
    evaluator = EnhancedRAGEvaluator(vector_db)
    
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
        
        # Compare results
        compare_results(result_with_reranking, result_without_reranking)
        
        # Save combined comparison results
        save_comparison_results(result_without_reranking, result_with_reranking, "./tests/evaluation_comparison_results.json")
        
        # Analyze failure cases
        print("\n" + "="*60)
        print("🔍 FAILURE ANALYSIS")
        print("="*60)
        
        print("\n📉 WITHOUT Reranking Failures:")
        analyze_failure_cases(result_without_reranking, sample_size=3)
        
        print("\n📉 WITH Reranking Failures:")
        analyze_failure_cases(result_with_reranking, sample_size=3)
        
    else:
        print("\n⚠️ Cross-encoder not available. Skipping reranking evaluation.")
        print("💡 To enable reranking, ensure the cross-encoder model is properly installed.")
        
        # Save only the without reranking results
        save_detailed_results(
            result_without_reranking, 
            "evaluation_results_without_reranking_only.json",
            reranking_enabled=False
        )
    
    print(f"\n🎉 Enhanced RAG Evaluation completed!")
    print("📁 Check evaluation_comparison_results.json for combined results with wrong questions analysis.")
    
    # Final recommendations
    if vector_db.cross_encoder:
        hr_diff = result_with_reranking.hit_rate - result_without_reranking.hit_rate
        time_diff = result_with_reranking.avg_retrieval_time - result_without_reranking.avg_retrieval_time
        
        print(f"\n💡 RECOMMENDATIONS:")
        if hr_diff > 0.05:  # 5% improvement
            print("   ✅ Cross-encoder reranking provides significant improvement - RECOMMENDED")
        elif hr_diff > 0.02:  # 2% improvement
            print("   ⚖️ Cross-encoder provides moderate improvement - Consider based on latency requirements")
        else:
            print("   ❌ Cross-encoder provides minimal improvement - May not be worth the overhead")
        
        if time_diff > 1.0:  # More than 1 second overhead
            print("   ⚠️ High latency overhead - Consider optimization or faster cross-encoder model")
        elif time_diff > 0.5:
            print("   ⏰ Moderate latency overhead - Acceptable for most use cases")
        else:
            print("   ⚡ Low latency overhead - Excellent performance")

if __name__ == "__main__":
    main()