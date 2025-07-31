import json
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

law_name = "Transfer of Property Act, 1882"
   
def load_jsonl_file(file_path: str) -> List[Dict]:
    """Load a JSONL file and return a list of dictionaries."""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
    return data

def save_jsonl_file(file_path: str, data: List[Dict]):
    """Save data to a JSONL file."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"✅ Updated {file_path}")
    except Exception as e:
        print(f"❌ Error saving {file_path}: {e}")

def get_questions_from_data(data: List[Dict]) -> Set[str]:
    """Extract questions from the data."""
    return {item.get('question', '') for item in data if item.get('question')}

def get_unverifiable_questions(data: List[Dict]) -> List[Dict]:
    """Get questions where verifiable is False."""
    return [item for item in data if item.get('verifiable') is False]

def find_question_in_data(data: List[Dict], question: str) -> Dict:
    """Find a specific question in the data."""
    for item in data:
        if item.get('question') == question:
            return item
    return None

def get_user_input(prompt: str) -> str:
    """Get user input with validation."""
    while True:
        response = input(prompt).strip().lower()
        if response in ['y', 'n', 'yes', 'no']:
            return response[0]  # Return just 'y' or 'n'
        print("Please enter 'y' or 'n'")

def get_answers_to_skip() -> Set[int]:
    """Get list of answer numbers to skip updating."""
    print("\n📋 Enter the numbers of answers you want to KEEP (not update) separated by commas.")
    print("   Example: 1,3,5 (to keep answers 1, 3, and 5 unchanged)")
    print("   Press Enter with no numbers to update all answers to original.")
    print("   Enter 'all' to skip all updates.")
    
    while True:
        user_input = input("Enter answer numbers to keep (or 'all'): ").strip()
        
        if user_input.lower() == 'all':
            return set()  # Empty set means skip all updates
        
        if not user_input:
            return set()  # Empty input means update all
        
        try:
            # Parse comma-separated numbers
            numbers = [int(x.strip()) for x in user_input.split(',') if x.strip()]
            # Convert to 1-based indexing (user sees 1,2,3 but we work with 0,1,2)
            return {num - 1 for num in numbers if num > 0}
        except ValueError:
            print("❌ Invalid input. Please enter numbers separated by commas (e.g., 1,3,5)")

def process_missing_questions(qna_data: List[Dict], verifier_data: List[Dict], missing_questions: Set[str], verifier_file: str):
    """Process missing questions by adding them all to verifier."""
    if not missing_questions:
        return 0
    
    print(f"\n🔍 Found {len(missing_questions)} missing questions to add...")
    print("=" * 80)
    
    # Display all missing questions
    missing_list = list(missing_questions)
    for i, question in enumerate(missing_list, 1):
        original_item = find_question_in_data(qna_data, question)
        answer = original_item.get('answer', 'No answer found') if original_item else 'No answer found'
        print(f"{i}. Q: {question[:80]}{'...' if len(question) > 80 else ''}")
        print(f"   A: {answer[:80]}{'...' if len(answer) > 80 else ''}")
        print()
    
    # Get user input on which to skip
    skip_indices = get_answers_to_skip()
    
    added_count = 0
    for i, question in enumerate(missing_list):
        if i not in skip_indices:
            original_item = find_question_in_data(qna_data, question)
            if original_item:
                new_item = {
                    'question': question,
                    'answer': original_item.get('answer', ''),
                    'verifiable': True
                }
                verifier_data.append(new_item)
                added_count += 1
    
    if added_count > 0:
        save_jsonl_file(verifier_file, verifier_data)
        print(f"✅ Added {added_count} questions to verifier")
    else:
        print("⏭️  No questions were added")
    
    return added_count

def process_unverifiable_questions(qna_data: List[Dict], verifier_data: List[Dict], unverifiable_questions: List[Dict], verifier_file: str):
    """Process unverifiable questions by updating them to original answers."""
    if not unverifiable_questions:
        return 0
    
    print(f"\n🔍 Found {len(unverifiable_questions)} unverifiable questions to update...")
    print("=" * 80)
    
    # Display all unverifiable questions
    for i, verifier_item in enumerate(unverifiable_questions, 1):
        question = verifier_item.get('question', '')
        verifier_answer = verifier_item.get('answer', '')
        
        original_item = find_question_in_data(qna_data, question)
        original_answer = original_item.get('answer', 'No original answer found') if original_item else 'No original answer found'
        
        print(f"{i}. Q: {question[:80]}{'...' if len(question) > 80 else ''}")
        print(f"   Current: {verifier_answer[:80]}{'...' if len(verifier_answer) > 80 else ''}")
        print(f"   Original: {original_answer[:80]}{'...' if len(original_answer) > 80 else ''}")
        print()
    
    # Get user input on which to skip
    skip_indices = get_answers_to_skip()
    
    updated_count = 0
    for i, verifier_item in enumerate(unverifiable_questions):
        if i not in skip_indices:
            question = verifier_item.get('question', '')
            original_item = find_question_in_data(qna_data, question)
            if original_item:
                # Update the answer in verifier_data
                for item in verifier_data:
                    if item.get('question') == question:
                        item['answer'] = original_item.get('answer', '')
                        item['verifiable'] = True
                        updated_count += 1
                        break
    
    if updated_count > 0:
        save_jsonl_file(verifier_file, verifier_data)
        print(f"✅ Updated {updated_count} questions to original answers")
    else:
        print("⏭️  No questions were updated")
    
    return updated_count

def compare_files(qna_file: str, verifier_file: str) -> Tuple[Set[str], List[Dict]]:
    """Compare qna_generator and verifier files."""
    qna_data = load_jsonl_file(qna_file)
    verifier_data = load_jsonl_file(verifier_file)
    
    qna_questions = get_questions_from_data(qna_data)
    verifier_questions = get_questions_from_data(verifier_data)
    
    # Questions in qna_generator but not in verifier
    missing_in_verifier = qna_questions - verifier_questions
    
    # Questions with verifiable=False in verifier
    unverifiable_questions = get_unverifiable_questions(verifier_data)
    
    return missing_in_verifier, unverifiable_questions, qna_data, verifier_data

def process_single_file(law_name: str):
    """Process a single law file."""
    qna_dir = Path("data/processed/qna_generator")
    verifier_dir = Path("data/processed/verifier")
    
    # Construct filenames
    filename = f"{law_name}.jsonl"
    qna_file = qna_dir / filename
    verifier_file = verifier_dir / filename
    
    # Check if files exist
    if not qna_file.exists():
        print(f"❌ Error: QNA file not found: {qna_file}")
        return
    
    if not verifier_file.exists():
        print(f"❌ Error: Verifier file not found: {verifier_file}")
        return
    
    print(f"📄 Processing: {filename}")
    print("=" * 80)
    
    # Compare the files
    missing_questions, unverifiable_questions, qna_data, verifier_data = compare_files(str(qna_file), str(verifier_file))
    
    # Report initial findings
    if missing_questions:
        print(f"❌ Questions missing in verifier ({len(missing_questions)}):")
        for i, question in enumerate(missing_questions, 1):
            print(f"   {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
    else:
        print("✅ All questions from qna_generator are present in verifier")
    
    if unverifiable_questions:
        print(f"\n⚠️  Questions with verifiable=False ({len(unverifiable_questions)}):")
        for i, item in enumerate(unverifiable_questions, 1):
            question = item.get('question', '')
            print(f"   {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
    else:
        print("✅ All questions in verifier are verifiable")
    
    # Interactive processing
    if missing_questions or unverifiable_questions:
        print(f"\n🔄 Starting interactive verification...")
        
        # Process missing questions
        added_count = process_missing_questions(qna_data, verifier_data, missing_questions, str(verifier_file))
        
        # Process unverifiable questions
        updated_count = process_unverifiable_questions(qna_data, verifier_data, unverifiable_questions, str(verifier_file))
        
        # Final summary
        print(f"\n📊 Final Summary for {law_name}:")
        print(f"   - Questions added: {added_count}")
        print(f"   - Questions updated: {updated_count}")
        print(f"   - Total changes: {added_count + updated_count}")
        
        if added_count + updated_count == 0:
            print("ℹ️  No changes were made")
        else:
            print("✅ File has been updated!")
    else:
        print("🎉 No issues found - file is already properly verified!")

def process_all_files():
    """Process all files in both directories."""
    # Define paths
    qna_dir = Path("data/processed/qna_generator")
    verifier_dir = Path("data/processed/verifier")
    
    # Check if directories exist
    if not qna_dir.exists():
        print(f"Error: {qna_dir} directory not found")
        return
    
    if not verifier_dir.exists():
        print(f"Error: {verifier_dir} directory not found")
        return
    
    # Get all files in both directories
    qna_files = list(qna_dir.glob("*.jsonl"))
    verifier_files = list(verifier_dir.glob("*.jsonl"))
    
    print(f"Found {len(qna_files)} files in qna_generator")
    print(f"Found {len(verifier_files)} files in verifier")
    print("-" * 80)
    
    # Track overall statistics
    total_missing_questions = 0
    total_unverifiable_questions = 0
    
    # Process each file pair
    for qna_file in qna_files:
        filename = qna_file.name
        verifier_file = verifier_dir / filename
        
        if not verifier_file.exists():
            print(f"⚠️  WARNING: No corresponding verifier file for {filename}")
            continue
        
        print(f"\n📄 Processing: {filename}")
        print("=" * 60)
        
        # Compare the files
        missing_questions, unverifiable_questions, _, _ = compare_files(str(qna_file), str(verifier_file))
        
        # Report results
        if missing_questions:
            print(f"❌ Questions missing in verifier ({len(missing_questions)}):")
            for i, question in enumerate(missing_questions, 1):
                print(f"   {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
            total_missing_questions += len(missing_questions)
        else:
            print("✅ All questions from qna_generator are present in verifier")
        
        if unverifiable_questions:
            print(f"⚠️  Questions with verifiable=False ({len(unverifiable_questions)}):")
            for i, item in enumerate(unverifiable_questions, 1):
                question = item.get('question', '')
                print(f"   {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
            total_unverifiable_questions += len(unverifiable_questions)
        else:
            print("✅ All questions in verifier are verifiable")
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 SUMMARY")
    print("=" * 80)
    print(f"Total questions missing in verifier: {total_missing_questions}")
    print(f"Total questions with verifiable=False: {total_unverifiable_questions}")
    print(f"Total issues found: {total_missing_questions + total_unverifiable_questions}")
    
    if total_missing_questions + total_unverifiable_questions == 0:
        print("\n🎉 All files are properly verified!")
    else:
        print("\n🔧 Issues found that need attention.")

def main():
    if law_name:
        print(f"🔍 Processing single file: {law_name}")
        process_single_file(law_name)
    else:
        print("🔍 Processing all files")
        process_all_files()

if __name__ == "__main__":
    main()
