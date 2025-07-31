import json
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple
from datetime import datetime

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

def create_update_file(law_name: str, missing_questions: Set[str], unverifiable_questions: List[Dict], qna_data: List[Dict]):
    """Create a text file with all missing and unverifiable Q&A pairs."""
    updates_dir = Path("scripts/updates")
    updates_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{law_name.replace(' ', '_').replace(',', '')}_{timestamp}.txt"
    update_file_path = updates_dir / filename
    
    try:
        with open(update_file_path, 'w', encoding='utf-8') as f:
            f.write(f"UPDATE FILE FOR: {law_name}\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            # Section 1: Missing Questions (need to be added to verifier)
            if missing_questions:
                f.write("SECTION 1: MISSING QUESTIONS (Need to be added to verifier)\n")
                f.write("-" * 60 + "\n")
                f.write("These questions are needed to be verified. Check each question and its answer thoroughly and verify if the answers are accurate.\n")
                f.write("ACTION: Give the question numbers which needs an update to their answers \n\n")
                
                for i, question in enumerate(missing_questions, 1):
                    original_item = find_question_in_data(qna_data, question)
                    original_answer = original_item.get('answer', 'No answer found') if original_item else 'No answer found'
                    
                    f.write(f"{i}. QUESTION: {question}\n")
                    f.write(f"   ANSWER: {original_answer}\n")
                    f.write("-" * 40 + "\n\n")
            else:
                f.write("SECTION 1: MISSING QUESTIONS\n")
                f.write("-" * 60 + "\n")
                f.write("✅ No missing questions found.\n\n")
            
            # Section 2: Unverifiable Questions (need to be updated)
            if unverifiable_questions:
                f.write("SECTION 2: UNVERIFIABLE QUESTIONS (Need to be updated)\n")
                f.write("-" * 60 + "\n")
                f.write("Now, these questions were verified but are going to be updated back to the original answers. Double check if the original answer is correct or if the updated answer was more accurate or the question requires a new answer.\n")
                f.write("ACTION: Give the question numbers which should stay as it is or need a completely new answers.\n\n")
                
                for i, verifier_item in enumerate(unverifiable_questions, 1):
                    question = verifier_item.get('question', '')
                    verifier_answer = verifier_item.get('answer', '')
                    
                    # Find the original answer from qna_generator
                    original_item = find_question_in_data(qna_data, question)
                    original_answer = original_item.get('answer', 'No original answer found') if original_item else 'No original answer found'
                    
                    f.write(f"{i}. QUESTION: {question}\n")
                    f.write(f"   ORIGINAL ANSWER: {original_answer}\n")
                    f.write(f"   UPDATED ANSWER: {verifier_answer}\n")
                    f.write("-" * 40 + "\n\n")
            else:
                f.write("SECTION 2: UNVERIFIABLE QUESTIONS\n")
                f.write("-" * 60 + "\n")
                f.write("✅ No unverifiable questions found.\n\n")
            
            # Summary
            f.write("SUMMARY\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total missing questions: {len(missing_questions)}\n")
            f.write(f"Total unverifiable questions: {len(unverifiable_questions)}\n")
            f.write(f"Total actions needed: {len(missing_questions) + len(unverifiable_questions)}\n\n")
            
            if len(missing_questions) + len(unverifiable_questions) == 0:
                f.write("🎉 No updates needed - all files are properly verified!\n")
            else:
                f.write("📝 Please review the above sections and update the verifier file accordingly.\n")
        
        print(f"✅ Update file created: {update_file_path}")
        return update_file_path
        
    except Exception as e:
        print(f"❌ Error creating update file: {e}")
        return None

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
    
    # Create update file
    if missing_questions or unverifiable_questions:
        print(f"\n📝 Creating update file...")
        update_file_path = create_update_file(law_name, missing_questions, unverifiable_questions, qna_data)
        
        if update_file_path:
            print(f"\n📊 Summary for {law_name}:")
            print(f"   - Questions missing: {len(missing_questions)}")
            print(f"   - Questions unverifiable: {len(unverifiable_questions)}")
            print(f"   - Total issues: {len(missing_questions) + len(unverifiable_questions)}")
            print(f"   - Update file: {update_file_path}")
        else:
            print("❌ Failed to create update file")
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
    files_with_issues = []
    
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
        missing_questions, unverifiable_questions, qna_data, verifier_data = compare_files(str(qna_file), str(verifier_file))
        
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
        
        # Create update file for this law if there are issues
        if missing_questions or unverifiable_questions:
            law_name = filename.replace('.jsonl', '')
            update_file_path = create_update_file(law_name, missing_questions, unverifiable_questions, qna_data)
            if update_file_path:
                files_with_issues.append((law_name, update_file_path))
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 SUMMARY")
    print("=" * 80)
    print(f"Total questions missing in verifier: {total_missing_questions}")
    print(f"Total questions with verifiable=False: {total_unverifiable_questions}")
    print(f"Total issues found: {total_missing_questions + total_unverifiable_questions}")
    print(f"Files with issues: {len(files_with_issues)}")
    
    if files_with_issues:
        print("\n📝 Update files created:")
        for law_name, file_path in files_with_issues:
            print(f"   - {law_name}: {file_path}")
    
    if total_missing_questions + total_unverifiable_questions == 0:
        print("\n🎉 All files are properly verified!")
    else:
        print("\n🔧 Issues found - check the update files in scripts/updates/ folder.")

def main():
    if law_name:
        print(f"🔍 Processing single file: {law_name}")
        process_single_file(law_name)
    else:
        print("🔍 Processing all files")
        process_all_files()

if __name__ == "__main__":
    main()