import os
import json

def clean_text(text):
    text = text.replace('\n', ' ')
    text = text.replace('\"', '\'')
    text = text.replace('*', '')
    text = text.replace('[', '(').replace(']', ')')
    return text

def clean_all_jsonl_files(directory):
    processed_count = 0

    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return

    for filename in os.listdir(directory):
        if filename.endswith(".jsonl"):
            file_path = os.path.join(directory, filename)
            cleaned_lines = []

            try:
                with open(file_path, 'r', encoding='utf-8') as infile:
                    for line in infile:
                        try:
                            data = json.loads(line)
                            if 'question' in data:
                                data['question'] = clean_text(data['question'])
                            if 'answer' in data:
                                data['answer'] = clean_text(data['answer'])
                            cleaned_lines.append(json.dumps(data, ensure_ascii=False))
                        except json.JSONDecodeError:
                            print(f"Skipping invalid JSON line in {filename}")
                
                with open(file_path, 'w', encoding='utf-8') as outfile:
                    for line in cleaned_lines:
                        outfile.write(line + '\n')

                processed_count += 1
                print(f"✔ Processed: {filename}")

            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

    print(f"\n✅ Total files successfully processed: {processed_count}")

# Example usage
clean_all_jsonl_files('data/processed/verifier')
