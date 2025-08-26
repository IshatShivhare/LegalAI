import os
import json

# Fixed folder paths
VERIFIED = "data/processed/verifier"
PARAPHRASED = "data/processed/paraphraser"
SCENARIO_FOLDER = "data/processed/scenario-based"
GROUNDING_FOLDER = "data/processed/grounding"
MULTIHOP_FOLDER = "data/processed/multi-hop"
CROSS_ACT_FOLDER = "data/processed/cross-acts"
OUTOFCONTEXT_FOLDER = "data/processed/out-of-context"

OUTPUT_FOLDER = "data/dataset"

print("Choose mode:")
print("1. Foundation JSONL")
print("2. Paraphrased JSONL")
print("3. Scenario-based JSON")
print("4. Grounding JSON")
print("5. Multi-hop JSON")
print("6. Cross-act JSON")
print("7. Out-of-Context JSON")
choice = input("Enter choice (1/2/3/4/5/6/7): ").strip()

# Ask only for output filename
filename = input("Enter the output filename (with .json): ").strip()
output_file = os.path.join(OUTPUT_FOLDER, filename)

combined_data = []

if choice == "1":  # Foundation JSONL
    for filename in os.listdir(VERIFIED):
        if filename.endswith(".jsonl"):
            act_name = os.path.splitext(filename)[0]  # act name from filename
            file_path = os.path.join(VERIFIED, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        json_obj = json.loads(line.strip())
                        question = json_obj.get("question")
                        answer = json_obj.get("answer")
                        if question and answer:
                            combined_data.append({
                                "question": f"{question} ({act_name})",
                                "answer": answer
                            })
                    except json.JSONDecodeError as e:
                        print(f"Skipping line in {filename} (invalid JSONL): {e}")

elif choice == "2":  # Paraphrased JSONL
    for filename in os.listdir(PARAPHRASED):
        if filename.endswith(".jsonl"):
            act_name = os.path.splitext(filename)[0]
            file_path = os.path.join(PARAPHRASED, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        json_obj = json.loads(line.strip())
                        question = json_obj.get("input")
                        answer = json_obj.get("output")
                        if question and answer:
                            combined_data.append({
                                "question": f"{question} ({act_name})",
                                "answer": answer
                            })
                    except json.JSONDecodeError as e:
                        print(f"Skipping line in {filename} (invalid JSONL): {e}")

elif choice == "3":  # Scenario-based JSON
    for filename in os.listdir(SCENARIO_FOLDER):
        if filename.endswith(".json"):
            file_path = os.path.join(SCENARIO_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    json_data = json.load(f)
                    if isinstance(json_data, list):
                        for item in json_data:
                            question = item.get("question")
                            answer = item.get("answer")
                            if question and answer:
                                combined_data.append({
                                    "question": question,
                                    "answer": answer
                                })
                except json.JSONDecodeError as e:
                    print(f"Skipping {filename} (invalid JSON): {e}")

elif choice == "4":  # Grounding JSON
    for filename in os.listdir(GROUNDING_FOLDER):
        if filename.endswith(".json"):
            file_path = os.path.join(GROUNDING_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    json_data = json.load(f)
                    for entry in json_data:
                        extracted = {
                            "act": entry.get("act"),
                            "id": entry.get("id"),
                            "question": entry.get("question"),
                            "answer": entry.get("answer"),
                            "sections_cited": entry.get("sections_cited", []),
                            "exact_section_texts": entry.get("exact_section_texts", []),
                            "notes": entry.get("notes", "")
                        }
                        combined_data.append(extracted)
                except json.JSONDecodeError as e:
                    print(f"Skipping {filename} (invalid JSON): {e}")

elif choice == "5":  # Multi-hop JSON
    for filename in os.listdir(MULTIHOP_FOLDER):
        if filename.endswith(".json"):
            file_path = os.path.join(MULTIHOP_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    json_data = json.load(f)
                    if isinstance(json_data, list):
                        for item in json_data:
                            question = item.get("question")
                            thinking = item.get("thinking_process")
                            final_answer = item.get("final_answer")
                            if question and thinking and final_answer:
                                combined_data.append({
                                    "question": question,
                                    "thinking_process": thinking,
                                    "final_answer": final_answer
                                })
                except json.JSONDecodeError as e:
                    print(f"Skipping {filename} (invalid JSON): {e}")

elif choice == "6":  # Multi-hop JSON
    for filename in os.listdir(CROSS_ACT_FOLDER):
        if filename.endswith(".json"):
            file_path = os.path.join(CROSS_ACT_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    json_data = json.load(f)
                    if isinstance(json_data, list):
                        for item in json_data:
                            question = item.get("question")
                            thinking = item.get("thinking_process")
                            final_answer = item.get("final_answer")
                            if question and thinking and final_answer:
                                combined_data.append({
                                    "question": question,
                                    "thinking_process": thinking,
                                    "final_answer": final_answer
                                })
                except json.JSONDecodeError as e:
                    print(f"Skipping {filename} (invalid JSON): {e}")

elif choice == "7":  # Scenario-based JSON
    for filename in os.listdir(OUTOFCONTEXT_FOLDER):
        if filename.endswith(".json"):
            file_path = os.path.join(OUTOFCONTEXT_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    json_data = json.load(f)
                    if isinstance(json_data, list):
                        for item in json_data:
                            question = item.get("question")
                            answer = item.get("answer")
                            if question and answer:
                                combined_data.append({
                                    "question": question,
                                    "answer": answer
                                })
                except json.JSONDecodeError as e:
                    print(f"Skipping {filename} (invalid JSON): {e}")

else:
    print("Invalid choice!")
    exit(1)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as outfile:
    json.dump(combined_data, outfile, indent=2, ensure_ascii=False)

print(f"✅ Data merged and saved to {output_file}")
