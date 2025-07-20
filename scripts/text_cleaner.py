import json
import re

ACT_NAME = "The Indian Stamp Act, 1899"

def clean_metadata_in_sections(json_data_string):
    """
    Cleans section metadata by identifying keywords like Illustration, Explanation, etc.

    Args:
        json_data_string (str): A string containing the JSON data of the law.

    Returns:
        dict: Cleaned JSON structure with updated metadata in sections.
    """
    data = json.loads(json_data_string)

    keywords_to_extract = ["Illustration", "Explanation", "State-Amendment", "State Amendment", "Exception"]

    # Regex pattern to find metadata terms
    keyword_pattern = re.compile(
        r'(?i)\b(?:' + '|'.join(keywords_to_extract) + r')(?:\.|\—|\s*[:.]?|\s*)',
        re.IGNORECASE
    )

    cleaned_sections = []
    
    for section in data.get("sections", []):
        # Make a mutable copy of the section
        cleaned_section = section.copy()

        section_text = cleaned_section.get("text", "")
        found_metadata_terms = []

        # Find all occurrences of keywords in the text
        matches = list(keyword_pattern.finditer(section_text))

        for match_obj in matches:
            matched_keyword = match_obj.group(0).strip().replace('.', '').replace('—', '').strip()
            for kw in keywords_to_extract:
                if kw.lower() in matched_keyword.lower():
                    found_metadata_terms.append(kw)
                    break

        # Clean and assign text and metadata
        cleaned_section["text"] = section_text.strip()
        cleaned_section["metadata"] = ", ".join(sorted(set(found_metadata_terms)))

        cleaned_sections.append(cleaned_section)

    # Update data with cleaned sections
    cleaned_data = {k: v for k, v in data.items()}
    cleaned_data["sections"] = cleaned_sections

    return cleaned_data

# --- How to use this code ---
# 1. Read your JSON file content into a string.
with open(f'./data/processed/extractor/{ACT_NAME}.json', 'r', encoding='utf-8') as f:
    json_content = f.read()

# 2. Call the function
cleaned_json = clean_metadata_in_sections(json_content)

# 3. Save the result
with open(f'{ACT_NAME}_cleaned.json', 'w', encoding='utf-8') as f:
    json.dump(cleaned_json, f, indent=2, ensure_ascii=False)
