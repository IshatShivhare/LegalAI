import json
import re

def clean_and_categorize_sections(json_data_string):
    """
    Cleans metadata and categorizes sections based on section_id order.

    Args:
        json_data_string (str): A string containing the JSON data of the law.

    Returns:
        tuple: A tuple containing two dictionaries:
               - cleaned_data: The main JSON structure with cleaned and in-order sections.
               - out_of_order_sections_data: A separate JSON structure for out-of-order sections.
    """
    data = json.loads(json_data_string)
    
    cleaned_sections = []
    out_of_order_sections = []
    
    expected_section_number = 1
    
    # Create a copy of the original data structure for cleaned output
    cleaned_data = {k: v for k, v in data.items() if k != "sections"}
    cleaned_data["sections"] = cleaned_sections

    # Create a structure for out-of-order sections
    out_of_order_sections_data = {
        "law_name": data.get("law_name", "unknown_law"),
        "extraction_date": data.get("extraction_date"),
        "total_out_of_order_sections": 0,
        "sections": out_of_order_sections
    }

    keywords_to_extract = ["Illustration", "Explanation", "State-Amendment", "Exception"]
    # Regex to find keywords, case-insensitive, with optional leading/trailing punctuation/spaces
    # and capture the actual keyword.
    # We look for the keyword as a whole word, optionally followed by a colon or dot and spaces.
    # Using non-capturing groups for common prefixes like "(a)", "(b)"
    # Also handle "Explanation.—" pattern where em-dash is present
    keyword_pattern = re.compile(
        r'(?i)\b(?:' + '|'.join(keywords_to_extract) + r')(?:\.|\—|\s*[:.]?|\s*)',
        re.IGNORECASE
    )


    for section in data.get("sections", []):
        current_section_id = section.get("section_id", "")
        
        # Extract numeric part for order checking (e.g., "1." -> 1, "2A." -> 2)
        match = re.match(r'(\d+)', current_section_id)
        numeric_id = int(match.group(1)) if match else None

        # Check for order
        if numeric_id is not None and numeric_id == expected_section_number:
            # This section is in order, proceed with cleaning metadata
            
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

            # Do not modify the original text
            cleaned_section["text"] = section.get("text", "").strip()

            # Overwrite metadata (even if none are found, we want a clean state)
            cleaned_section["metadata"] = ", ".join(sorted(found_metadata_terms))
            
            cleaned_sections.append(cleaned_section)
            expected_section_number += 1 # Increment for the next expected section
        else:
            # Section is out of order or invalid section_id, add to out-of-order list
            out_of_order_sections.append(section)
            # Do NOT increment expected_section_number, as we are still looking for it.
            # This logic assumes the 'in-order' sections are strictly sequential.
            # If the original JSON can skip numbers and then resume, this logic needs adjustment.
            # For strict sequential, this is correct.

    out_of_order_sections_data["total_out_of_order_sections"] = len(out_of_order_sections)

    return cleaned_data, out_of_order_sections_data

# --- How to use this code ---
# 1. Read your JSON file content into a string.
#    Example:
with open('./data/processed/extractor/Consumer Protection Act, 2019.json', 'r', encoding='utf-8') as f:
    json_content = f.read()

# 2. Call the function:
cleaned_json, extra_sections_json = clean_and_categorize_sections(json_content)

# 3. Save the results to new JSON files:
with open('Consumer Protection Act, 2019_cleaned.json', 'w', encoding='utf-8') as f:
    json.dump(cleaned_json, f, indent=2, ensure_ascii=False)
#
with open('Consumer Protection Act, 2019_extra_sections.json', 'w', encoding='utf-8') as f:
    json.dump(extra_sections_json, f, indent=2, ensure_ascii=False)