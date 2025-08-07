"""
Extractor Agent for processing legal documents
"""
import os
import json
import re
import time
from typing import List, Dict, Optional
import fitz  # PyMuPDF
from google import genai
from google.genai import types

from dataset_preparation.config.settings import EXTRACTOR_CONFIG, LLM_CONFIG
from dataset_preparation.utils.file_utils import save_json, load_json, get_processed_path, extract_section_number

class ExtractorAgent:
    """Legal document processor with overlapping chunks to capture cut-off sections and schedules"""
    
    def __init__(self):
        self.max_chunk_size = EXTRACTOR_CONFIG["max_chunk_size"]
        self.overlap_size = EXTRACTOR_CONFIG["overlap_size"]
        self.rate_limit_delay = EXTRACTOR_CONFIG["rate_limit_delay"]
        
        # Initialize Gemini client
        self.client = genai.Client(api_key=LLM_CONFIG["gemini"]["api_key"])
    
    def process(self, law_path: str, law_name: str) -> List[Dict]:
        """Process a law PDF and return all sections and schedules"""
        print(f"📖 Processing {law_name}...")
        
        # Check if already processed
        output_path = get_processed_path("extractor", law_name)
        if os.path.exists(output_path):
            print(f"📂 Loading existing extracted data for {law_name}")
            return self.load_extracted_data(law_name)
        
        try:
            # Extract text from PDF
            full_text = self._extract_text_from_pdf(law_path)
            if not full_text:
                print(f"⚠️ No text extracted from {law_path}")
                return []
            
            print(f"📄 Extracted {len(full_text)} characters from PDF")
            
            # Create overlapping chunks
            chunks = self._create_overlapping_chunks(full_text)
            print(f"📦 Created {len(chunks)} overlapping chunks")
            
            # Process each chunk
            all_sections = []
            for i, chunk in enumerate(chunks):
                print(f"🔄 Processing chunk {i+1}/{len(chunks)}")
                
                sections = self._process_chunk(chunk, law_name, i+1)
                if sections:
                    all_sections.extend(sections)
                
                # Simple rate limiting
                if i < len(chunks) - 1:
                    time.sleep(self.rate_limit_delay)
            
            # Merge partial sections and remove duplicates
            merged_sections = self._merge_and_deduplicate(all_sections)
            
            # Save extracted data
            self.save_extracted_data(law_name, merged_sections)
            
            print(f"✅ Extracted {len(merged_sections)} sections and schedules from {law_name}")
            return merged_sections
            
        except Exception as e:
            print(f"❌ Error processing {law_name}: {e}")
            return []
    
    def save_extracted_data(self, law_name: str, sections: List[Dict]) -> bool:
        """Save extracted sections to file"""
        output_data = {
            "law_name": law_name,
            "extraction_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_sections": len(sections),
            "sections": sections
        }
        
        output_path = get_processed_path("extractor", law_name)
        return save_json(output_data, output_path)
    
    def load_extracted_data(self, law_name: str) -> List[Dict]:
        """Load previously extracted sections"""
        output_path = get_processed_path("extractor", law_name)
        data = load_json(output_path)
        
        if data and "sections" in data:
            print(f"📂 Loaded {len(data['sections'])} sections from {output_path}")
            return data["sections"]
        else:
            print(f"⚠️ No valid extracted data found at {output_path}")
            return []
    
    def _extract_text_from_pdf(self, law_path: str) -> str:
        """Extract text from PDF"""
        try:
            with fitz.open(law_path) as doc:
                full_text = ""
                for page in doc:
                    page_text = page.get_text()
                    if page_text.strip():
                        full_text += page_text + "\n"
                return full_text.strip()
        except Exception as e:
            print(f"Error reading PDF {law_path}: {e}")
            return ""
    
    def _create_overlapping_chunks(self, text: str) -> List[str]:
        """Create overlapping chunks to ensure no sections or schedules are lost"""
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.max_chunk_size
            
            # Get chunk
            chunk = text[start:end]
            
            # If not the last chunk, try to break at section/schedule boundary or sentence
            if end < len(text):
                # Look for the last section/schedule start pattern in the chunk
                section_pattern = r'\n\s*\d+[A-Z]?\.\s+'
                schedule_pattern = r'\n\s*(Schedule|SCHEDULE)\s*[IVX\dA-Z]+[:\.\s]+'
                
                # Find all matches for both patterns
                section_matches = list(re.finditer(section_pattern, chunk))
                schedule_matches = list(re.finditer(schedule_pattern, chunk))
                
                # Combine and sort matches by position
                all_matches = [(m.start(), 'section') for m in section_matches] + \
                             [(m.start(), 'schedule') for m in schedule_matches]
                all_matches.sort()
                
                if all_matches:
                    # Break after the last complete section/schedule in this chunk
                    last_match_start = all_matches[-1][0]
                    if last_match_start > self.max_chunk_size * 0.6:  # Only if section is in latter part
                        chunk = chunk[:last_match_start]
                        end = start + last_match_start
                else:
                    # Fall back to breaking at last newline
                    last_newline = chunk.rfind('\n')
                    if last_newline > self.max_chunk_size * 0.8:
                        chunk = chunk[:last_newline]
                        end = start + last_newline
            
            chunks.append(chunk)
            
            # Calculate next start position with overlap
            if end >= len(text):
                break
            
            # Move start forward, but with overlap
            start = end - self.overlap_size
            
            # Ensure we don't go backwards
            if start < 0:
                start = 0
        
        return chunks
    
    def _process_chunk(self, chunk_text: str, law_name: str, chunk_num: int) -> List[Dict]:
        """Process a single chunk with Gemini LLM"""
        prompt = self._get_extraction_prompt(law_name, chunk_text, chunk_num)
        
        try:
            print(f"🤖 Sending chunk {chunk_num} to Gemini...")
            
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            
            # Check if response was successful
            if response and hasattr(response, 'text') and response.text:
                response_text = response.text.strip()
                print(f"✅ Gemini response successful for chunk {chunk_num} - Length: {len(response_text)} chars")
                
                # Parse the response
                sections = self._parse_response(response_text)
                
                if sections:
                    print(f"📋 Successfully parsed {len(sections)} sections from chunk {chunk_num}")
                else:
                    print(f"⚠️ No valid sections parsed from chunk {chunk_num} response")
                
                # Add chunk metadata to each section
                for section in sections:
                    section['chunk_number'] = chunk_num
                    section['chunk_position'] = self._determine_section_position(section, chunk_text)
                
                return sections
            else:
                print(f"❌ Gemini returned empty or invalid response for chunk {chunk_num}")
                return []
            
        except Exception as e:
            print(f"❌ LLM processing failed for chunk {chunk_num}: {e}")
            return []
    
    def _get_extraction_prompt(self, law_name: str, chunk_text: str, chunk_num: int) -> str:
        """Generate extraction prompt for LLM"""
        return f"""You are an expert legal document extractor. Extract ALL legal sections from this document chunk, including partial sections and schedules.

Act Name: {law_name}
Chunk Number: {chunk_num}

INSTRUCTIONS:
1. Find sections starting with numbers + dot (e.g., "1.", "2.", "15A.")
2. Find schedules having "Schedule" or "SCHEDULE" in the heading (e.g.,"THE SCHDULE", "THE FIRST SCHEDULE", "THE SECOND SCHEDULE")
3. Extract BOTH complete AND partial sections/schedules
4. For partial sections/schedules, extract what you can see
5. Mark each section/schedule as complete or partial
6. Preserve exact text content
7. If there are any state amendments, do not add the whole amendment. Just mention the state names where the amendments are.

Return valid JSON:
{{
  "sections": [
    {{
      "act": "{law_name}",
      "section_id": "section number",
      "title": "section title/heading", 
      "text": "section text (complete or partial; do not include the section number). Add names of state where there are amendments.",
      "metadata": "any additional information like illustrations, explanations, state-amendments, OR 'Schedule I referred'(or whatever is the schedule number is) if a schedule is mentioned.",
      "is_complete": true/false,
      "is_partial_start": true/false,
      "is_partial_end": true/false
    }}
  ]
}}

RULES:
- For regular sections: Use section numbers like "1", "2A", "15" in section_id
- For schedules: Use full schedule names like "Schedule I", "First Schedule" in section_id
- For schedules: Add "schedule" in the metadata field to identify them
- Mark "is_complete": false for any section/schedule that appears cut off
- Mark "is_partial_start": true if section/schedule starts mid-way through
- Mark "is_partial_end": true if section/schedule ends abruptly  
- Use empty string "" for missing fields
- Extract exact text, don't summarize
- Add metadata if there are any illustrations, state-amendments, explanations, exceptions.
- Do not add any special characters in the text and return a proper JSON format.
- Strictly do not add the footnotes or the prefix numbers related to it and ignore them.
Document chunk:
{chunk_text}"""
    
    def _determine_section_position(self, section: Dict, chunk_text: str) -> str:
        """Determine if section appears at start, middle, or end of chunk"""
        section_text = section.get('text', '')
        if not section_text:
            return 'unknown'
        
        # Find where this section appears in the chunk
        section_start = chunk_text.find(section_text[:100])  # Use first 100 chars to find position
        
        chunk_length = len(chunk_text)
        
        if section_start < chunk_length * 0.1:
            return 'start'
        elif section_start > chunk_length * 0.9:
            return 'end'
        else:
            return 'middle'
    
    def _parse_response(self, response_text: str) -> List[Dict]:
        """Parse LLM response and extract sections"""
        try:
            # Clean response text
            json_text = response_text.strip()
            
            # Extract JSON from code blocks if present
            if "```json" in json_text:
                json_text = json_text.split("```json")[1].split("```")[0]
                print("🔧 Extracted JSON from code block")
            elif "```" in json_text:
                json_text = json_text.split("```")[1].split("```")[0]
                print("🔧 Extracted content from code block")
            
            json_text = json_text.strip()
            
            # Parse JSON
            data = json.loads(json_text)
            print("✅ JSON parsing successful")
            
            # Validate structure
            if not isinstance(data, dict) or 'sections' not in data:
                print("❌ Invalid response structure - missing 'sections' key or not a dict")
                return []
            
            sections = data['sections']
            if not isinstance(sections, list):
                print("❌ Sections is not a list")
                return []
            
            print(f"📊 Found {len(sections)} raw sections in response")
            
            # Validate each section
            valid_sections = []
            invalid_count = 0
            schedule_count = 0
            
            for i, section in enumerate(sections):
                if self._is_valid_section(section):
                    # Set default values for new fields
                    section.setdefault('is_complete', True)
                    section.setdefault('is_partial_start', False)
                    section.setdefault('is_partial_end', False)
                    
                    # Count schedules
                    if 'schedule' in section.get('metadata', '').lower():
                        schedule_count += 1
                    
                    valid_sections.append(section)
                else:
                    invalid_count += 1
                    print(f"⚠️ Invalid section {i+1}: missing required fields or empty content")
            
            if invalid_count > 0:
                print(f"⚠️ Skipped {invalid_count} invalid sections")
            
            if schedule_count > 0:
                print(f"📋 Found {schedule_count} schedule entries")
            
            print(f"✅ Successfully validated {len(valid_sections)} sections/schedules")
            return valid_sections
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON parsing failed: {e}")
            print(f"📄 Response preview: {response_text[:200]}...")
            return []
        except Exception as e:
            print(f"❌ Response parsing error: {e}")
            return []
    
    def _is_valid_section(self, section: Dict) -> bool:
        """Validate section has required fields"""
        required_fields = ['act', 'section_id', 'title', 'text']
        
        if not isinstance(section, dict):
            return False
        
        for field in required_fields:
            if field not in section:
                return False
            if not isinstance(section[field], str):
                return False
        
        # Section must have actual content
        if not section['section_id'].strip() or not section['text'].strip():
            return False
        
        return True
    
    def _merge_and_deduplicate(self, sections: List[Dict]) -> List[Dict]:
        """Merge partial sections and remove duplicates"""
        # Group sections by section_id
        sections_by_id = {}
        for section in sections:
            section_id = section['section_id']
            if section_id not in sections_by_id:
                sections_by_id[section_id] = []
            sections_by_id[section_id].append(section)
        
        merged_sections = []
        
        for section_id, section_list in sections_by_id.items():
            if len(section_list) == 1:
                # Single section, just add it
                merged_sections.append(section_list[0])
            else:
                # Multiple sections with same ID - merge them
                merged_section = self._merge_duplicate_sections(section_list)
                if merged_section:
                    merged_sections.append(merged_section)
        
        # Sort sections and schedules separately, then combine
        regular_sections = [s for s in merged_sections if 'schedule' not in s.get('metadata', '').lower()]
        schedule_sections = [s for s in merged_sections if 'schedule' in s.get('metadata', '').lower()]
        
        # Sort regular sections by section number
        regular_sections.sort(key=lambda x: extract_section_number(x['section_id']))
        
        # Sort schedules by their identifier
        schedule_sections.sort(key=lambda x: x['section_id'])
        
        # Combine: regular sections first, then schedules
        final_sections = regular_sections + schedule_sections
        
        print(f"🔗 Merged {len(sections)} raw sections into {len(final_sections)} unique sections/schedules")
        print(f"📋 Regular sections: {len(regular_sections)}, Schedules: {len(schedule_sections)}")
        
        return final_sections
    
    def _merge_duplicate_sections(self, section_list: List[Dict]) -> Dict:
        """Merge multiple versions of the same section"""
        # Sort by chunk number to process in order
        section_list.sort(key=lambda x: x.get('chunk_number', 0))
        
        # Find the most complete version
        complete_sections = [s for s in section_list if s.get('is_complete', True)]
        
        if complete_sections:
            # Use the first complete section
            best_section = complete_sections[0]
        else:
            # Try to merge partial sections
            best_section = self._merge_partial_sections(section_list)
        
        # Clean up the merged section
        if 'chunk_number' in best_section:
            del best_section['chunk_number']
        if 'chunk_position' in best_section:
            del best_section['chunk_position']
        
        return best_section
    
    def _merge_partial_sections(self, section_list: List[Dict]) -> Dict:
        """Merge partial sections into one complete section"""
        # Start with the first section as base
        merged = section_list[0].copy()
        
        # Combine text from all sections, removing duplicates
        all_text = []
        seen_text_parts = set()
        
        for section in section_list:
            text = section.get('text', '').strip()
            if text:
                # Split into sentences to avoid duplicating text
                sentences = re.split(r'(?<=[.!?])\s+', text)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if sentence and sentence not in seen_text_parts:
                        seen_text_parts.add(sentence)
                        all_text.append(sentence)
        
        # Reconstruct the merged text
        merged['text'] = ' '.join(all_text)
        merged['is_complete'] = True
        merged['is_partial_start'] = False
        merged['is_partial_end'] = False
        
        # Preserve schedule metadata if present
        original_metadata = merged.get('metadata', '')
        if 'schedule' in original_metadata.lower():
            merged['metadata'] = f"{original_metadata} (Merged from {len(section_list)} partial sections)"
        else:
            merged['metadata'] = f"Merged from {len(section_list)} partial sections"
        
        return merged