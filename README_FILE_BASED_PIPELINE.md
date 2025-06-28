# File-Based Multi-Agent Legal Dataset Pipeline

This document describes the updated pipeline that saves intermediate outputs from each agent in the `/data/processed/` folder structure, allowing for better data flow management and the ability to resume processing from any point.

## Overview

The pipeline now uses a file-based approach where each agent:
1. **Saves** its output to a specific folder in `/data/processed/`
2. **Loads** data from the previous agent's output folder
3. **Checks** if it has already processed the data to avoid re-processing

## Folder Structure

```
data/
├── processed/
│   ├── extractor/           # Extracted sections from PDFs
│   │   ├── law_name1.json
│   │   └── law_name2.json
│   ├── qna_generator/       # Generated Q&A pairs
│   │   ├── law_name1.jsonl
│   │   └── law_name2.jsonl
│   ├── verifier/           # Verified Q&A pairs
│   │   ├── law_name1.jsonl
│   │   └── law_name2.jsonl
│   └── paraphraser/        # Final paraphrased Q&A pairs
│       ├── law_name1.jsonl
│       └── law_name2.jsonl
├── raw/                    # Original PDF files
└── dataset/               # Final outputs and summaries
```

## Agent Flow

### 1. ExtractorAgent
- **Input**: PDF files from `/data/raw/`
- **Output**: `/data/processed/extractor/{law_name}.json`
- **Content**: Extracted sections with metadata

### 2. QnAGeneratorAgent
- **Input**: `/data/processed/extractor/{law_name}.json`
- **Output**: `/data/processed/qna_generator/{law_name}.jsonl`
- **Content**: Generated Q&A pairs for each section

### 3. VerifierAgent
- **Input**: `/data/processed/qna_generator/{law_name}.jsonl`
- **Output**: `/data/processed/verifier/{law_name}.jsonl`
- **Content**: Verified and corrected Q&A pairs

### 4. ParaphraseAgent
- **Input**: `/data/processed/verifier/{law_name}.jsonl`
- **Output**: `/data/processed/paraphraser/{law_name}.jsonl`
- **Content**: Final paraphrased Q&A pairs

## Usage

### Basic Usage

```python
from Data_Processing import RAGSFTPipeline

# Setup
laws = [
    "./data/raw/indian_contract_act_1872-pages-deleted.pdf",
    # Add more PDF paths here
]

# Create pipeline
pipeline = RAGSFTPipeline(vector_db_path="./vector_db")

# Run complete pipeline
result = pipeline.run(laws, reset_db=True, start_from="extractor")
```

### Resume from Specific Agent

```python
# Resume from Q&A generation (skip extraction)
result = pipeline.run(laws, reset_db=False, start_from="qna_generator")

# Resume from verification (skip extraction and Q&A generation)
result = pipeline.run(laws, reset_db=False, start_from="verifier")

# Resume from paraphrasing (skip all previous steps)
result = pipeline.run(laws, reset_db=False, start_from="paraphraser")
```

### Available Starting Points

- `"extractor"` - Start from PDF extraction (default)
- `"qna_generator"` - Start from Q&A generation
- `"verifier"` - Start from Q&A verification
- `"paraphraser"` - Start from paraphrasing

## Benefits

### 1. **Resumability**
- Can resume processing from any point if interrupted
- No need to re-run expensive operations

### 2. **Debugging**
- Easy to inspect intermediate outputs
- Can identify issues at specific stages

### 3. **Flexibility**
- Can run individual agents independently
- Easy to modify or replace specific agents

### 4. **Data Persistence**
- All intermediate data is preserved
- Can analyze data at each stage

## File Formats

### Extractor Output (JSON)
```json
{
  "law_name": "indian_contract_act_1872-pages-deleted",
  "extraction_date": "2024-01-15 10:30:00",
  "total_sections": 238,
  "sections": [
    {
      "act": "Indian Contract Act, 1872",
      "section_id": "1",
      "title": "Short title, extent and commencement",
      "text": "This Act may be called the Indian Contract Act, 1872...",
      "metadata": "Complete section",
      "is_complete": true
    }
  ]
}
```

### Q&A Generator Output (JSONL)
```jsonl
{"input": "Act: Indian Contract Act, 1872\nSection: 1 - Short title, extent and commencement\nContext: This Act may be called...\n\nQuestion: What is the full title of the Indian Contract Act?", "output": "The full title is 'The Indian Contract Act, 1872'."}
{"input": "Act: Indian Contract Act, 1872\nSection: 1 - Short title, extent and commencement\nContext: This Act may be called...\n\nQuestion: When did the Indian Contract Act come into force?", "output": "The Indian Contract Act, 1872 came into force on the first day of September, 1872."}
```

### Verifier/Paraphraser Output (JSONL)
Same format as Q&A Generator, but with verified/corrected answers.

## Testing

Run the test script to see the file-based pipeline in action:

```bash
python test_file_based_pipeline.py
```

This will:
1. Run the complete pipeline
2. Check intermediate files
3. Demonstrate resuming from a specific agent

## Error Handling

- Each agent checks if required input files exist
- Graceful handling of missing data
- Detailed logging for debugging
- Automatic directory creation

## Configuration

The pipeline uses the same configuration as before:
- Vector database path
- Embedding model
- API keys (OpenRouter, Gemini)
- Rate limiting settings

All intermediate data is automatically saved and loaded, making the pipeline more robust and easier to manage. 