# Legal Dataset Preparation Pipeline

A modular, professional pipeline for preparing legal datasets for fine-tuning large language models. This project is organized into three main components plus data storage.

## 🏗️ Project Architecture

The project is divided into **three main components** plus **data storage**:

```
Fine-Tuning/
├── dataset_preparation/     # Component 1: Dataset Preparation
│   ├── agents/             # AI agents (extractor, qna_generator, etc.)
│   ├── config/             # Configuration settings
│   ├── pipeline/           # Pipeline orchestration
│   └── utils/              # Utility functions
├── vector_db_manager/       # Component 2: Vector Database Management
│   ├── core/               # Core database functionality
│   ├── config/             # Database configuration
│   └── utils/              # Database utilities
├── fine_tuning/            # Component 3: Model Fine-tuning
│   ├── configs/            # Model configurations
│   ├── scripts/            # Training scripts
│   ├── models/             # Model checkpoints
│   └── evaluation/         # Evaluation metrics
├── data/                   # Data Storage (Component 4)
│   ├── raw/                # Original PDF files
│   ├── processed/          # Intermediate processing results
│   ├── dataset/            # Final datasets
│   └── vector_db/          # Vector database storage
├── scripts/                # Helper scripts
│   └── text_cleaner.py     # Manual text cleaning utility
├── logs/                   # Log files
├── tests/                  # Test files
├── main.py                 # Main execution script
├── requirements.txt        # Dependencies
└── README.md               # This file
```

## 🔧 Component Overview

### 1. Dataset Preparation Component
**Purpose**: Extract, process, and generate legal datasets from PDF documents

**Features**:
- PDF text extraction with overlapping chunks
- LLM-powered section and schedule identification
- Q&A generation with RAG context (automatically includes related schedules)
- Verification and paraphrasing (automatically includes related schedules)
- Automatic data validation

**Key Files**:
- `dataset_preparation/agents/extractor_agent.py` - PDF processing (extracts both sections and schedules)
- `dataset_preparation/pipeline/dataset_pipeline.py` - Main pipeline
- `dataset_preparation/config/settings.py` - Configuration

### 2. Vector Database Manager Component
**Purpose**: Manage vector database operations for storing and retrieving legal sections and schedules

**Features**:
- ChromaDB integration with persistent storage
- Section and schedule indexing and retrieval
- Metadata management
- Quality filtering
- Shared access for both dataset preparation and fine-tuning

**Key Files**:
- `vector_db_manager/core/vector_db.py` - Main database class (handles both sections and schedules)
- `vector_db_manager/utils/db_utils.py` - Database utilities
- `vector_db_manager/config/settings.py` - Database configuration

### 3. Fine-tuning Component
**Purpose**: Fine-tune language models using prepared datasets

**Features**:
- Model configuration management
- Training script templates
- Evaluation metrics
- Model checkpointing
- Integration with vector database for RAG

**Key Files**:
- `fine_tuning/configs/default_config.yaml` - Default training config
- `fine_tuning/scripts/` - Training and evaluation scripts
- `fine_tuning/models/` - Trained model storage

### 4. Data Storage
**Purpose**: Centralized data storage for all components

**Structure**:
- `data/raw/` - Original PDF documents
- `data/processed/` - Intermediate processing results
- `data/dataset/` - Final datasets for fine-tuning
- `data/vector_db/` - Vector database files

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd Fine-Tuning

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp env.example .env
# Edit .env with your API keys
```

### 2. Environment Setup

Create a `.env` file with your API keys:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
GEMINI_API_KEY=your_gemini_api_key
YOUR_SITE_URL=https://your-site.com
YOUR_SITE_NAME=Your Site Name
```

### 3. Add Your Legal Documents

Place your PDF law documents in the `data/raw/` directory:

```bash
cp your_law_documents.pdf data/raw/
```

### 4. Run Dataset Preparation

```bash
# List available law files
python main.py --list-laws

# Run complete dataset preparation pipeline
python main.py

# Process specific files
python main.py --laws data/raw/contract_act.pdf data/raw/evidence_act.pdf

# Reset vector database
python main.py --reset-db
```

### 5. Fine-tune Model (Future)

```bash
cd fine_tuning
python scripts/train.py --config configs/default_config.yaml
```

### Manual Text Cleaning
Use the helper script for manual cleaning:
```bash
python scripts/text_cleaner.py
```

### Dataset Conversion for Fine-tuning
Convert processed datasets to training format with vector DB context retrieval:
```bash
python main.py --convert-dataset
```

This command:
- Processes all JSON files in `data/dataset/`
- Retrieves relevant context from the vector database
- Formats data for fine-tuning with proper prompt/response structure
- Splits data into training and validation sets
- Saves as JSONL files in `fine_tuning/data/`

**Note**: The `--convert-dataset` command handles import issues automatically and is the recommended way to run dataset conversion.

## 📊 Data Flow

```
PDF Documents → Dataset Preparation → Vector Database
                    ↓
              Processed Sections → Q&A Generation → Verification → Final Dataset
                    ↓
              Fine-tuning Component → Trained Model
```

## 🔍 Component Interaction

### Dataset Preparation ↔ Vector Database
- **Dataset Preparation** stores extracted sections and schedules in the vector database
- **Vector Database** provides RAG context for Q&A generation, including related schedules
- Both components share the same database configuration

### Fine-tuning ↔ Vector Database
- **Fine-tuning** can use vector database for RAG-enhanced training
- **Vector Database** provides additional context during evaluation
- Shared access enables advanced training techniques

### Dataset Preparation ↔ Fine-tuning
- **Dataset Preparation** generates training datasets
- **Fine-tuning** consumes these datasets for model training
- Standardized JSONL format ensures compatibility

## 🛠️ Configuration

### Dataset Preparation Configuration
Modify `dataset_preparation/config/settings.py`:

```python
EXTRACTOR_CONFIG = {
    "max_chunk_size": 15000,
    "overlap_size": 3000,
    "rate_limit_delay": 1.0
}

QNA_GENERATOR_CONFIG = {
    "questions_per_section": 5,
    "max_context_length": 4000,
    "temperature": 0.3
}
```

### Vector Database Configuration
Modify `vector_db_manager/config/settings.py`:

```python
VECTOR_DB_CONFIG = {
    "collection_name": "law_sections",
    "batch_size": 100,
    "n_results": 3
}
```

### Fine-tuning Configuration
Modify `fine_tuning/configs/default_config.yaml`:

```yaml
model:
  name: "microsoft/DialoGPT-medium"
  max_length: 512

training:
  batch_size: 4
  learning_rate: 5e-5
  num_epochs: 3
```

## 🔍 Monitoring and Debugging

### Check Processing Status
```bash
python main.py --status "Indian Contract Act, 1872"
```

### View Console Output
The pipeline provides detailed console output for monitoring progress and debugging issues.

### Manual Text Cleaning
Use the helper script for manual cleaning:
```bash
python scripts/text_cleaner.py
```

### Dataset Conversion for Fine-tuning
Convert processed datasets to training format with vector DB context retrieval:
```bash
python main.py --convert-dataset
```

This command:
- Processes all JSON files in `data/dataset/`
- Retrieves relevant context from the vector database
- Formats data for fine-tuning with proper prompt/response structure
- Splits data into training and validation sets
- Saves as JSONL files in `fine_tuning/data/`

**Note**: The `--convert-dataset` command handles import issues automatically and is the recommended way to run dataset conversion.

## 📈 Performance Tips

1. **Component Isolation**: Each component can be developed and tested independently
2. **Shared Database**: Vector database provides efficient data sharing between components
3. **Resume Capability**: Use `--start-from` to resume from any step
4. **Memory Management**: Adjust chunk sizes for large documents
5. **Rate Limiting**: Built-in delays prevent API rate limits

## 🐛 Troubleshooting

### Common Issues

1. **API Rate Limits**: Increase rate limit delays in settings
2. **Memory Issues**: Reduce chunk sizes in extractor config
3. **File Not Found**: Ensure PDFs are in `data/raw/` directory
4. **Vector DB Errors**: Use `--reset-db` to clear corrupted database

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- ChromaDB for vector database functionality
- Sentence Transformers for embeddings
- OpenAI and Google for LLM APIs
- PyMuPDF for PDF processing