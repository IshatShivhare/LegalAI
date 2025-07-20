# Legal Dataset Preparation Pipeline - Usage Examples

## Basic Pipeline Usage

### 1. Process all law files from the default data directory
```bash
python main.py
```

### 2. Process specific law files
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" "data/raw/Consumer Protection Act, 2019.pdf"
```

### 3. Start pipeline from a specific agent
```bash
python main.py --start-from qna_generator
```

### 4. Reset vector database before processing
```bash
python main.py --reset-db
```

## Vector Database Management

### 1. List available extractor files
```bash
python main.py --list-extractor-files
```

### 2. Update vector database from all extractor files
```bash
python main.py --update-vector-db
```

### 3. Reset and update vector database
```bash
python main.py --update-vector-db --reset-vector-db
```

### 4. Update vector database with specific laws only
```bash
python main.py --update-vector-db --specific-laws "Indian Contract Act, 1872" "Consumer Protection Act, 2019"
```

### 5. Reset and update with specific laws
```bash
python main.py --update-vector-db --reset-vector-db --specific-laws "Indian Contract Act, 1872"
```

### 6. Selectively update specific laws (delete existing sections first)
```bash
python main.py --update-vector-db --selective-update --specific-laws "Indian Contract Act, 1872" "Consumer Protection Act, 2019"
```

### 7. Reset and selectively update specific laws
```bash
python main.py --update-vector-db --reset-vector-db --selective-update --specific-laws "Indian Contract Act, 1872"
```

## Information and Status

### 1. List available law files
```bash
python main.py --list-laws
```

### 2. Check processing status for a specific law
```bash
python main.py --status "Indian Contract Act, 1872"
```

## Advanced Usage

### 1. Use custom data directory
```bash
python main.py --data-dir "custom/data/path"
```

### 2. Use custom vector database path
```bash
python main.py --vector-db-path "custom/vector/db/path"
```

### 3. Combine multiple options
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from extractor --reset-db
```

## Workflow Examples

### Complete workflow with manual vector database control:
1. **Extract sections from laws:**
   ```bash
   python main.py --start-from extractor
   ```

2. **Update vector database (optional):**
   ```bash
   python main.py --update-vector-db
   ```

3. **Continue with Q&A generation:**
   ```bash
   python main.py --start-from qna_generator
   ```

4. **Update vector database again if needed:**
   ```bash
   python main.py --update-vector-db --reset-vector-db
   ```

### Incremental updates:
```bash
# Add new law to vector database
python main.py --update-vector-db --specific-laws "New Law Name"

# Update specific laws after changes
python main.py --update-vector-db --specific-laws "Law 1" "Law 2"
```

## 1. Checking Status of Laws

### Check status of a specific law:
```bash
python main.py --status "Indian Contract Act, 1872"
```

### List all available law files:
```bash
python main.py --list-laws
```

### Check status for multiple laws:
```bash
python main.py --status "Indian Contract Act, 1872"
python main.py --status "Consumer Protection Act, 2019"
python main.py --status "Indian Evidence Act, 1872"
```

**Status Output Example:**
```
Processing status for Indian Contract Act, 1872:
  extractor: ✅
  qna_generator: ❌
  verifier: ❌
  paraphraser: ❌
  final_dataset: ❌
```

## 2. Running Single Agents

### Run only the extractor agent:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from extractor
```

### Run only the Q&A generator agent:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from qna_generator
```

### Run only the verifier agent:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from verifier
```

### Run only the paraphraser agent:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from paraphraser
```

## 3. Advanced Examples

### Reset database and run from beginning:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --reset-db --start-from extractor
```

### Use custom vector database path:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --vector-db-path "./custom_db" --start-from extractor
```

### Process multiple laws with single agent:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" "data/raw/Consumer Protection Act, 2019.pdf" --start-from extractor
```

### Use custom data directory:
```bash
python main.py --data-dir "./my_laws" --start-from extractor
```

## 4. Agent Dependencies

**Important:** Each agent depends on the previous ones:

1. **extractor** → Extracts sections and schedules from PDF (no dependencies)
2. **qna_generator** → Requires extractor to have run first. Automatically uses related schedules as context for Q&A generation.
3. **verifier** → Requires extractor and qna_generator to have run first. Automatically uses related schedules as context for verification.
4. **paraphraser** → Requires all previous agents to have run first. Automatically uses related schedules as context for paraphrasing.

> **Note:** Schedules are now automatically included and used as context whenever a section is processed by Q&A generation, verification, or paraphrasing. No extra user action is required.

## 5. Common Workflow

### Step 1: Check what laws are available
```bash
python main.py --list-laws
```

### Step 2: Check current status
```bash
python main.py --status "Indian Contract Act, 1872"
```

### Step 3: Run extractor only
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from extractor
```

### Step 4: Check status again
```bash
python main.py --status "Indian Contract Act, 1872"
```

### Step 5: Run next agent (Q&A generator)
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from qna_generator
```

### Step 6: Continue with remaining agents...
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from verifier
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from paraphraser
```

## 6. Troubleshooting

### If an agent fails, check the console output for error messages.

### If you need to restart from a specific point:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --start-from extractor
```

### If you want to completely reset and start over:
```bash
python main.py --laws "data/raw/Indian Contract Act, 1872.pdf" --reset-db --start-from extractor
```

## 7. Available Command Line Options

| Option | Description | Example |
|--------|-------------|---------|
| `--laws` | Specify law PDF files to process | `--laws file1.pdf file2.pdf` |
| `--data-dir` | Directory containing law PDFs | `--data-dir ./my_laws` |
| `--start-from` | Start pipeline from specific agent | `--start-from extractor` |
| `--reset-db` | Reset vector database before processing | `--reset-db` |
| `--vector-db-path` | Custom vector database path | `--vector-db-path ./custom_db` |
| `--list-laws` | List available law files and exit | `--list-laws` |
| `--status` | Check processing status for a law | `--status "Law Name"` |

## 8. Agent Names

- `extractor` - Extracts sections from PDF files
- `qna_generator` - Generates Q&A pairs from extracted sections
- `verifier` - Verifies and validates Q&A pairs
- `paraphraser` - Creates paraphrased versions of Q&A pairs 