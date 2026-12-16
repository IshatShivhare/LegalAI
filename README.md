# LegalAI — legal question answering with synthetic data, RAG and LoRA fine-tuning

[![CI](https://github.com/IshatShivhare/LegalAI/actions/workflows/ci.yml/badge.svg)](https://github.com/IshatShivhare/LegalAI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

An end-to-end pipeline that turns statute PDFs into a question-answering assistant that
cites the provisions it relies on. It covers 12 Indian commercial and civil statutes:

1. **Synthetic data generation.** A multi-agent LLM pipeline (Gemini) extracts every section of
   each Act, then generates, verifies and paraphrases questions. It also writes scenario,
   multi-step reasoning, cross-statute and out-of-scope questions: **10,213 examples of 7 types**.
2. **Retrieval.** Sections are indexed in Chroma, and the top candidates are reranked with a
   cross-encoder.
3. **Fine-tuning.** LoRA supervised fine-tuning of open chat models (Llama 3.1 8B, Qwen2.5 7B,
   Mistral 7B). Any Hugging Face chat model can be added with one YAML file.
4. **Evaluation.** A held-out test set of **74 questions approved by a practising lawyer**,
   scored on answer overlap, section-citation accuracy and retrieval quality, with an optional
   LLM judge.

> **Not legal advice.** This is a research and portfolio project. Generated answers can be wrong.

## Results

Fine-tuned **Llama 3.1 8B Instruct + LoRA**, answering with retrieved context (top 3 after
reranking), on the 74 expert-approved test questions
([predictions](results/generation/llama/predictions.jsonl), [metrics](results/generation/llama/metrics.json)):

| Metric | Score |
|---|---|
| Answers that cite a correct section | **70.3%** |
| Section-citation recall / precision | 63.7% / 68.2% |
| ROUGE-L F1 vs. the reference answer | 0.311 |
| Token F1 vs. the reference answer | 0.431 |
| Retrieved context contains a correct section (strict Hit@3) | 47.3% |

The model cites a correct provision more often (70%) than retrieval surfaces one (47%), so the
fine-tuned model has learned the statutes, not only how to copy context. Retrieval is the
clearest place to improve.

Scope of these numbers, and what is still pending:
- The released adapter was trained with the first version of the pipeline. That version had a
  leaky validation split, a duplicated index and full-sequence loss; all three are fixed in the
  current code ([details](#engineering-notes)).
- The prediction run used sampling (temperature 0.3).
- Baselines (base model, no RAG) and the Qwen/Mistral runs are not reported yet.
  `legalai infer --no-adapter` and `--no-rag` produce them; see [results/README.md](results/README.md).
- In the first retrieval experiment, cross-encoder reranking raised MRR@5 by 14% (0.537 → 0.610)
  for 34 ms more per query. That experiment used a lenient section matcher, so treat it as
  indicative; `legalai evaluate retrieval` recomputes it with strict matching.

## How it works

```mermaid
flowchart LR
    PDF[Statute PDFs] --> EXT[Extractor]
    EXT --> SEC[(Sections)]
    SEC --> IDX[(Chroma index)]
    SEC --> QNA[Q&A generator] --> VER[Verifier] --> PAR[Paraphraser]
    SEC --> SYN[Scenario / multi-hop / cross-act /<br/>out-of-scope / grounding generators]
    IDX -. related sections .-> QNA
    IDX -. evidence .-> VER
    VER --> DS[(Datasets)]
    PAR --> DS
    SYN --> DS
    DS --> SFT[SFT builder<br/>leakage-free split]
    IDX -. top-k + rerank .-> SFT
    SFT --> TRAIN[LoRA training]
    DS --> REVIEW[Lawyer review of<br/>grounding questions] --> TEST[(Test set: 74)]
    TRAIN --> INFER[Inference + RAG] --> EVAL[Evaluation]
    TEST --> INFER
```

| Stage | What it does |
|---|---|
| `extract` | Splits PDF text into overlapping windows and has the LLM return structured sections and schedules (id, title, text, notes). Parts of a section cut across windows are merged. Each Act is indexed as soon as it is extracted. |
| `qna` | Generates Q&A pairs over batches of sections, adding related sections retrieved from the index as context. |
| `verify` | Checks each answer against retrieved statute text, makes minimal corrections and flags answers it cannot verify. |
| `paraphrase` | Rewrites each question 3 ways (same answer) and drops near-duplicates by embedding similarity. |
| `scenario-based`, `multi-hop`, `cross-acts` | Fact-pattern questions, step-by-step reasoning across provisions, and reasoning across several Acts grouped by theme. |
| `out-of-context` | Questions outside the covered statutes (other areas of law, other jurisdictions, nonsense, unethical requests) paired with polite refusals. |
| `grounding` | Evaluation items with the cited sections, the verbatim provisions and a rationale. A practising lawyer reviewed all 96; the 74 approved form the test set. |

### Dataset

| Type | Examples | Used for |
|---|---:|---|
| foundation | 3,243 | training: verified section-level Q&A |
| paraphrased | 4,737 | training: 1,300 sampled |
| scenario-based | 690 | training |
| multi-hop | 700 | training, with reasoning targets |
| cross-acts | 126 | training, with reasoning targets |
| out-of-context | 621 | training: teaches the model to decline |
| grounding | 96 | held out: test set and retrieval evaluation |

Chat-formatted splits: 6,012 train / 668 validation / 74 test. Per-Act counts, schemas and
known issues are in the [data card](data/README.md).

## Quickstart

```bash
git clone https://github.com/IshatShivhare/LegalAI.git && cd LegalAI
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all,dev]"                             # or pick extras: datagen, rag, train
cp .env.example .env                                     # GEMINI_API_KEY, HF_TOKEN
pytest                                                   # 85 tests, no GPU or API keys needed
```

The processed data, datasets and splits are committed, so every step below can start from
the data in the repo.

```bash
# Retrieval (CPU, a few minutes): build the index from the extracted sections
legalai index build --reset
legalai index query "Is an email exchange a valid arbitration agreement?"

# Data generation (needs GEMINI_API_KEY). Stages are resumable; --force regenerates
legalai generate                                   # every PDF in data/raw, every stage
legalai generate "data/raw/IT Act, 2000.pdf" --stages extract qna verify
legalai status                                     # which stage outputs exist per Act

# Datasets
legalai dataset build                              # data/processed -> data/dataset/*.json
legalai dataset sft                                # -> data/sft/{train,val}.jsonl

# Fine-tuning and inference (GPU; HF_TOKEN for gated models and pushing adapters)
legalai models                                     # llama, mistral, qwen
legalai train --model llama --no-push
legalai infer --model llama                        # also: --no-rag, --no-adapter, --limit N

# Evaluation
legalai evaluate generation results/generation/llama/predictions.jsonl
legalai evaluate retrieval -k 5                    # dense vs. dense + rerank
legalai evaluate judge results/generation/llama/predictions.jsonl   # LLM judge
```

On a SLURM cluster: `mkdir -p logs && sbatch scripts/slurm/run.sbatch train --model qwen`.
More examples are in [docs/usage.md](docs/usage.md).

## Configuration and extension

All settings live in [`configs/pipeline.yaml`](configs/pipeline.yaml): paths, the LLM
provider and model, settings for every stage, retrieval and SFT options. Nothing is
hard-coded in the scripts.

- **Another model:** copy [`configs/models/llama.yaml`](configs/models/llama.yaml), change
  `model_name`, the LoRA targets and the training settings, then `legalai train --model <name>`.
  The `training:` block is passed straight to `transformers.TrainingArguments`.
  `load_in_4bit: true` turns on QLoRA.
- **Other statutes or jurisdictions:** put PDFs in `data/raw`, set `domain` (used in every
  prompt), and edit the cross-act themes and out-of-scope topics.
- **Another LLM provider:** implement the one-method `LLMClient` protocol in
  [`src/legalai/llm`](src/legalai/llm/base.py) and register it in `create_llm`.

## Repository layout

```
configs/            pipeline.yaml (all settings) and models/*.yaml (one per fine-tunable LLM)
data/
  raw/              12 statute PDFs
  processed/        per-stage, per-Act outputs (extractor, qna_generator, verifier, ...)
  dataset/          one JSON file per question type
  sft/              chat-format train / val / test splits
results/            predictions and evaluation reports
scripts/slurm/      generic SLURM job wrapper
src/legalai/
  llm/              LLM interface, Gemini client (retries, key rotation), JSON parsing
  datagen/          extractor, Q&A generator, verifier, paraphraser, synthetic generators, pipeline
  retrieval/        Chroma vector store and cross-encoder reranking
  dataset/          dataset assembly, SFT conversion, leakage-free split, test-set builder
  training/         prompts, loss masking, model handler, train, infer
  evaluation/       strict section matching, metrics, retrieval eval, LLM judge
  cli.py            `legalai` command
tests/              85 unit tests (fake LLM, retriever and tokenizer) and data-integrity checks
```

## Engineering notes

Problems found in the first version of the pipeline, and how they were fixed:

- **Validation leakage.** Paraphrases share their source question's answer, and a random split
  had put 31% of validation answers into training (206 of 668). Splits are now grouped by
  answer, so a question and its paraphrases always fall on the same side.
- **Duplicated index.** Document ids contained a random UUID, so re-indexing added a second
  copy of every section (2,852 stored documents, only 1,419 unique). Every test answer was generated
  with duplicated context. Ids are now deterministic and indexing uses upserts; results are
  also deduplicated at query time.
- **End-of-turn tokens never learned.** The language-model data collator masks padding
  tokens, and pad was set to the end-of-turn token, so training never supervised the end of an
  answer. Labels are now built explicitly. The prompt is masked (`completion_only_loss`), and
  the answer plus its end-of-turn token are trained.
- **Train/inference mismatch.** Retrieved context is truncated identically in both, chat
  templates are no longer given a second BOS token, and answers are decoded by token position
  instead of splitting on the word "assistant". Splitting cut off any answer that contained the
  word, including the system prompt's own "legal assistant".
- **Strict evaluation.** The first retrieval evaluation counted section `18` as a match for
  `8`, and accepted any document whose Act name shared a word, including "Act", with the
  expected Act. Matching now requires the same Act and the same section number.
- **transformers 5 compatibility.** The first training script relied on arguments that
  transformers 5 removed (`Trainer(tokenizer=)`, `save_safetensors`).

## Limitations

- The training data is LLM-generated and checked by an LLM verifier. Only the grounding set was
  reviewed by a person, and that was one reviewer.
- The released adapter predates the fixes above. Retraining with the current pipeline is the
  natural next step.
- The 8 Registration Act grounding items have no reference answer. They are used only for
  retrieval evaluation.
- Coverage is 12 statutes. Case law, amendments after the source PDFs and state amendments are
  not modelled.

## Models

LoRA adapters are published on the Hugging Face Hub (ids in `configs/models/*.yaml`), for
example [`IshatShivhare/llama3-8b-ins-lora-legalai`](https://huggingface.co/IshatShivhare/llama3-8b-ins-lora-legalai).

## License

Code: [MIT](LICENSE). The statutes are public legislation of the Government of India
(see [India Code](https://www.indiacode.nic.in/)).
