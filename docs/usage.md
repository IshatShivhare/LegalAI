# CLI reference

Every command is available as `legalai <command>` (after `pip install -e .`) or
`python -m legalai <command>`. Global options: `--config PATH` (default
`configs/pipeline.yaml`, or `$LEGALAI_CONFIG`) and `-v` for debug logging. Commands find the
project root by looking for `configs/pipeline.yaml` above the current directory, or use
`$LEGALAI_ROOT`.

## Data generation

```bash
legalai generate                                   # all PDFs in data/raw, all stages
legalai generate "data/raw/IT Act, 2000.pdf"       # one document
legalai generate --stages extract                  # extract (and index) only
legalai generate --stages qna verify paraphrase    # continue from extracted sections
legalai generate --stages cross-acts out-of-context
legalai generate --stages multi-hop --force        # regenerate existing outputs
legalai status                                     # stage outputs present per document
legalai status "Indian Contract Act, 1872"
```

Stages: `extract`, `qna`, `verify`, `paraphrase`, `scenario-based`, `multi-hop`,
`grounding` (per document), and `cross-acts`, `out-of-context` (corpus level). Each output
file is written atomically and reused on the next run, so an interrupted run resumes where it
stopped. Documents listed under `exclude_documents` in the config are skipped.

Requires `GEMINI_API_KEY` (optionally `GEMINI_API_KEY2`/`3`; the client switches keys when
one is rate-limited).

## Vector index

```bash
legalai index build --reset                        # rebuild from data/processed/extractor
legalai index build "IT Act, 2000"                 # re-index one Act (replaces its documents)
legalai index stats                                # documents per Act
legalai index query "time limit to refer a dispute to arbitration" -k 5
legalai index query "..." --no-rerank
```

## Datasets

```bash
legalai dataset build                              # data/processed -> data/dataset/<type>.json
legalai dataset build --types foundation grounding
legalai dataset sft                                # -> data/sft/train.jsonl, val.jsonl
legalai dataset sft --no-retrieval                 # without RAG context
legalai dataset testset --review form.json         # expert review export -> data/sft/test.jsonl
```

`dataset sft` reads the `sft` config section:
- `train_types`: the question types to train on.
- `paraphrased_sample_size`: how many paraphrased items to sample.
- `context_chars`: how much retrieved text to keep.
- `val_ratio` and `seed`: the split settings.

It excludes held-out and test questions, and groups the split by answer so paraphrases of one
question never straddle train and validation.

## Training and inference

```bash
legalai models                                     # available model configs
legalai train --model llama                        # pushes the adapter to hub_model_id
legalai train --model qwen --no-push --output-dir checkpoints/qwen-try
legalai train --model llama --max-steps 20 --no-push   # smoke test
legalai train --model llama --resume               # continue from the last checkpoint
legalai train --model path/to/custom.yaml

legalai infer --model llama                        # adapter + RAG -> results/generation/llama/
legalai infer --model llama --no-rag               # -> results/generation/llama-norag/
legalai infer --model llama --no-adapter           # base model -> results/generation/llama-base/
legalai infer --model llama --adapter checkpoints/llama-lora --limit 10
```

SLURM: `mkdir -p logs && sbatch scripts/slurm/run.sbatch train --model mistral`.

## Evaluation

```bash
legalai evaluate generation results/generation/llama/predictions.jsonl   # -> metrics.json
legalai evaluate retrieval -k 5                    # dense vs dense+rerank -> results/retrieval/
legalai evaluate judge results/generation/llama/predictions.jsonl --limit 20   # LLM judge
```
