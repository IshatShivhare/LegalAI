# Results

All runs use the 74 expert-approved test questions in [`data/sft/test.jsonl`](../data/sft/test.jsonl).

## Generation

| Run | Model | Adapter | RAG | Cites a correct section | Citation recall | ROUGE-L | Token F1 | Context Hit@3 |
|---|---|---|---|---:|---:|---:|---:|---:|
| [`llama`](generation/llama/) | Llama 3.1 8B Instruct | [v1 LoRA](https://huggingface.co/IshatShivhare/llama3-8b-ins-lora-legalai) | top 3, reranked | 70.3% | 63.7% | 0.311 | 0.431 | 47.3% |
| `llama-base` | Llama 3.1 8B Instruct | none | top 3, reranked | *pending* | | | | |
| `llama-norag` | Llama 3.1 8B Instruct | v1 LoRA | none | *pending* | | | | |
| `qwen`, `mistral` | Qwen2.5 7B / Mistral 7B | LoRA | top 3, reranked | *pending* | | | | |

Run details for `llama`:
- It was produced with the first pipeline version: sampling (temperature 0.3, top-p 0.9),
  full retrieved section text, and an index that stored every section twice.
- Current inference defaults are greedy decoding and context truncated to 500 characters, as
  in training.

Metric definitions:
- **Cites a correct section**: the share of answers that mention a gold section number, such as
  "Section 8(1)" for gold section 8.
- **Citation recall / precision**: computed over gold sections and over sections cited.
- **Context Hit@3**: the share of questions whose retrieved context contains a gold section of
  the gold Act, with strict matching.

To fill in the pending rows (GPU):

```bash
legalai infer --model llama --no-adapter          # results/generation/llama-base/
legalai infer --model llama --no-rag              # results/generation/llama-norag/
legalai infer --model qwen && legalai infer --model mistral
for run in results/generation/*/; do legalai evaluate generation "$run/predictions.jsonl"; done
legalai evaluate judge results/generation/llama/predictions.jsonl   # optional, uses Gemini
```

## Retrieval

[`retrieval/v1_reranking_comparison.json`](retrieval/v1_reranking_comparison.json) is the first
experiment, run on all 96 grounding questions with k = 5:

| | Hit@5 | MRR@5 | Latency |
|---|---:|---:|---:|
| Dense (all-MiniLM-L6-v2) | 0.740 | 0.537 | 26 ms |
| Dense + cross-encoder rerank (ms-marco-MiniLM-L-6-v2) | 0.740 | 0.610 (+13.7%) | 60 ms |

That experiment used a lenient matcher: section `18` counted as a hit for `8`, and any Act
whose name shared a word with the expected one was accepted. It also ran on the duplicated
index, so read it as indicative only. Re-run it with strict matching and a rebuilt index:

```bash
legalai index build --reset
legalai evaluate retrieval -k 5      # -> results/retrieval/reranking_comparison_k5.json
```
