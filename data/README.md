# Data card

## Sources

The corpus is 12 Indian statutes, one PDF per Act in [`raw/`](raw/). They are the bare-act texts
published by the Government of India ([India Code](https://www.indiacode.nic.in/)).

| Act | Sections extracted | Foundation Q&A | Scenario | Multi-hop | Grounding |
|---|---:|---:|---:|---:|---:|
| Arbitration and Conciliation Act, 1996 | 108 | 379 | 50 | 56 | 8 |
| Consumer Protection Act, 2019 | 108 | 388 | 50 | 62 | 8 |
| IT Act, 2000 | 109 | 245 | 49 | 66 | 8 |
| Indian Contract Act, 1872 | 192 | 354 | 49 | 55 | 8 |
| Indian Evidence Act, 1872 | 184 | 463 | 74 | 81 | 8 |
| Indian Partnership Act, 1932 | 73 | 204 | 74 | 52 | 8 |
| Registration Act, 1908 | 90 | 167 | 74 | 48 | 8 |
| Sales of Goods Act, 1930 | 66 | 148 | 49 | 54 | 8 |
| Specific Relief Act, 1963 | 46 | 126 | 49 | 54 | 8 |
| The Indian Stamp Act, 1899 | 89 | 165 | 50 | 49 | 8 |
| The Industrial Disputes Act, 1947 | 81 | 335 | 49 | 63 | 8 |
| Transfer of Property Act, 1882 | 135 | 301 | 73 | 60 | 8 |
| **Total** | **1,281** | **3,275** | **690** | **700** | **96** |

Corpus-level types: **cross-acts** (126 items in 6 themes, such as *Core Property Transaction*:
Transfer of Property + Registration + Specific Relief + Contract) and **out-of-context** (621
items in 12 topics, such as criminal, tax and constitutional law, foreign law, factual analysis,
nonsense questions and unethical requests).

## Layout

| Folder | Content | Produced by |
|---|---|---|
| `raw/` | statute PDFs | source |
| `processed/extractor/<Act>.json` | `{"law_name", "sections": [{act, section_id, title, text, metadata, is_complete, ...}]}` | `legalai generate --stages extract` |
| `processed/qna_generator/<Act>.jsonl` | `{question, answer}` | `--stages qna` |
| `processed/verifier/<Act>.jsonl` | `{question, answer, verifiable}` | `--stages verify` |
| `processed/paraphraser/<Act>.jsonl` | paraphrased question with the original answer | `--stages paraphrase` |
| `processed/{scenario-based,multi-hop,grounding}/<Act>.json` | typed items, see below | `--stages <type>` |
| `processed/{cross-acts,out-of-context}/<theme or topic>.json` | typed items | `--stages <type>` |
| `dataset/<type>.json` | one file per question type | `legalai dataset build` |
| `sft/{train,val}.jsonl` | chat-format records with retrieved context | `legalai dataset sft` |
| `sft/test.jsonl` | expert-approved grounding questions | `legalai dataset testset` |
| `vector_db/` | Chroma index (generated, not versioned) | `legalai index build` |

### Schemas (`dataset/`)

- `foundation`, `paraphrased`, `scenario-based`, `out-of-context`: `{question, answer}`. In
  foundation and paraphrased items the question ends with the Act name in parentheses.
- `multi-hop`, `cross-acts`: `{question, thinking_process, answer}`, where `thinking_process`
  is numbered steps ("Step 1: ...").
- `grounding`: `{id, act, question, answer, sections_cited, exact_section_texts, notes}`.

### SFT records (`sft/`)

```json
{"question": "...", "context": [{"section_id": "8", "act": "...", "text": "first 500 chars..."}],
 "answer": "...", "file_type": "multi-hop", "thinking_process": "Step 1: ..."}
```

Test rows carry `{id, act, sections_cited, question, answer}`.

| Split | Size | Composition |
|---|---:|---|
| train | 6,012 | foundation 2,925 · paraphrased 1,169 · multi-hop 634 · scenario 616 · out-of-context 556 · cross-acts 112 |
| val | 668 | same types, about 10% |
| test | 74 | grounding questions approved by the expert reviewer |

## Quality control

- **LLM verification.** Each generated answer was checked against retrieved statute text:
  3,227 confirmed, 15 flagged as not verifiable, and 33 unchecked because the verification
  call failed.
- **Paraphrase deduplication.** Paraphrases with cosine similarity of 0.9 or more to an earlier
  one are dropped.
- **Expert review.** All 96 grounding questions were reviewed by a practising lawyer
  (commercial litigation): 74 *Yes*, 21 *Not sure*, 1 *No*. Only the 74 approved items are
  used as the test set. The raw form responses contain the reviewer's personal details and
  are not published.
- **No test leakage.** No grounding or test question appears in train or validation. This is
  enforced by `legalai dataset sft` and checked in `tests/test_data_integrity.py`.

## Known issues in this release (v1)

The committed `dataset/` and `sft/` files are the exact data the released adapter was trained
on, so they are kept as they are. Rebuilding with the current code fixes the first four:

1. **Validation leakage.** `sft/val.jsonl` was split at random: 206 of 668 validation answers
   (31%) also occur in training through paraphrases, so validation loss is optimistic. The test
   set is not affected. `legalai dataset sft` now splits by answer group.
2. **Duplicated retrieval context.** The v1 index stored every section twice, so many
   `context` lists repeat a section.
3. **`paraphrased.json`** questions keep a `Question: ` prefix.
4. **Misspelled file names.** The qna/verifier/paraphraser files for the Arbitration Act are
   named `Arbitration and Concillation Act, 1996`, and that spelling appears in the Act suffix
   of those questions.
5. **Missing reference answers.** The 8 Registration Act grounding items (`REG1908_*`) have no
   reference answer. They are used only for retrieval evaluation.
6. **Duplicate question.** One training question appears twice.
