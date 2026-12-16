"""Convert assembled datasets into chat SFT records with retrieved context, then split.

Each record: {"question", "context": [{"section_id", "act", "text"}], "answer", "file_type",
["thinking_process"]}. The split groups records by answer, so a question and its paraphrases
never end up on both sides (which would leak validation answers into training).
"""

from __future__ import annotations

import logging
import random
from typing import Any

from legalai.config import Settings
from legalai.dataset.split import group_split, normalize_text, overlap
from legalai.io import read_json, read_jsonl, write_jsonl
from legalai.training.prompts import context_entries

logger = logging.getLogger(__name__)


def load_examples(settings: Settings) -> list[tuple[str, dict[str, Any]]]:
    """(type, example) pairs for every training type, after paraphrase sampling."""
    cfg = settings.section("sft")
    rng = random.Random(int(cfg.get("seed", 42)))
    sample_size = cfg.get("paraphrased_sample_size")
    examples = []
    for kind in cfg.get("train_types", []):
        path = settings.paths.dataset / f"{kind}.json"
        rows = read_json(path, default=None)
        if rows is None:
            logger.warning("[sft] %s missing; run `legalai dataset build` first", path)
            continue
        if kind == "paraphrased" and sample_size and len(rows) > int(sample_size):
            rows = rng.sample(rows, int(sample_size))
        examples.extend((kind, row) for row in rows if row.get("question") and row.get("answer"))
    return examples


def heldout_questions(settings: Settings) -> set[str]:
    """Questions that must never be trained on: held-out types and the test set."""
    cfg = settings.section("sft")
    questions = set()
    for kind in cfg.get("heldout_types", []):
        for row in read_json(settings.paths.dataset / f"{kind}.json", default=[]):
            questions.add(normalize_text(row.get("question")))
    for row in read_jsonl(settings.paths.sft / "test.jsonl", default=[]):
        questions.add(normalize_text(row.get("question")))
    return questions


def to_record(
    kind: str,
    example: dict[str, Any],
    hits: list[dict[str, Any]] | None,
    context_chars: int | None,
    reasoning_types: set[str],
) -> dict[str, Any]:
    record = {
        "question": example["question"],
        "context": context_entries(hits, context_chars),
        "answer": example["answer"],
        "file_type": kind,
    }
    if kind in reasoning_types and example.get("thinking_process"):
        record["thinking_process"] = example["thinking_process"]
    return record


def build_sft(settings: Settings, retriever=None) -> dict[str, Any]:
    """Write data/sft/train.jsonl and val.jsonl; returns split statistics."""
    cfg = settings.section("sft")
    retrieval_cfg = settings.section("retrieval")
    excluded = heldout_questions(settings)
    candidates = load_examples(settings)
    examples = [(k, e) for k, e in candidates if normalize_text(e["question"]) not in excluded]

    hits_per_example: list[list[dict[str, Any]] | None] = [None] * len(examples)
    if cfg.get("retrieve_context", True):
        if retriever is None:
            from legalai.retrieval.vector_store import VectorStore

            retriever = VectorStore.from_settings(settings)
        top_k = int(retrieval_cfg.get("top_k", 3))
        hits_per_example = retriever.query_batch(
            [e["question"] for _, e in examples], n_results=top_k
        )

    reasoning = set(cfg.get("reasoning_types", []))
    context_chars = cfg.get("context_chars")
    records = [
        to_record(kind, example, hits, context_chars, reasoning)
        for (kind, example), hits in zip(examples, hits_per_example)
    ]
    train, val = group_split(
        records,
        lambda r: normalize_text(r["answer"]),
        val_ratio=float(cfg.get("val_ratio", 0.1)),
        seed=int(cfg.get("seed", 42)),
    )
    write_jsonl(settings.paths.sft / "train.jsonl", train)
    write_jsonl(settings.paths.sft / "val.jsonl", val)
    stats = {
        "train": len(train),
        "val": len(val),
        "excluded_heldout": len(candidates) - len(examples),
        "val_answers_seen_in_train": overlap(train, val, "answer"),
    }
    logger.info("[sft] %s", stats)
    return stats
