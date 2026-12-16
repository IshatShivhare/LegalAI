"""Assemble per-document stage outputs (data/processed) into one file per question type."""

from __future__ import annotations

import ast
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from legalai.config import Settings
from legalai.datagen.common import STAGE_DIRS
from legalai.datagen.paraphraser import strip_question_prefix
from legalai.io import read_json, read_jsonl, write_json

logger = logging.getLogger(__name__)

DATASET_TYPES = (
    "foundation",
    "paraphrased",
    "scenario-based",
    "multi-hop",
    "cross-acts",
    "out-of-context",
    "grounding",
)
_SOURCE_DIR = {"foundation": STAGE_DIRS["verify"], "paraphrased": STAGE_DIRS["paraphrase"]}
GROUNDING_FIELDS = (
    "id",
    "act",
    "question",
    "answer",
    "sections_cited",
    "exact_section_texts",
    "rationale",
    "confidence",
    "difficulty",
    "adjudication_needed",
    "notes",
)


def _records(directory: Path, excluded: set[str]) -> Iterable[tuple[str, dict[str, Any]]]:
    """(document name, record) for every record of every file in a stage directory."""
    for path in sorted(directory.glob("*.json*")):
        if path.stem in excluded:
            continue
        rows = read_jsonl(path) if path.suffix == ".jsonl" else read_json(path)
        if isinstance(rows, dict):  # e.g. {"sections": [...]}; not a record list
            continue
        for row in rows:
            if isinstance(row, dict):
                yield path.stem, row


def convert(kind: str, document: str, row: dict[str, Any]) -> dict[str, Any] | None:
    """Map one stage-output record to the dataset schema of ``kind`` (None = skip)."""
    question = row.get("question") or row.get("input")
    answer = row.get("answer") or row.get("final_answer") or row.get("output")
    if kind == "grounding":
        return _grounding_record(document, row) if question and row.get("sections_cited") else None
    if not question or not answer:
        return None
    question, answer = str(question).strip(), str(answer).strip()
    if kind in ("foundation", "paraphrased"):
        # The act name is appended so single-act questions stay unambiguous in a multi-act corpus.
        return {"question": f"{strip_question_prefix(question)} ({document})", "answer": answer}
    if kind in ("multi-hop", "cross-acts"):
        thinking = row.get("thinking_process")
        if not thinking:
            return None
        if isinstance(thinking, list):
            thinking = "\n".join(map(str, thinking))
        return {"question": question, "thinking_process": str(thinking), "answer": answer}
    return {"question": question, "answer": answer}


def _as_list(value: Any) -> list[str]:
    """Accept lists or stringified lists ("['7', '8']") as produced by some LLM outputs."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value) if value.strip().startswith("[") else [value]
        except (ValueError, SyntaxError):
            value = [value]
    return [str(v) for v in value] if isinstance(value, list | tuple) else []


def _grounding_record(document: str, row: dict[str, Any]) -> dict[str, Any]:
    """Grounding items keep their cited sections even without a reference answer: they still
    serve the retrieval evaluation (only answered, expert-approved items enter the test set)."""
    record = {key: row[key] for key in GROUNDING_FIELDS if key in row}
    record["question"] = str(row["question"]).strip()
    record["answer"] = str(row["answer"]).strip() if row.get("answer") else None
    record.setdefault("act", document)
    record["sections_cited"] = _as_list(row.get("sections_cited"))
    record["exact_section_texts"] = _as_list(row.get("exact_section_texts", []))
    return record


def dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, unique = set(), []
    for record in records:
        key = json.dumps(record, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique


def assemble(settings: Settings, kinds: Iterable[str] = DATASET_TYPES) -> dict[str, int]:
    """Write ``data/dataset/<type>.json`` for each requested type; returns record counts."""
    paths = settings.paths
    excluded = set(settings.excluded_documents)
    counts = {}
    for kind in kinds:
        if kind not in DATASET_TYPES:
            raise ValueError(f"Unknown dataset type {kind!r}; valid: {DATASET_TYPES}")
        source = paths.processed / _SOURCE_DIR.get(kind, kind)
        if not source.is_dir():
            logger.warning("[dataset] %s: no stage outputs in %s; skipped", kind, source)
            continue
        records = dedupe(
            [r for doc, row in _records(source, excluded) if (r := convert(kind, doc, row))]
        )
        write_json(paths.dataset / f"{kind}.json", records)
        counts[kind] = len(records)
        logger.info("[dataset] %s: %d records", kind, len(records))
    return counts
