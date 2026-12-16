"""Build the held-out test set from the expert review of the grounding questions.

The grounding questions were sent to a practising lawyer through a review form with one
column per item ("Q<n>: <question>\\nProposed Answer: <answer>\\n...") holding the verdict
("Yes" / "No" / "Not Sure"). Approved items form ``data/sft/test.jsonl``; their cited
sections come from ``data/dataset/grounding.json``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from legalai.dataset.split import normalize_text
from legalai.io import read_json, read_jsonl, write_jsonl

_ITEM_RE = re.compile(
    r"^Q\d+:\s*(?P<question>.*?)\s*Proposed Answer:\s*(?P<answer>.*?)\s*(?:\nSections Cited:|\nExact Sections:|$)",
    re.IGNORECASE | re.DOTALL,
)


def _respondents(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        if data and all(isinstance(v, dict) for v in data.values()):  # {timestamp: response}
            return list(data.values())
        return [data]
    return []


def parse_review(data: Any) -> list[dict[str, str]]:
    """Every reviewed item as {question, answer, verdict}."""
    items = []
    for respondent in _respondents(data):
        for key, verdict in respondent.items():
            if not isinstance(key, str) or not isinstance(verdict, str):
                continue
            match = _ITEM_RE.match(key)
            if not match:
                continue
            question = match.group("question").replace("\n", " ").strip(' "')
            answer = match.group("answer").replace("\n", " ").strip(' "')
            if question and answer:
                items.append({"question": question, "answer": answer, "verdict": verdict.strip()})
    return items


def attach_grounding(
    rows: list[dict[str, Any]], grounding: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Add id, act and cited sections from the grounding set (matched on the question text)."""
    by_question = {normalize_text(g.get("question")): g for g in grounding}
    enriched = []
    for row in rows:
        source = by_question.get(normalize_text(row.get("question")), {})
        record = {key: source[key] for key in ("id", "act", "sections_cited") if key in source}
        record.update(question=row["question"], answer=row["answer"])
        enriched.append(record)
    return enriched


def build_testset(
    review_files: list[Path], grounding_file: Path, output: Path, accept: tuple[str, ...] = ("yes",)
) -> dict[str, int]:
    reviewed = [item for path in review_files for item in parse_review(read_json(path))]
    approved = [item for item in reviewed if item["verdict"].lower() in accept]
    rows = attach_grounding(approved, read_json(grounding_file, default=[]))
    write_jsonl(output, rows)
    return {
        "reviewed": len(reviewed),
        "approved": len(approved),
        "with_citations": sum(1 for r in rows if r.get("sections_cited")),
    }


def enrich_existing(test_file: Path, grounding_file: Path) -> int:
    """Attach grounding metadata to an existing test file in place; returns matched rows."""
    rows = attach_grounding(read_jsonl(test_file), read_json(grounding_file))
    write_jsonl(test_file, rows)
    return sum(1 for r in rows if "sections_cited" in r)
