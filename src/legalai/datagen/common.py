"""Helpers shared by the data-generation stages."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from legalai.config import Paths
from legalai.io import read_json

# Sub-folder of data/processed written by each stage (kept stable for existing data).
STAGE_DIRS = {
    "extract": "extractor",
    "qna": "qna_generator",
    "verify": "verifier",
    "paraphrase": "paraphraser",
}

MIN_SECTION_TEXT = 20


def count_words(text: str | None) -> int:
    return len(text.split()) if text else 0


def section_word_count(section: dict[str, Any]) -> int:
    words = sum(count_words(str(section.get(key, ""))) for key in ("title", "text", "metadata"))
    for schedule in section.get("schedule") or []:
        words += count_words(schedule.get("title", "")) + count_words(schedule.get("text", ""))
    return words


def chunk_by_word_budget(
    sections: Iterable[dict[str, Any]], max_words: int
) -> list[list[dict[str, Any]]]:
    """Group consecutive sections into chunks of at most ``max_words`` (a section is never split;
    a single oversized section forms its own chunk)."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_words = 0
    for section in sections:
        words = section_word_count(section)
        if current and current_words + words > max_words:
            chunks.append(current)
            current, current_words = [], 0
        current.append(section)
        current_words += words
    if current:
        chunks.append(current)
    return chunks


def load_sections(
    paths: Paths, act: str, min_chars: int = MIN_SECTION_TEXT
) -> list[dict[str, Any]]:
    """Extracted sections of one act that have enough text to be useful."""
    data = read_json(paths.processed_file(STAGE_DIRS["extract"], act), default={})
    sections = data.get("sections", []) if isinstance(data, dict) else []
    return [s for s in sections if len(str(s.get("text", "")).strip()) >= min_chars]


def format_section(section: dict[str, Any], max_chars: int | None = None) -> str:
    text = str(section.get("text", ""))
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + " ..."
    header = f"Section {section.get('section_id', 'N/A')} - {section.get('title', '')}".strip(" -")
    meta = f"\nNotes: {section['metadata']}" if section.get("metadata") else ""
    return f"[{section.get('act', '')}] {header}\n{text}{meta}"


class Throttle:
    """Keeps a minimum delay between consecutive LLM requests of a stage."""

    def __init__(self, delay: float):
        self.delay = max(0.0, float(delay))
        self._last = 0.0

    def wait(self) -> None:
        remaining = self.delay - (time.monotonic() - self._last)
        if remaining > 0:
            time.sleep(remaining)
        self._last = time.monotonic()
