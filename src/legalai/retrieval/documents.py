"""Turn extracted statute sections into vector-store documents (pure functions, no I/O)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

MIN_SECTION_CHARS = 10
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def slugify(value: str, max_len: int = 60) -> str:
    return _SLUG_RE.sub("-", str(value).lower()).strip("-")[:max_len] or "x"


def make_doc_id(act: str, section_id: str, chunk: int | None = None) -> str:
    """Deterministic document id, so re-indexing replaces documents instead of duplicating them."""
    doc_id = f"{slugify(act)}__{slugify(section_id, 30)}"
    return f"{doc_id}__c{chunk}" if chunk else doc_id


def is_schedule(section: dict[str, Any]) -> bool:
    return "schedule" in str(section.get("metadata", "")).lower()


def split_text(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into pieces of at most ``max_chars``, preferring sentence boundaries."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    pieces, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            last_period = text.rfind(".", start, end)
            if last_period != -1 and last_period - start > max_chars // 2:
                end = last_period + 1
        pieces.append(text[start:end])
        start = end
    return pieces


def section_text(section: dict[str, Any]) -> str:
    """Section body plus any attached schedules (as produced by the extractor)."""
    text = str(section.get("text", "")).strip()
    schedules = section.get("schedule") or []
    if schedules:
        lines = [
            f"- {s.get('title', 'N/A')}: {str(s.get('text', ''))[:1000]}..." for s in schedules
        ]
        text += "\n\nSchedules:\n" + "\n".join(lines)
    return text


def sections_to_documents(sections: list[dict[str, Any]], max_chars: int) -> list[Document]:
    """Convert sections to documents; long sections become several chunks with shared metadata."""
    documents: list[Document] = []
    seen_sections: set[tuple[str, str]] = set()
    for section in sections:
        body = section_text(section)
        if len(body) < MIN_SECTION_CHARS or not str(section.get("section_id", "")).strip():
            continue
        act = str(section.get("act", "unknown"))
        section_id = str(section["section_id"]).strip()
        if (act, section_id) in seen_sections:  # duplicated section id within an act: keep first
            continue
        seen_sections.add((act, section_id))
        base_meta = {
            "act": act,
            "section_id": section_id,
            "title": str(section.get("title", "")),
            "metadata": str(section.get("metadata", "")),
            "is_schedule": is_schedule(section),
            "text_length": len(body),
        }
        chunks = split_text(body, max_chars) if len(body) > max_chars else [body]
        for index, chunk in enumerate(chunks, 1):
            doc_id = make_doc_id(act, section_id, index if len(chunks) > 1 else None)
            meta = dict(base_meta, chunk_number=index, total_chunks=len(chunks))
            documents.append(Document(doc_id, chunk, meta))
    return documents


def dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeated (act, section, chunk) hits, e.g. from an index built before ids were stable."""
    seen, unique = set(), []
    for hit in hits:
        key = (hit.get("act"), hit.get("section_id"), hit.get("chunk_number"), hit.get("text"))
        if key not in seen:
            seen.add(key)
            unique.append(hit)
    return unique
