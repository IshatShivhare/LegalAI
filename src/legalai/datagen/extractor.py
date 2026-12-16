"""Stage 1 - extract structured sections and schedules from a statute PDF with an LLM.

The PDF text is cut into overlapping windows so a section split across a window boundary
appears whole in at least one window; the per-window results are then merged.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from legalai.datagen.common import STAGE_DIRS, Throttle
from legalai.io import read_json, write_json
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("act", "section_id", "title", "text")
_SECTION_START = re.compile(r"\n\s*\d+[A-Z]?\.\s+")
_SCHEDULE_START = re.compile(r"\n\s*(?:Schedule|SCHEDULE)\s*[IVX\dA-Z]+[:.\s]+")

EXTRACTION_PROMPT = """You are an expert legal document extractor. Extract ALL legal sections from this document chunk, including partial sections and schedules.

Act Name: {act}
Chunk Number: {chunk_no}

INSTRUCTIONS:
1. Find sections starting with numbers + dot (e.g., "1.", "2.", "15A.")
2. Find schedules having "Schedule" or "SCHEDULE" in the heading (e.g., "THE SCHEDULE", "THE FIRST SCHEDULE", "THE SECOND SCHEDULE")
3. Extract BOTH complete AND partial sections/schedules
4. For partial sections/schedules, extract what you can see
5. Mark each section/schedule as complete or partial
6. Preserve exact text content
7. If there are any state amendments, do not add the whole amendment. Just mention the state names where the amendments are.

Return valid JSON:
{{
  "sections": [
    {{
      "act": "{act}",
      "section_id": "section number",
      "title": "section title/heading",
      "text": "section text (complete or partial; do not include the section number). Add names of state where there are amendments.",
      "metadata": "any additional information like illustrations, explanations, state-amendments, OR 'Schedule I referred' if a schedule is mentioned.",
      "is_complete": true/false,
      "is_partial_start": true/false,
      "is_partial_end": true/false
    }}
  ]
}}

RULES:
- For regular sections: Use section numbers like "1", "2A", "15" in section_id
- For schedules: Use full schedule names like "Schedule I", "First Schedule" in section_id
- For schedules: Add "schedule" in the metadata field to identify them
- Mark "is_complete": false for any section/schedule that appears cut off
- Mark "is_partial_start": true if section/schedule starts mid-way through
- Mark "is_partial_end": true if section/schedule ends abruptly
- Use empty string "" for missing fields
- Extract exact text, don't summarize
- Add metadata if there are any illustrations, state-amendments, explanations, exceptions.
- Do not add any special characters in the text and return a proper JSON format.
- Strictly do not add the footnotes or the prefix numbers related to them and ignore them.
Document chunk:
{chunk}"""


# --------------------------------------------------------------------------- pure helpers
def create_overlapping_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split ``text`` into windows of <= ``max_chars`` that overlap by ~``overlap`` characters.

    Windows preferably end just before the start of a section or schedule heading found in the
    last 40% of the window (else at a newline in the last 20%).
    """
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            boundaries = [m.start() for m in _SECTION_START.finditer(window)]
            boundaries += [m.start() for m in _SCHEDULE_START.finditer(window)]
            if boundaries and max(boundaries) > max_chars * 0.6:
                end = start + max(boundaries)
            elif not boundaries:
                newline = window.rfind("\n")
                if newline > max_chars * 0.8:
                    end = start + newline
        chunks.append(text[start:end])
        if end >= len(text):
            break
        next_start = end - overlap
        start = next_start if next_start > start else end  # always make progress
    return chunks


def is_valid_section(section: Any) -> bool:
    if not isinstance(section, dict):
        return False
    if any(not isinstance(section.get(field), str) for field in REQUIRED_FIELDS):
        return False
    return bool(section["section_id"].strip() and section["text"].strip())


def section_sort_key(section_id: str) -> tuple[float, str]:
    """Numeric-aware sort key: 2 < 2A < 3 < 10; non-numeric ids sort last."""
    match = re.match(r"\s*(\d+)\s*([A-Za-z]*)", str(section_id))
    if not match:
        return (float("inf"), str(section_id))
    return (float(match.group(1)), match.group(2).upper())


def _merge_partials(versions: list[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(versions[0])
    seen: set[str] = set()
    sentences: list[str] = []
    for version in versions:
        for sentence in re.split(r"(?<=[.!?])\s+", str(version.get("text", "")).strip()):
            sentence = sentence.strip()
            if sentence and sentence not in seen:
                seen.add(sentence)
                sentences.append(sentence)
    merged["text"] = " ".join(sentences)
    merged.update(is_complete=True, is_partial_start=False, is_partial_end=False)
    original = str(merged.get("metadata", ""))
    note = f"Merged from {len(versions)} partial sections"
    merged["metadata"] = f"{original} ({note})" if "schedule" in original.lower() else note
    return merged


def merge_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the per-window extractions: one entry per section id, regular sections in numeric
    order followed by schedules."""
    by_id: dict[str, list[dict[str, Any]]] = {}
    for section in sections:
        by_id.setdefault(section["section_id"].strip(), []).append(section)

    merged: list[dict[str, Any]] = []
    for versions in by_id.values():
        versions.sort(key=lambda s: s.get("chunk_number", 0))
        complete = [v for v in versions if v.get("is_complete", True)]
        best = dict(complete[0]) if complete else _merge_partials(versions)
        best.pop("chunk_number", None)
        merged.append(best)

    def is_sched(s: dict[str, Any]) -> bool:
        return "schedule" in str(s.get("metadata", "")).lower()

    regular = sorted(
        (s for s in merged if not is_sched(s)), key=lambda s: section_sort_key(s["section_id"])
    )
    schedules = sorted((s for s in merged if is_sched(s)), key=lambda s: s["section_id"])
    return regular + schedules


def read_pdf_text(pdf_path: str | Path) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("PyMuPDF is not installed: pip install -e '.[datagen]'") from exc
    with fitz.open(str(pdf_path)) as doc:
        pages = [page.get_text() for page in doc]
    return "\n".join(page for page in pages if page.strip()).strip()


# --------------------------------------------------------------------------- stage
class Extractor:
    stage = STAGE_DIRS["extract"]

    def __init__(self, llm: LLMClient, paths, config: dict[str, Any], request_delay: float = 1.0):
        self.llm = llm
        self.paths = paths
        self.max_chars = int(config.get("max_chunk_chars", 15000))
        self.overlap = int(config.get("overlap_chars", 3000))
        self.temperature = float(config.get("temperature", 0.1))
        self.throttle = Throttle(request_delay)

    def output_path(self, act: str) -> Path:
        return self.paths.processed_file(self.stage, act)

    def run(self, pdf_path: str | Path, act: str, force: bool = False) -> list[dict[str, Any]]:
        out = self.output_path(act)
        if out.exists() and not force:
            logger.info("[extract] %s: using existing %s", act, out)
            return read_json(out).get("sections", [])

        text = read_pdf_text(pdf_path)
        if not text:
            logger.warning("[extract] %s: no text in %s (scanned PDF?)", act, pdf_path)
            return []
        chunks = create_overlapping_chunks(text, self.max_chars, self.overlap)
        logger.info("[extract] %s: %d characters -> %d windows", act, len(text), len(chunks))

        raw: list[dict[str, Any]] = []
        for number, chunk in enumerate(chunks, 1):
            raw.extend(self._extract_window(act, chunk, number))
        sections = merge_sections(raw)
        write_json(out, {"law_name": act, "total_sections": len(sections), "sections": sections})
        logger.info("[extract] %s: %d sections -> %s", act, len(sections), out)
        return sections

    def _extract_window(self, act: str, chunk: str, number: int) -> list[dict[str, Any]]:
        self.throttle.wait()
        prompt = EXTRACTION_PROMPT.format(act=act, chunk_no=number, chunk=chunk)
        try:
            payload = parse_json(
                self.llm.generate(prompt, temperature=self.temperature), expect=dict
            )
        except (LLMError, ValueError) as exc:
            logger.warning("[extract] %s window %d skipped: %s", act, number, exc)
            return []
        sections = [s for s in payload.get("sections", []) if is_valid_section(s)]
        for section in sections:
            section["act"] = act  # trust the file name over the model's spelling
            section.setdefault("is_complete", True)
            section.setdefault("is_partial_start", False)
            section.setdefault("is_partial_end", False)
            section["chunk_number"] = number
        return sections
