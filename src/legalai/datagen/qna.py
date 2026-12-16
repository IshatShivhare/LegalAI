"""Stage 2 - generate question/answer pairs for every section, grounded with RAG neighbours."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from legalai.datagen.common import (
    STAGE_DIRS,
    Throttle,
    chunk_by_word_budget,
    count_words,
    load_sections,
    section_word_count,
)
from legalai.io import read_jsonl, write_jsonl
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

MAX_SECTION_WORDS = 2000
NEIGHBOUR_CHARS = 500

QNA_PROMPT = (
    "You are a legal expert creating training data. Based on the following {n} sections from "
    "'{act}' generate comprehensive question-answer pairs for each section "
    "that cover all important concepts, legal principles, practical applications, and edge cases "
    "across ALL sections provided.\n\n"
    "For each section, create multiple varied questions that could be asked by legal practitioners, "
    "students, or laypeople to cover the entire section thoroughly. Include:\n"
    "- Definitional questions about key terms and concepts\n"
    "- Practical application questions with realistic scenarios\n"
    "- Comparative questions between different sections\n"
    "- Edge case and exception questions\n"
    "- Cross-reference questions that connect multiple sections\n"
    "- Procedural questions about how provisions work in practice\n\n"
    "IMPORTANT: Return ONLY a valid JSON array with this exact structure:\n"
    '[{{"question": "specific question text", "answer": "comprehensive answer"}}, ...]\n\n'
    "Each answer should be detailed, accurate, and reference the specific section(s) it comes from.\n\n"
    "Context:\n{context}"
)


def clean_qna_pairs(items: list[Any]) -> list[dict[str, str]]:
    """Keep well-formed pairs with a non-trivial question and answer."""
    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question, answer = item.get("question"), item.get("answer")
        if isinstance(question, str) and isinstance(answer, str):
            question, answer = question.strip(), answer.strip()
            if len(question) >= 5 and len(answer) >= 15:
                pairs.append({"question": question, "answer": answer})
    return pairs


class QnAGenerator:
    stage = STAGE_DIRS["qna"]

    def __init__(
        self, llm: LLMClient, retriever, paths, config: dict[str, Any], request_delay: float = 1.0
    ):
        self.llm = llm
        self.retriever = retriever
        self.paths = paths
        self.max_words = int(config.get("max_words_per_chunk", 4000))
        self.related = int(config.get("related_sections", 2))
        self.temperature = float(config.get("temperature", 0.3))
        self.throttle = Throttle(request_delay)

    def output_path(self, act: str) -> Path:
        return self.paths.processed_file(self.stage, act, "jsonl")

    def run(self, act: str, force: bool = False) -> list[dict[str, str]]:
        out = self.output_path(act)
        if out.exists() and not force:
            logger.info("[qna] %s: using existing %s", act, out)
            return read_jsonl(out)
        sections = load_sections(self.paths, act)
        if not sections:
            logger.warning("[qna] %s: no extracted sections; run the extract stage first", act)
            return []
        chunks = chunk_by_word_budget(sections, self.max_words)
        logger.info("[qna] %s: %d sections in %d requests", act, len(sections), len(chunks))
        pairs: list[dict[str, str]] = []
        for number, chunk in enumerate(chunks, 1):
            generated = self._generate(act, chunk, number)
            logger.info("[qna] %s chunk %d/%d: %d pairs", act, number, len(chunks), len(generated))
            pairs.extend(generated)
        if pairs:
            write_jsonl(out, pairs)
        return pairs

    def _context(self, sections: list[dict[str, Any]]) -> str:
        parts = []
        for index, section in enumerate(sections, 1):
            lines = [
                f"\n--- SECTION {index} ---",
                f"Act: {section.get('act', '')}",
                f"Section ID: {section.get('section_id', 'N/A')}",
                f"Title: {section.get('title', '')}",
            ]
            if section.get("metadata"):
                lines.append(f"Metadata: {section['metadata']}")
            for schedule in section.get("schedule") or []:
                lines.append(
                    f"Schedule - {schedule.get('title', 'N/A')}: {str(schedule.get('text', ''))[:1000]}..."
                )
            text = str(section.get("text", ""))
            if count_words(text) > MAX_SECTION_WORDS:
                lines.append(f"Content (excerpt):\n{text[:4000]}\n...")
            else:
                lines.append(f"Content:\n{text}")
            lines.extend(self._neighbours(section))
            parts.append("\n".join(lines))
        return "\n".join(parts)

    def _neighbours(self, section: dict[str, Any]) -> list[str]:
        if self.retriever is None or self.related <= 0:
            return []
        query = f"{section.get('title', '')} {str(section.get('text', ''))[:500]}"
        try:
            hits = self.retriever.query(query, n_results=self.related, include_schedules=True)
        except Exception as exc:  # retrieval is an enrichment; never fail the stage on it
            logger.warning("[qna] neighbour retrieval failed: %s", exc)
            return []
        lines = []
        for hit in hits:
            for schedule in hit.get("related_schedules") or []:
                lines.append(
                    f"Related schedule - {schedule.get('title', 'N/A')}: {schedule.get('text', '')[:NEIGHBOUR_CHARS]}..."
                )
            if hit.get("section_id") != section.get("section_id"):
                meta = f"[Metadata: {hit['metadata']}] " if hit.get("metadata") else ""
                lines.append(
                    f"Related section - {hit.get('title', 'N/A')}: {meta}{hit.get('text', '')[:NEIGHBOUR_CHARS]}..."
                )
        return lines

    def _generate(
        self, act: str, sections: list[dict[str, Any]], number: int
    ) -> list[dict[str, str]]:
        self.throttle.wait()
        prompt = QNA_PROMPT.format(n=len(sections), act=act, context=self._context(sections))
        words = sum(section_word_count(s) for s in sections)
        try:
            items = parse_json(self.llm.generate(prompt, temperature=self.temperature), expect=list)
        except (LLMError, ValueError) as exc:
            logger.warning("[qna] %s chunk %d (%d words) skipped: %s", act, number, words, exc)
            return []
        return clean_qna_pairs(items)
