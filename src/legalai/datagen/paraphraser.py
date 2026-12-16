"""Stage 4 - paraphrase verified questions (same answer) and drop near-duplicate paraphrases."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from legalai.datagen.common import STAGE_DIRS, Throttle
from legalai.io import read_jsonl, write_jsonl
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

PARAPHRASE_PROMPT = """You are a specialized AI assistant for generating high-quality, structured JSON data. Your sole task is to create paraphrases for a list of questions.

**TASK:**
For each question in the provided list, generate exactly {n} distinct paraphrases.

**RULES:**
1.  **Maintain Meaning:** Each paraphrase must have the exact same meaning as the original question and expect the identical answer.
2.  **Vary Structure:** Use different vocabulary and sentence structures for each paraphrase.
3.  **JSON Output ONLY:** Your entire response must be a single, valid JSON array.
4.  **NO EXTRA TEXT:** Do not include explanations, apologies, or any text before the opening bracket `[` or after the closing bracket `]`.

**FORMATTING:**
The output must be a JSON array, where each element is another array containing the {n} paraphrased strings for the corresponding input question.

**Required Output Format:**
[["paraphrase1_q1", "paraphrase2_q1", "paraphrase3_q1"], ["paraphrase1_q2", "paraphrase2_q2", "paraphrase3_q2"]]

**Input Questions:**
{questions}"""


def strip_question_prefix(text: str) -> str:
    return text.split("Question:", 1)[-1].strip() if "Question:" in text else text.strip()


def greedy_dedupe(embeddings: np.ndarray, threshold: float) -> list[int]:
    """Indices to keep: an item is dropped if its cosine similarity to an already kept item
    is >= ``threshold`` (order-preserving, first occurrence wins)."""
    if len(embeddings) == 0:
        return []
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.clip(norms, 1e-12, None)
    kept: list[int] = []
    for index in range(len(unit)):
        if kept and float(np.max(unit[kept] @ unit[index])) >= threshold:
            continue
        kept.append(index)
    return kept


def parse_paraphrases(payload: Any, expected: int) -> list[list[str]] | None:
    if not isinstance(payload, list) or len(payload) != expected:
        return None
    return [
        [p.strip() for p in group if isinstance(p, str) and len(p.strip()) > 10]
        if isinstance(group, list)
        else []
        for group in payload
    ]


class Paraphraser:
    stage = STAGE_DIRS["paraphrase"]

    def __init__(
        self,
        llm: LLMClient,
        paths,
        config: dict[str, Any],
        request_delay: float = 1.0,
        embedder=None,
    ):
        self.llm = llm
        self.paths = paths
        self.per_question = int(config.get("paraphrases_per_question", 3))
        self.batch_size = int(config.get("max_questions_per_batch", 12))
        self.max_output_tokens = int(config.get("max_output_tokens", 7500))
        self.threshold = float(config.get("similarity_threshold", 0.9))
        self.embedding_model = config.get("embedding_model", "all-MiniLM-L6-v2")
        self.temperature = float(config.get("temperature", 0.5))
        self.throttle = Throttle(request_delay)
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model)
        return self._embedder

    def output_path(self, act: str) -> Path:
        return self.paths.processed_file(self.stage, act, "jsonl")

    def run(self, act: str, force: bool = False) -> list[dict[str, str]]:
        out = self.output_path(act)
        if out.exists() and not force:
            logger.info("[paraphrase] %s: using existing %s", act, out)
            return read_jsonl(out)
        source = self.paths.processed_file(STAGE_DIRS["verify"], act, "jsonl")
        verified = [
            r for r in read_jsonl(source, default=[]) if r.get("question") and r.get("answer")
        ]
        if not verified:
            logger.warning(
                "[paraphrase] %s: nothing at %s; run the verify stage first", act, source
            )
            return []
        pairs: list[dict[str, str]] = []
        for start in range(0, len(verified), self.batch_size):
            batch = verified[start : start + self.batch_size]
            for record, paraphrases in zip(batch, self._paraphrase(batch, act)):
                pairs.extend({"question": p, "answer": record["answer"]} for p in paraphrases)
        pairs = self._dedupe(pairs)
        if pairs:
            write_jsonl(out, pairs)
        logger.info("[paraphrase] %s: %d paraphrased pairs", act, len(pairs))
        return pairs

    def _paraphrase(self, batch: list[dict[str, Any]], act: str) -> list[list[str]]:
        self.throttle.wait()
        questions = "".join(
            f"{i}. {strip_question_prefix(r['question'])}\n" for i, r in enumerate(batch, 1)
        )
        prompt = PARAPHRASE_PROMPT.format(n=self.per_question, questions=questions)
        try:
            payload = parse_json(
                self.llm.generate(
                    prompt, temperature=self.temperature, max_output_tokens=self.max_output_tokens
                ),
                expect=list,
            )
        except (LLMError, ValueError) as exc:
            logger.warning("[paraphrase] %s batch skipped: %s", act, exc)
            return [[] for _ in batch]
        parsed = parse_paraphrases(payload, len(batch))
        if parsed is None:
            logger.warning("[paraphrase] %s: response did not match batch size; batch skipped", act)
            return [[] for _ in batch]
        return parsed

    def _dedupe(self, pairs: list[dict[str, str]]) -> list[dict[str, str]]:
        if len(pairs) < 2:
            return pairs
        embeddings = np.asarray(
            self.embedder.encode([p["question"] for p in pairs], convert_to_numpy=True)
        )
        return [pairs[i] for i in greedy_dedupe(embeddings, self.threshold)]
