"""Stage 3 - verify (and minimally correct) generated answers against retrieved statute text."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from legalai.datagen.common import STAGE_DIRS, Throttle
from legalai.io import read_jsonl, write_jsonl
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

VERIFY_PROMPT = (
    "You are a legal verification agent. Your task is to verify whether the provided answer is "
    "accurate according to the provided legal context.\n"
    "Instructions:\n"
    "- Use ONLY the provided legal context. Do NOT hallucinate or add external knowledge.\n"
    "- If the answer is incorrect, return a corrected version using the context with minimum tweaking.\n"
    "- If the answer is already correct, return it as-is.\n"
    '- If the context does NOT support or justify the answer, set "verifiable" to false.\n'
    "- Do NOT add phrases like 'according to the context' in the answer. Only return the corrected answer.\n\n"
    'Return ONLY a JSON array of objects: [{"question_index": 0, "is_valid": true/false, '
    '"verifiable": true/false, "corrected_answer": "..."}].\n\n'
    "Q&A Pairs to verify:\n"
)


def make_batches(
    items: list[dict[str, Any]], max_chars: int, max_items: int
) -> list[list[dict[str, Any]]]:
    """Greedy batching by prompt size and item count; an item is never split."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = len(VERIFY_PROMPT)
    for item in items:
        item_size = len(item["question"]) + len(item["answer"]) + len(item["context"]) + 40
        if current and (size + item_size > max_chars or len(current) >= max_items):
            batches.append(current)
            current, size = [], len(VERIFY_PROMPT)
        current.append(item)
        size += item_size
    if current:
        batches.append(current)
    return batches


def apply_verdicts(batch: list[dict[str, Any]], verdicts: list[Any]) -> list[dict[str, Any]]:
    """Merge the model's verdicts back into the batch (by ``question_index``)."""
    verified = []
    for verdict in verdicts:
        if not isinstance(verdict, dict):
            continue
        index = verdict.get("question_index")
        if not isinstance(index, int) or not 0 <= index < len(batch):
            continue
        original = batch[index]
        answer = original["answer"]
        if verdict.get("is_valid") is False and isinstance(verdict.get("corrected_answer"), str):
            answer = verdict["corrected_answer"]
        if answer and len(answer.strip()) > 10:
            verified.append(
                {
                    "question": original["question"],
                    "answer": answer.strip(),
                    "verifiable": verdict.get("verifiable"),
                }
            )
    return verified


class Verifier:
    stage = STAGE_DIRS["verify"]

    def __init__(
        self, llm: LLMClient, retriever, paths, config: dict[str, Any], request_delay: float = 1.0
    ):
        self.llm = llm
        self.retriever = retriever
        self.paths = paths
        self.max_chars = int(config.get("max_batch_chars", 250000))
        self.max_items = int(config.get("max_items_per_batch", 10))
        self.context_sections = int(config.get("context_sections", 3))
        self.temperature = float(config.get("temperature", 0.1))
        self.throttle = Throttle(request_delay)

    def output_path(self, act: str) -> Path:
        return self.paths.processed_file(self.stage, act, "jsonl")

    def run(self, act: str, force: bool = False) -> list[dict[str, Any]]:
        out = self.output_path(act)
        if out.exists() and not force:
            logger.info("[verify] %s: using existing %s", act, out)
            return read_jsonl(out)
        source = self.paths.processed_file(STAGE_DIRS["qna"], act, "jsonl")
        pairs = read_jsonl(source, default=[])
        if not pairs:
            logger.warning("[verify] %s: no Q&A pairs at %s; run the qna stage first", act, source)
            return []
        items = self._with_context(pairs)
        batches = make_batches(items, self.max_chars, self.max_items)
        logger.info("[verify] %s: %d pairs in %d batches", act, len(items), len(batches))
        verified: list[dict[str, Any]] = []
        for number, batch in enumerate(batches, 1):
            verified.extend(self._verify(batch, act, number))
        if verified:
            write_jsonl(out, verified)
        return verified

    def _with_context(self, pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        questions = [str(p["question"]).split("Question:")[-1].strip() for p in pairs]
        queries = [f"{q} {p['answer']}" for q, p in zip(questions, pairs)]
        hits_per_query: list[list[dict[str, Any]]] = [[] for _ in pairs]
        if self.retriever is not None:
            try:
                hits_per_query = self.retriever.query_batch(
                    queries, n_results=self.context_sections, include_schedules=True
                )
            except Exception as exc:
                logger.warning(
                    "[verify] context retrieval failed, verifying without context: %s", exc
                )
        items = []
        for question, pair, hits in zip(questions, pairs, hits_per_query):
            context = []
            for hit in hits:
                for schedule in hit.get("related_schedules") or []:
                    context.append(
                        f"Schedule - {schedule.get('title', 'N/A')}: {schedule.get('text', '')[:500]}..."
                    )
                context.append(str(hit.get("text", ""))[:1000])
            items.append(
                {"question": question, "answer": str(pair["answer"]), "context": "\n".join(context)}
            )
        return items

    def _verify(self, batch: list[dict[str, Any]], act: str, number: int) -> list[dict[str, Any]]:
        self.throttle.wait()
        prompt = VERIFY_PROMPT + "".join(
            f"=== Q&A {i} ===\nQuestion: {item['question']}\nAnswer: {item['answer']}\n"
            f"Legal Context: {item['context']}\n\n"
            for i, item in enumerate(batch)
        )
        try:
            verdicts = parse_json(
                self.llm.generate(prompt, temperature=self.temperature), expect=list
            )
            return apply_verdicts(batch, verdicts)
        except (LLMError, ValueError) as exc:
            # Keep the unverified pairs (flagged verifiable=None) rather than losing the batch.
            logger.warning("[verify] %s batch %d unverified: %s", act, number, exc)
            return [
                {"question": i["question"], "answer": i["answer"], "verifiable": None}
                for i in batch
            ]
