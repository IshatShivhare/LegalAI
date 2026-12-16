"""LLM-as-judge scoring of generated answers (``legalai evaluate judge``).

The judge sees the question, the expert-approved reference answer and the generated answer,
and scores correctness and completeness (1-5) and whether the answer contains legal claims
that contradict the reference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from legalai.evaluation.metrics import mean
from legalai.io import read_jsonl
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are a strict examiner in {domain}. Compare a candidate answer with the reference answer approved by a practising lawyer.

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{candidate}

Score the candidate:
- "correctness" (1-5): is the legal conclusion the same as the reference? 5 = same conclusion and rule, 1 = wrong.
- "completeness" (1-5): does it cover the conditions, exceptions and provisions that the reference relies on?
- "contradiction": true if the candidate states anything that contradicts the reference.
- "explanation": one sentence.
Return ONLY a JSON object with exactly these keys."""


def _clamp(value: Any) -> int | None:
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return None


def judge_predictions(
    llm: LLMClient, predictions_file: Path, domain: str = "Indian law", limit: int | None = None
) -> dict[str, Any]:
    rows = read_jsonl(predictions_file)
    rows = rows[:limit] if limit else rows
    items = []
    for row in rows:
        prompt = JUDGE_PROMPT.format(
            domain=domain,
            question=row["question"],
            reference=row.get("ground_truth_answer", ""),
            candidate=row.get("generated_answer", ""),
        )
        try:
            verdict = parse_json(llm.generate(prompt, temperature=0.0), expect=dict)
        except (LLMError, ValueError) as exc:
            logger.warning("Judge failed for %s: %s", row.get("id") or row["question"][:60], exc)
            continue
        items.append(
            {
                "id": row.get("id"),
                "correctness": _clamp(verdict.get("correctness")),
                "completeness": _clamp(verdict.get("completeness")),
                "contradiction": bool(verdict.get("contradiction")),
                "explanation": str(verdict.get("explanation", "")),
            }
        )
    scored = [i for i in items if i["correctness"] is not None]
    summary = {
        "predictions": Path(predictions_file).as_posix(),
        "judged": len(scored),
        "failed": len(rows) - len(scored),
        "correctness": mean(i["correctness"] for i in scored),
        "completeness": mean(i["completeness"] or 0 for i in scored),
        "contradiction_rate": mean(float(i["contradiction"]) for i in scored),
        "correct_rate": mean(float(i["correctness"] >= 4) for i in scored),
    }
    return {"summary": summary, "items": items}
