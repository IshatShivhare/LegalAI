"""Score a predictions file against the test set (``legalai evaluate generation``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from legalai.dataset.split import normalize_text
from legalai.evaluation.matching import first_relevant_rank
from legalai.evaluation.metrics import citation_scores, mean, rouge_l, token_f1, tokenize
from legalai.io import read_json, read_jsonl, write_json

ITEM_METRICS = (
    "rouge_l",
    "token_f1",
    "citation_recall",
    "citation_precision",
    "cites_gold_section",
    "cites_any_section",
)


def _gold_index(
    test_rows: list[dict[str, Any]], grounding: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    index = {normalize_text(g.get("question")): g for g in grounding}
    for row in test_rows:  # test rows carry id/act/sections_cited and win over grounding
        index[normalize_text(row.get("question"))] = {
            **index.get(normalize_text(row.get("question")), {}),
            **row,
        }
    return index


def evaluate_predictions(
    predictions_file: Path, test_file: Path | None = None, grounding_file: Path | None = None
) -> dict[str, Any]:
    predictions = read_jsonl(predictions_file)
    test_rows = read_jsonl(test_file, default=[]) if test_file else []
    grounding = read_json(grounding_file, default=[]) if grounding_file else []
    gold_by_question = _gold_index(test_rows, grounding)

    items = []
    for prediction in predictions:
        gold = gold_by_question.get(normalize_text(prediction.get("question")), {})
        reference = prediction.get("ground_truth_answer") or gold.get("answer", "")
        answer = prediction.get("generated_answer", "")
        sections = gold.get("sections_cited") or []
        item = {
            "id": prediction.get("id") or gold.get("id"),
            "rouge_l": rouge_l(answer, reference),
            "token_f1": token_f1(answer, reference),
            "answer_words": len(tokenize(answer)),
            "has_gold_sections": bool(sections),
            **citation_scores(answer, sections),
        }
        context = prediction.get("context_used") or []
        if context and sections:
            rank = first_relevant_rank(context, gold.get("act"), sections)
            item["context_rank"] = rank
        items.append(item)

    with_gold = [i for i in items if i["has_gold_sections"]]
    with_context = [i for i in items if "context_rank" in i]
    summary: dict[str, Any] = {
        "predictions": Path(predictions_file).as_posix(),
        "n": len(items),
        "n_with_gold_sections": len(with_gold),
        "rouge_l": mean(i["rouge_l"] for i in items),
        "token_f1": mean(i["token_f1"] for i in items),
        "avg_answer_words": mean(i["answer_words"] for i in items),
    }
    for key in ("citation_recall", "citation_precision", "cites_gold_section", "cites_any_section"):
        summary[key] = mean(i[key] for i in with_gold)
    if with_context:
        k = max(len(p.get("context_used") or []) for p in predictions)
        summary[f"context_hit@{k}"] = mean(1.0 if i["context_rank"] else 0.0 for i in with_context)
        summary[f"context_mrr@{k}"] = mean(
            1.0 / i["context_rank"] if i["context_rank"] else 0.0 for i in with_context
        )
    return {"summary": summary, "items": items}


def write_report(report: dict[str, Any], output: Path) -> Path:
    return write_json(output, report)
