"""Retrieval quality on the grounding set: Hit@k, MRR@k and section recall, with and
without cross-encoder reranking (``legalai evaluate retrieval``).

A retrieved document counts as relevant only if it is from the gold act *and* its section
number equals a cited section (strict matching; sub-sections such as 8(1) map to 8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from legalai.evaluation.matching import base_section, first_relevant_rank, hit_matches
from legalai.evaluation.metrics import mean
from legalai.io import read_json


def load_items(grounding_file: Path) -> list[dict[str, Any]]:
    return [g for g in read_json(grounding_file) if g.get("question") and g.get("sections_cited")]


def score_hits(hits: list[dict[str, Any]], item: dict[str, Any]) -> dict[str, Any]:
    gold = {base_section(s) for s in item["sections_cited"]}
    found = {
        base_section(h.get("section_id")) for h in hits if hit_matches(h, item.get("act"), gold)
    }
    rank = first_relevant_rank(hits, item.get("act"), gold)
    return {
        "id": item.get("id"),
        "rank": rank,
        "section_recall": len(found) / len(gold),
        "retrieved": [{"act": h.get("act"), "section_id": h.get("section_id")} for h in hits],
    }


def evaluate_retrieval(
    store, items: list[dict[str, Any]], k: int = 5, rerank: bool = False
) -> dict[str, Any]:
    results, latency = store.timed_query_batch(
        [i["question"] for i in items], n_results=k, rerank=rerank
    )
    scored = [score_hits(hits, item) for hits, item in zip(results, items)]
    return {
        "k": k,
        "rerank": rerank,
        "n": len(items),
        f"hit@{k}": mean(1.0 if s["rank"] else 0.0 for s in scored),
        f"mrr@{k}": mean(1.0 / s["rank"] if s["rank"] else 0.0 for s in scored),
        f"section_recall@{k}": mean(s["section_recall"] for s in scored),
        "avg_latency_ms": latency * 1000,
        "items": scored,
    }


def compare_reranking(store, items: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    baseline = evaluate_retrieval(store, items, k, rerank=False)
    reranked = evaluate_retrieval(store, items, k, rerank=True)
    summary = {
        name: {key: value for key, value in run.items() if key != "items"}
        for name, run in (("dense", baseline), ("dense+rerank", reranked))
    }
    return {"summary": summary, "dense": baseline["items"], "dense+rerank": reranked["items"]}
