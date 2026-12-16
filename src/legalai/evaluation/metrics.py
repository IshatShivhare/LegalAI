"""Reference-based answer metrics (pure Python, no model downloads)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from legalai.evaluation.matching import base_section, extract_cited_sections

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            current.append(
                previous[j - 1] + 1 if token_a == token_b else max(previous[j], current[j - 1])
            )
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 over lower-cased alphanumeric tokens."""
    pred, ref = tokenize(prediction), tokenize(reference)
    lcs = _lcs_length(pred, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style bag-of-tokens F1."""
    pred, ref = tokenize(prediction), tokenize(reference)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def citation_scores(answer: str, gold_sections: Iterable[object]) -> dict[str, float]:
    """How well an answer cites the gold sections (base numbers, e.g. 8(1) counts as 8)."""
    gold = {base_section(s) for s in gold_sections}
    cited = extract_cited_sections(answer)
    hits = len(gold & cited)
    return {
        "citation_recall": hits / len(gold) if gold else 0.0,
        "citation_precision": hits / len(cited) if cited else 0.0,
        "cites_gold_section": float(hits > 0),
        "cites_any_section": float(bool(cited)),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
