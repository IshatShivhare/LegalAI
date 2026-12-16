"""Strict matching of acts and section numbers, and extraction of section citations from text."""

from __future__ import annotations

import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any

_YEAR_RE = re.compile(r"\b(1[6-9]\d{2}|20\d{2})\b")
_SECTION_NO_RE = re.compile(r"\s*(?:(?i:section|sec\.?|s\.)\s*)?(\d+[A-Za-z]{0,3})(?![A-Za-z0-9])")
# "Section 8(1)", "Sections 3 and 5", "ss. 10, 11 & 12", "s. 2(1)(f)", "Section 15A"
_CITATION_RE = re.compile(
    r"(?i:\b(?:sections?|secs?\.|ss?\.)\s*)"
    r"(\d+[A-Z]{0,3}(?:\(\w{1,4}\))*"
    r"(?:\s*(?:,|&|(?i:and)|(?i:or)|(?i:to))\s*\d+[A-Z]{0,3}(?:\(\w{1,4}\))*)*)"
)
_LIST_ITEM_RE = re.compile(r"(?<![\w(])(\d+[A-Z]{0,3})(?![A-Za-z0-9])")


def normalize_act(name: str) -> str:
    text = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    text = re.sub(r"^\s*the\s+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def acts_match(a: str, b: str, threshold: float = 0.85) -> bool:
    """Same act despite minor spelling/format differences ('The X Act, 1996' vs 'X Act 1996')."""
    na, nb = normalize_act(a), normalize_act(b)
    if not na or not nb:
        return False
    years_a, years_b = set(_YEAR_RE.findall(na)), set(_YEAR_RE.findall(nb))
    if years_a and years_b and not years_a & years_b:
        return False
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= threshold


def base_section(section_id: Any) -> str:
    """'8(1)' -> '8', 'Section 15a' -> '15A'; non-numeric ids (schedules) are normalised text."""
    match = _SECTION_NO_RE.match(str(section_id))
    if match:
        return match.group(1).upper()
    return re.sub(r"\s+", " ", str(section_id)).strip().lower()


def extract_cited_sections(text: str) -> set[str]:
    """Base section numbers cited in free text, e.g. 'Sections 7 and 8(1)' -> {'7', '8'}."""
    cited = set()
    for match in _CITATION_RE.finditer(str(text)):
        cited.update(item.upper() for item in _LIST_ITEM_RE.findall(match.group(1)))
    return cited


def hit_matches(hit: dict[str, Any], gold_act: str | None, gold_sections: Iterable[Any]) -> bool:
    """A retrieved section is relevant iff it belongs to the gold act and is a gold section."""
    gold = {base_section(s) for s in gold_sections}
    if not gold or base_section(hit.get("section_id", "")) not in gold:
        return False
    return not gold_act or acts_match(hit.get("act", ""), gold_act)


def first_relevant_rank(
    hits: list[dict[str, Any]], gold_act: str | None, gold_sections: Iterable[Any]
) -> int | None:
    gold_sections = list(gold_sections)
    for rank, hit in enumerate(hits, 1):
        if hit_matches(hit, gold_act, gold_sections):
            return rank
    return None
