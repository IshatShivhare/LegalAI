"""Leakage-free train/validation splitting."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def group_split(
    items: Sequence[T],
    group_key: Callable[[T], str],
    val_ratio: float,
    seed: int = 42,
) -> tuple[list[T], list[T]]:
    """Split so that items sharing a group key never straddle train and validation.

    Paraphrases reuse their source question's answer, so grouping by the (normalised) answer
    keeps every paraphrase family on one side of the split. Groups are shuffled with ``seed``
    and moved to validation until it holds at least ``val_ratio`` of the items.
    """
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be in [0, 1)")
    groups: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        groups.setdefault(group_key(item), []).append(index)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    target = round(len(items) * val_ratio)
    val_indices: set[int] = set()
    for key in keys:
        if len(val_indices) >= target:
            break
        val_indices.update(groups[key])
    train = [item for i, item in enumerate(items) if i not in val_indices]
    val = [item for i, item in enumerate(items) if i in val_indices]
    return train, val


def overlap(a: Sequence[dict], b: Sequence[dict], field: str) -> int:
    """Number of items in ``b`` whose normalised ``field`` also occurs in ``a``."""
    seen = {normalize_text(item.get(field)) for item in a}
    return sum(normalize_text(item.get(field)) in seen for item in b)
