"""Robust extraction of JSON from free-form LLM output."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)
# Control characters other than tab/newline/carriage return are never valid in JSON text.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def strip_code_fences(text: str) -> str:
    """Return the content of the first ```json fenced block, or the text itself."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1)
    stripped = text.strip()
    if stripped.startswith("```"):  # opening fence of a truncated response
        return stripped.split("\n", 1)[1] if "\n" in stripped else ""
    return text


def _loads(text: str) -> Any:
    # strict=False accepts raw newlines/tabs inside strings, which LLMs often emit.
    return json.loads(text, strict=False)


def _repair_truncated_array(text: str) -> list | None:
    """Recover the complete elements of a JSON array that was cut off mid-way."""
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    in_string = escaped = False
    last_complete = -1
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 1:
                last_complete = index
            elif depth == 0:
                return None  # array was complete; nothing to repair
    if last_complete == -1:
        return None
    try:
        value = _loads(text[start : last_complete + 1] + "]")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def parse_json(text: str, expect: type | tuple[type, ...] | None = None) -> Any:
    """Parse JSON from an LLM response.

    Handles markdown fences, prose around the payload, stray control characters and
    arrays truncated by the output-token limit (complete elements are kept).

    Raises:
        ValueError: if no JSON value of the expected type can be recovered.
    """
    cleaned = _CONTROL_RE.sub("", strip_code_fences(text)).strip()
    candidates = [cleaned]
    for open_char, close_char in (("[", "]"), ("{", "}")):
        start, end = cleaned.find(open_char), cleaned.rfind(close_char)
        if start != -1 and end > start:
            candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            value = _loads(candidate)
        except json.JSONDecodeError:
            continue
        if expect is None or isinstance(value, expect):
            return value
    if (
        expect is None
        or (isinstance(expect, type) and issubclass(expect, list))
        or (isinstance(expect, tuple) and list in expect)
    ):
        repaired = _repair_truncated_array(cleaned)
        if repaired is not None:
            return repaired
    raise ValueError(f"Could not parse JSON from LLM response: {cleaned[:200]!r}")
