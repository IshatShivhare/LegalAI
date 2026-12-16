"""JSON / JSONL helpers. Writes are atomic so an interrupted stage never leaves a half file."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_MISSING = object()


def read_json(path: str | Path, default: Any = _MISSING) -> Any:
    path = Path(path)
    if not path.exists() and default is not _MISSING:
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path, default: Any = _MISSING) -> list[dict]:
    path = Path(path)
    if not path.exists() and default is not _MISSING:
        return default
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows


def write_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    return _atomic_write(Path(path), text)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> Path:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return _atomic_write(Path(path), text)


def _atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def document_name(pdf_path: str | Path) -> str:
    """Document (Act) name used for every per-document output: the PDF file stem."""
    return Path(pdf_path).stem
