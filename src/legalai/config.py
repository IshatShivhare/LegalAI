"""Project settings: YAML configuration, resolved paths and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_ENV = "LEGALAI_CONFIG"
ROOT_ENV = "LEGALAI_ROOT"
DEFAULT_CONFIG = Path("configs") / "pipeline.yaml"

_DEFAULT_PATHS = {
    "raw": "data/raw",
    "processed": "data/processed",
    "dataset": "data/dataset",
    "sft": "data/sft",
    "vector_db": "data/vector_db",
    "results": "results",
    "checkpoints": "checkpoints",
    "model_configs": "configs/models",
}


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root: $LEGALAI_ROOT, else the nearest ancestor holding the config."""
    if os.getenv(ROOT_ENV):
        return Path(os.environ[ROOT_ENV]).resolve()
    start = (start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / DEFAULT_CONFIG).is_file():
            return candidate
    # Fall back to the source checkout this package lives in (src/legalai/config.py).
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    processed: Path
    dataset: Path
    sft: Path
    vector_db: Path
    results: Path
    checkpoints: Path
    model_configs: Path

    @classmethod
    def from_mapping(cls, root: Path, mapping: dict[str, str] | None = None) -> Paths:
        merged = {**_DEFAULT_PATHS, **(mapping or {})}
        resolved = {key: (root / value).resolve() for key, value in merged.items()}
        return cls(root=root, **resolved)

    def processed_file(self, stage: str, name: str, ext: str = "json") -> Path:
        """Location of one stage's output for one document, e.g. processed/verifier/<act>.jsonl."""
        return self.processed / stage / f"{name}.{ext}"


class Settings:
    """Loaded configuration plus resolved paths. Sections are plain dictionaries."""

    def __init__(self, data: dict[str, Any], root: Path):
        self.data = data
        self.root = root
        self.paths = Paths.from_mapping(root, data.get("paths"))

    def section(self, name: str) -> dict[str, Any]:
        value = self.data.get(name) or {}
        if not isinstance(value, dict):
            raise ValueError(
                f"Config section '{name}' must be a mapping, got {type(value).__name__}"
            )
        return dict(value)

    @property
    def domain(self) -> str:
        return str(self.data.get("domain", "Indian law"))

    @property
    def excluded_documents(self) -> list[str]:
        """Document names (PDF / extractor file stems) to leave out of generation and indexing."""
        return [str(name) for name in self.data.get("exclude_documents") or []]


def load_settings(config_path: str | Path | None = None, load_env: bool = True) -> Settings:
    """Load the YAML config (default: configs/pipeline.yaml) and the optional .env file."""
    root = find_project_root()
    path = Path(config_path or os.getenv(CONFIG_ENV) or root / DEFAULT_CONFIG)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    if load_env:
        _load_dotenv(root / ".env")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return Settings(data, root)


def _load_dotenv(env_file: Path) -> None:
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is a core dependency, but stay usable without it
        return
    load_dotenv(env_file, override=False)
