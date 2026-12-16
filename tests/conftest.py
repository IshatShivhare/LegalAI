"""Shared fixtures: an isolated project directory and fakes for the LLM and retriever."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pytest

from legalai.config import Settings, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    """Returns queued responses (strings, or exceptions to raise) and records prompts."""

    def __init__(self, responses: Iterable[object] = ()):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, temperature: float = 0.2, max_output_tokens=None) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("FakeLLM ran out of responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)


class FakeRetriever:
    """Returns the same hits for every query."""

    def __init__(self, hits: list[dict] | None = None):
        self.hits = hits or [
            {"act": "Test Act, 2000", "section_id": "2", "title": "Definitions", "text": "x" * 800}
        ]
        self.queries: list[str] = []

    def query(self, text, n_results=None, **_):
        self.queries.append(text)
        return [dict(h) for h in self.hits[: n_results or len(self.hits)]]

    def query_batch(self, texts, n_results=None, **_):
        return [self.query(t, n_results) for t in texts]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Repository config with every data path redirected into a temporary directory."""
    repo = load_settings(REPO_ROOT / "configs" / "pipeline.yaml", load_env=False)
    data = json.loads(json.dumps(repo.data))
    data["paths"] = {key: str(tmp_path / key) for key in data["paths"]}
    data["paths"]["model_configs"] = str(REPO_ROOT / "configs" / "models")
    return Settings(data, tmp_path)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever()


def write_extracted(settings: Settings, act: str, sections: list[dict]) -> None:
    path = settings.paths.processed_file("extractor", act)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"law_name": act, "sections": sections}), encoding="utf-8")


def make_sections(act: str, n: int = 3) -> list[dict]:
    return [
        {
            "act": act,
            "section_id": str(i),
            "title": f"Title {i}",
            "text": f"Section {i} text. " * 10,
            "metadata": "",
        }
        for i in range(1, n + 1)
    ]
