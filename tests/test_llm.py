import sys
import types

import pytest

from legalai.llm import LLMError, create_llm, parse_json
from legalai.llm.parsing import strip_code_fences


class TestParseJson:
    def test_plain_and_fenced(self):
        assert parse_json('[{"a": 1}]') == [{"a": 1}]
        assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
        assert parse_json("Here you go:\n```\n[1, 2]\n```\nThanks") == [1, 2]

    def test_prose_around_payload(self):
        assert parse_json('Sure! {"sections": []} Hope this helps.', expect=dict) == {
            "sections": []
        }

    def test_raw_newlines_and_control_chars_inside_strings(self):
        assert parse_json('[{"q": "line one\nline two\x07"}]') == [{"q": "line one\nline two"}]

    def test_truncated_array_keeps_complete_elements(self):
        text = '```json\n[{"question": "a", "answer": "b"}, {"question": "c", "answ'
        assert parse_json(text, expect=list) == [{"question": "a", "answer": "b"}]

    def test_truncated_nested_arrays(self):
        assert parse_json('[["p1", "p2"], ["p3", "p4"], ["p5"', expect=list) == [
            ["p1", "p2"],
            ["p3", "p4"],
        ]

    def test_wrong_type_or_garbage_raises(self):
        with pytest.raises(ValueError):
            parse_json('{"a": 1}', expect=list)
        with pytest.raises(ValueError):
            parse_json("no json here")

    def test_unterminated_fence(self):
        assert strip_code_fences("```json\n[1, 2") == "[1, 2"


def _install_fake_genai(monkeypatch, behaviour):
    """Register a fake ``google.genai`` whose Client.generate_content follows ``behaviour``."""
    calls = []

    class FakeModels:
        def __init__(self, key):
            self.key = key

        def generate_content(self, model, contents, config):
            calls.append(self.key)
            return behaviour(self.key, len(calls))

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels(api_key)

    genai = types.ModuleType("google.genai")
    genai.Client = FakeClient
    genai_types = types.ModuleType("google.genai.types")
    genai_types.GenerateContentConfig = lambda **kw: kw
    genai.types = genai_types
    google = types.ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", genai_types)
    monkeypatch.setattr("legalai.llm.gemini.time.sleep", lambda s: None)
    return calls


class TestGeminiClient:
    def test_rotates_key_on_rate_limit(self, monkeypatch):
        def behaviour(key, n):
            if key == "k1":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return types.SimpleNamespace(text="ok")

        calls = _install_fake_genai(monkeypatch, behaviour)
        monkeypatch.setenv("GEMINI_API_KEY", "k1")
        monkeypatch.setenv("GEMINI_API_KEY2", "k2")
        llm = create_llm(
            {"provider": "gemini", "api_key_env": ["GEMINI_API_KEY", "GEMINI_API_KEY2"]}
        )
        assert llm.generate("hi") == "ok"
        assert calls == ["k1", "k2"]

    def test_raises_after_retries(self, monkeypatch):
        def behaviour(key, n):
            return types.SimpleNamespace(text="")

        _install_fake_genai(monkeypatch, behaviour)
        monkeypatch.setenv("GEMINI_API_KEY", "k1")
        llm = create_llm({"api_key_env": "GEMINI_API_KEY", "max_retries": 2})
        with pytest.raises(LLMError):
            llm.generate("hi")

    def test_missing_key(self, monkeypatch):
        _install_fake_genai(monkeypatch, lambda key, n: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(LLMError, match="GEMINI_API_KEY"):
            create_llm({"api_key_env": ["GEMINI_API_KEY"]})


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm({"provider": "nope"})
