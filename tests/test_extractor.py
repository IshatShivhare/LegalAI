import json

import pytest

from legalai.datagen import extractor as extractor_module
from legalai.datagen.extractor import (
    Extractor,
    create_overlapping_chunks,
    is_valid_section,
    merge_sections,
    section_sort_key,
)
from legalai.io import read_json


def _statute(n: int = 60) -> str:
    return "".join(
        f"\n{i}. Heading {i}\nBody of section {i}. " + "word " * 40 for i in range(1, n + 1)
    )


class TestChunking:
    def test_windows_cover_text_and_respect_limits(self):
        text = _statute()
        chunks = create_overlapping_chunks(text, max_chars=2000, overlap=300)
        assert all(len(c) <= 2000 for c in chunks)
        assert chunks[0] == text[: len(chunks[0])]
        assert text.endswith(chunks[-1])
        # Windows appear in order, overlap or touch (no gaps) and reach the end of the text.
        previous_start, covered = 0, 0
        for chunk in chunks:
            start = text.find(chunk, previous_start)
            assert 0 <= start <= covered
            previous_start, covered = start, start + len(chunk)
        assert covered == len(text)

    def test_windows_end_before_a_section_heading(self):
        chunks = create_overlapping_chunks(_statute(), max_chars=2000, overlap=300)
        assert all(c.rstrip().endswith("word") for c in chunks[:-1])

    def test_short_text_is_one_window(self):
        assert create_overlapping_chunks("1. Only section", 1000, 100) == ["1. Only section"]

    def test_invalid_overlap(self):
        with pytest.raises(ValueError):
            create_overlapping_chunks("abc", 100, 100)

    def test_always_progresses_without_boundaries(self):
        text = "x" * 10_000
        chunks = create_overlapping_chunks(text, 1000, 900)
        assert len(chunks) < 200 and text.endswith(chunks[-1])


class TestMerge:
    def test_complete_version_wins_and_order_is_numeric(self):
        sections = [
            {"section_id": "10", "text": "ten", "is_complete": True, "chunk_number": 2},
            {"section_id": "2A", "text": "two a", "is_complete": True, "chunk_number": 1},
            {"section_id": "2", "text": "partial", "is_complete": False, "chunk_number": 1},
            {"section_id": "2", "text": "full two", "is_complete": True, "chunk_number": 2},
            {
                "section_id": "First Schedule",
                "text": "sched",
                "metadata": "schedule",
                "chunk_number": 3,
            },
        ]
        merged = merge_sections(sections)
        assert [s["section_id"] for s in merged] == ["2", "2A", "10", "First Schedule"]
        assert merged[0]["text"] == "full two"
        assert all("chunk_number" not in s for s in merged)

    def test_partials_are_stitched_without_repeating_sentences(self):
        merged = merge_sections(
            [
                {
                    "section_id": "5",
                    "text": "A one. A two.",
                    "is_complete": False,
                    "chunk_number": 1,
                },
                {
                    "section_id": "5",
                    "text": "A two. A three.",
                    "is_complete": False,
                    "chunk_number": 2,
                },
            ]
        )
        assert merged[0]["text"] == "A one. A two. A three."
        assert merged[0]["is_complete"] is True

    def test_sort_key(self):
        assert sorted(["10", "2B", "2", "Schedule I", "3"], key=section_sort_key) == [
            "2",
            "2B",
            "3",
            "10",
            "Schedule I",
        ]


def test_is_valid_section():
    good = {"act": "A", "section_id": "1", "title": "T", "text": "body"}
    assert is_valid_section(good)
    assert not is_valid_section({**good, "text": "  "})
    assert not is_valid_section({**good, "section_id": 1})
    assert not is_valid_section("nope")


def test_extractor_run_writes_merged_sections(settings, monkeypatch, fake_llm):
    monkeypatch.setattr(
        extractor_module, "read_pdf_text", lambda path: "1. Short title\nThis Act may be called X."
    )
    fake_llm.responses = [
        json.dumps(
            {
                "sections": [
                    {
                        "act": "Wrong Name",
                        "section_id": "1",
                        "title": "Short title",
                        "text": "This Act may be called X.",
                    },
                    {"act": "Wrong Name", "section_id": "", "title": "bad", "text": "dropped"},
                ]
            }
        )
    ]
    agent = Extractor(fake_llm, settings.paths, settings.section("extractor"), request_delay=0)
    sections = agent.run("ignored.pdf", "X Act, 2000")
    assert len(sections) == 1 and sections[0]["act"] == "X Act, 2000"
    saved = read_json(agent.output_path("X Act, 2000"))
    assert saved["total_sections"] == 1
    # Second run reuses the output instead of calling the LLM again.
    assert agent.run("ignored.pdf", "X Act, 2000") == saved["sections"]
