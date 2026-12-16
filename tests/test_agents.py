import json

import numpy as np

from legalai.datagen.common import chunk_by_word_budget
from legalai.datagen.paraphraser import Paraphraser, greedy_dedupe, strip_question_prefix
from legalai.datagen.pipeline import DatasetPipeline
from legalai.datagen.qna import QnAGenerator, clean_qna_pairs
from legalai.datagen.synthetic import SyntheticGenerator, act_code, validate_items
from legalai.datagen.verifier import Verifier, apply_verdicts, make_batches
from legalai.io import read_json, read_jsonl, write_jsonl
from legalai.llm import LLMError
from tests.conftest import make_sections, write_extracted

ACT = "Test Act, 2000"


def test_chunk_by_word_budget_never_splits_sections():
    sections = [{"text": "w " * 30}, {"text": "w " * 30}, {"text": "w " * 100}, {"text": "w " * 5}]
    chunks = chunk_by_word_budget(sections, max_words=70)
    assert [len(c) for c in chunks] == [2, 1, 1]


def test_qna_generator(settings, fake_llm, retriever):
    write_extracted(settings, ACT, make_sections(ACT, 3))
    fake_llm.responses = [
        '```json\n[{"question": "What does Section 1 say?", "answer": "Section 1 says the text."},'
        ' {"question": "?", "answer": "too short"}]\n```'
    ]
    agent = QnAGenerator(
        fake_llm, retriever, settings.paths, settings.section("qna"), request_delay=0
    )
    pairs = agent.run(ACT)
    assert pairs == [{"question": "What does Section 1 say?", "answer": "Section 1 says the text."}]
    assert read_jsonl(agent.output_path(ACT)) == pairs
    assert "Related section - Definitions" in fake_llm.prompts[0]


def test_clean_qna_pairs_filters_malformed():
    assert clean_qna_pairs(
        [{"question": "Long enough?", "answer": "A sufficiently long answer"}, "x", {}]
    ) == [{"question": "Long enough?", "answer": "A sufficiently long answer"}]


class TestVerifier:
    def _items(self, n):
        return [
            {"question": f"q{i}", "answer": f"answer number {i}", "context": "ctx"}
            for i in range(n)
        ]

    def test_batches_respect_count(self):
        assert [len(b) for b in make_batches(self._items(25), max_chars=10**6, max_items=10)] == [
            10,
            10,
            5,
        ]

    def test_apply_verdicts_uses_corrections_only_when_invalid(self):
        batch = self._items(3)
        verdicts = [
            {
                "question_index": 0,
                "is_valid": True,
                "verifiable": True,
                "corrected_answer": "ignored text",
            },
            {
                "question_index": 1,
                "is_valid": False,
                "verifiable": True,
                "corrected_answer": "corrected answer",
            },
            {"question_index": 9, "is_valid": True},
        ]
        result = apply_verdicts(batch, verdicts)
        assert [r["answer"] for r in result] == ["answer number 0", "corrected answer"]

    def test_failed_batch_is_kept_unverified(self, settings, fake_llm, retriever):
        source = settings.paths.processed_file("qna_generator", ACT, "jsonl")
        write_jsonl(source, [{"question": "Q one?", "answer": "An answer long enough"}])
        fake_llm.responses = [LLMError("boom")]
        agent = Verifier(
            fake_llm, retriever, settings.paths, settings.section("verifier"), request_delay=0
        )
        assert agent.run(ACT) == [
            {"question": "Q one?", "answer": "An answer long enough", "verifiable": None}
        ]


class TestParaphraser:
    def test_greedy_dedupe(self):
        emb = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]])
        assert greedy_dedupe(emb, threshold=0.95) == [0, 2]
        assert greedy_dedupe(np.zeros((0, 2)), 0.9) == []

    def test_strip_prefix(self):
        assert strip_question_prefix("Question: What is X?") == "What is X?"
        assert strip_question_prefix("What is X?") == "What is X?"

    def test_run(self, settings, fake_llm):
        source = settings.paths.processed_file("verifier", ACT, "jsonl")
        write_jsonl(
            source,
            [{"question": "What is a contract?", "answer": "An agreement enforceable by law."}],
        )
        fake_llm.responses = [
            json.dumps([["Define a contract please", "What does contract mean?", "x"]])
        ]

        class Embedder:
            def encode(self, texts, convert_to_numpy=True):
                return np.array([[1.0, 0.0], [0.0, 1.0]][: len(texts)])

        agent = Paraphraser(
            fake_llm, settings.paths, settings.section("paraphraser"), 0, Embedder()
        )
        pairs = agent.run(ACT)
        assert [p["question"] for p in pairs] == [
            "Define a contract please",
            "What does contract mean?",
        ]
        assert all(p["answer"] == "An agreement enforceable by law." for p in pairs)


class TestSynthetic:
    def test_validate_items(self):
        items = [
            {"question": "q", "thinking_process": ["Step 1", "Step 2"], "final_answer": "a"},
            {"question": "q2", "final_answer": "a"},
        ]
        valid = validate_items(items, ("question", "thinking_process", "final_answer"))
        assert valid == [
            {"question": "q", "thinking_process": "Step 1\nStep 2", "final_answer": "a"}
        ]

    def test_act_code(self):
        assert act_code("Arbitration and Conciliation Act, 1996") == "ARB1996"
        assert act_code("The Indian Stamp Act, 1899") == "IND1899"

    def test_grounding_items_get_ids_and_act(self, settings, fake_llm):
        write_extracted(settings, ACT, make_sections(ACT, 2))
        item = {
            "question": "Q?",
            "answer": "A.",
            "sections_cited": [7],
            "exact_section_texts": "Section 7: ...",
        }
        fake_llm.responses = [json.dumps([item, dict(item, question="Q2?")])]
        gen = SyntheticGenerator(
            fake_llm, settings.paths, settings.section("synthetic"), request_delay=0
        )
        gen.config["grounding"] = {"items_per_act": 2}
        items = gen.run_act("grounding", ACT)
        assert [i["id"] for i in items] == ["TES2000_Q001", "TES2000_Q002"]
        assert items[0]["sections_cited"] == ["7"] and items[0]["exact_section_texts"] == [
            "Section 7: ..."
        ]
        assert read_json(gen.output_path("grounding", ACT)) == items

    def test_out_of_scope_dedupes_and_stops_at_target(self, settings, fake_llm):
        batch = [{"question": f"Q{i}?", "answer": "Outside scope."} for i in range(3)]
        fake_llm.responses = [
            json.dumps(batch),
            json.dumps(batch + [{"question": "Q9?", "answer": "No."}]),
        ]
        gen = SyntheticGenerator(
            fake_llm, settings.paths, settings.section("synthetic"), request_delay=0
        )
        gen.per_request = 3
        items = gen.run_topic("Tax Law", [ACT], target=4)
        assert [i["question"] for i in items] == ["Q0?", "Q1?", "Q2?", "Q9?"]
        assert ACT in fake_llm.prompts[0]


def test_pipeline_status(settings):
    write_extracted(settings, ACT, make_sections(ACT))
    status = DatasetPipeline(settings).status(ACT)
    assert status["extract"] is True and status["qna"] is False
