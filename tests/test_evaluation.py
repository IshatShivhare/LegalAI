import pytest

from legalai.evaluation.generation import evaluate_predictions
from legalai.evaluation.judge import judge_predictions
from legalai.evaluation.matching import (
    acts_match,
    base_section,
    extract_cited_sections,
    first_relevant_rank,
    hit_matches,
)
from legalai.evaluation.metrics import citation_scores, rouge_l, token_f1
from legalai.evaluation.retrieval import score_hits
from legalai.io import write_jsonl
from tests.conftest import FakeLLM


class TestMatching:
    def test_act_names(self):
        assert acts_match(
            "The Arbitration and Conciliation Act, 1996", "Arbitration and Concillation Act, 1996"
        )
        assert acts_match("Sales of Goods Act, 1930", "Sale of Goods Act 1930")
        assert not acts_match("Indian Contract Act, 1872", "Indian Evidence Act, 1872")
        assert not acts_match("IT Act, 2000", "IT Act, 2008")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("8(1)", "8"),
            ("Section 15a", "15A"),
            ("2(1)(f)", "2"),
            ("  7 ", "7"),
            ("Schedule I", "schedule i"),
        ],
    )
    def test_base_section(self, raw, expected):
        assert base_section(raw) == expected

    def test_extract_citations(self):
        text = (
            "Under Section 7(3) and Sections 8 and 11, read with s. 2(1)(f), ss. 10, 12 & 15A. "
            "The parties agreed in 1996 to 3 things; section 8and is not a citation."
        )
        assert extract_cited_sections(text) == {"7", "8", "11", "2", "10", "12", "15A"}

    def test_strict_hit_matching(self):
        gold_act, gold = "The Arbitration and Conciliation Act, 1996", ["8"]
        assert hit_matches(
            {"act": "Arbitration and Concillation Act, 1996", "section_id": "8"}, gold_act, gold
        )
        assert not hit_matches(
            {"act": "Arbitration and Concillation Act, 1996", "section_id": "18"}, gold_act, gold
        )
        assert not hit_matches(
            {"act": "Indian Contract Act, 1872", "section_id": "8"}, gold_act, gold
        )
        hits = [{"act": gold_act, "section_id": "21"}, {"act": gold_act, "section_id": "8"}]
        assert first_relevant_rank(hits, gold_act, gold) == 2

    def test_score_hits_recall(self):
        item = {"id": "X", "act": "A Act, 2000", "sections_cited": ["1", "2"]}
        scored = score_hits([{"act": "A Act, 2000", "section_id": "2"}], item)
        assert scored["rank"] == 1 and scored["section_recall"] == 0.5


class TestMetrics:
    def test_rouge_and_f1_bounds(self):
        assert rouge_l("the cat sat", "the cat sat") == pytest.approx(1.0)
        assert rouge_l("a b", "c d") == 0.0
        assert rouge_l("the cat sat on the mat", "the cat on mat") == pytest.approx(0.8)
        assert token_f1("Section 8 applies", "section 8 applies here") == pytest.approx(6 / 7)

    def test_citation_scores(self):
        scores = citation_scores("See Section 8(1) and Section 9.", ["8"])
        assert scores == {
            "citation_recall": 1.0,
            "citation_precision": 0.5,
            "cites_gold_section": 1.0,
            "cites_any_section": 1.0,
        }


def test_evaluate_predictions(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(
        predictions,
        [
            {
                "question": "Q1?",
                "generated_answer": "Section 7 makes it valid.",
                "ground_truth_answer": "Valid under Section 7.",
                "context_used": [
                    {"act": "Arb Act, 1996", "section_id": "21"},
                    {"act": "Arb Act, 1996", "section_id": "7"},
                ],
            },
            {
                "question": "Q2?",
                "generated_answer": "No idea.",
                "ground_truth_answer": "Section 8 applies.",
            },
        ],
    )
    test_file = tmp_path / "test.jsonl"
    write_jsonl(
        test_file,
        [
            {
                "id": "a",
                "act": "Arb Act, 1996",
                "sections_cited": ["7"],
                "question": "Q1?",
                "answer": "x",
            },
            {
                "id": "b",
                "act": "Arb Act, 1996",
                "sections_cited": ["8"],
                "question": "Q2?",
                "answer": "y",
            },
        ],
    )
    summary = evaluate_predictions(predictions, test_file)["summary"]
    assert summary["n"] == 2 and summary["cites_gold_section"] == 0.5
    assert summary["context_hit@2"] == 1.0 and summary["context_mrr@2"] == 0.5


def test_judge(tmp_path):
    predictions = tmp_path / "p.jsonl"
    write_jsonl(
        predictions, [{"question": "Q", "generated_answer": "A", "ground_truth_answer": "A"}] * 2
    )
    llm = FakeLLM(
        [
            '{"correctness": 5, "completeness": 4, "contradiction": false, "explanation": "ok"}',
            "garbage",
        ]
    )
    summary = judge_predictions(llm, predictions)["summary"]
    assert summary["judged"] == 1 and summary["failed"] == 1 and summary["correctness"] == 5
