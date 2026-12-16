import json

from legalai.dataset.assemble import assemble, convert
from legalai.dataset.sft import build_sft
from legalai.dataset.split import group_split, normalize_text, overlap
from legalai.dataset.testset import attach_grounding, build_testset, parse_review
from legalai.io import read_json, read_jsonl, write_json, write_jsonl
from tests.conftest import FakeRetriever


class TestGroupSplit:
    def test_groups_never_straddle(self):
        items = [{"q": f"q{i}", "a": f"a{i // 4}"} for i in range(200)]  # 50 groups of 4
        train, val = group_split(items, lambda r: r["a"], val_ratio=0.1, seed=1)
        assert len(train) + len(val) == 200
        assert {r["a"] for r in train}.isdisjoint({r["a"] for r in val})
        assert 20 <= len(val) <= 24

    def test_deterministic(self):
        items = [{"a": str(i % 30)} for i in range(90)]
        assert group_split(items, lambda r: r["a"], 0.2, seed=7) == group_split(
            items, lambda r: r["a"], 0.2, seed=7
        )

    def test_overlap_counter(self):
        assert overlap([{"a": "X  y"}], [{"a": "x y"}, {"a": "z"}], "a") == 1
        assert normalize_text("  A\n b ") == "a b"


class TestAssemble:
    def test_convert_variants(self):
        assert convert("foundation", "X Act", {"question": "Q?", "answer": "A"}) == {
            "question": "Q? (X Act)",
            "answer": "A",
        }
        assert convert("paraphrased", "X Act", {"input": "Question: Q2?", "output": "A"}) == {
            "question": "Q2? (X Act)",
            "answer": "A",
        }
        assert convert(
            "multi-hop",
            "X",
            {"question": "Q", "thinking_process": ["s1", "s2"], "final_answer": "A"},
        ) == {
            "question": "Q",
            "thinking_process": "s1\ns2",
            "answer": "A",
        }
        assert convert("multi-hop", "X", {"question": "Q", "final_answer": "A"}) is None
        grounding = convert(
            "grounding", "X", {"question": "Q", "answer": "A", "sections_cited": ["7"], "extra": 1}
        )
        assert grounding["act"] == "X" and "extra" not in grounding

    def test_assemble_writes_typed_files(self, settings):
        processed = settings.paths.processed
        write_jsonl(
            processed / "verifier" / "X Act.jsonl",
            [{"question": "Q?", "answer": "A", "verifiable": True}] * 2,
        )
        write_json(processed / "scenario-based" / "X Act.json", [{"question": "S?", "answer": "B"}])
        write_json(
            processed / "scenario-based" / "Companies Act, 2013.json",
            [{"question": "C?", "answer": "C"}],
        )
        counts = assemble(settings, ["foundation", "scenario-based", "cross-acts"])
        assert counts == {"foundation": 1, "scenario-based": 1}  # deduped; excluded doc skipped
        assert read_json(settings.paths.dataset / "foundation.json") == [
            {"question": "Q? (X Act)", "answer": "A"}
        ]


def test_build_sft_excludes_heldout_and_avoids_leakage(settings):
    dataset = settings.paths.dataset
    write_json(
        dataset / "foundation.json", [{"question": f"Q{i}?", "answer": f"A{i}"} for i in range(40)]
    )
    write_json(
        dataset / "paraphrased.json", [{"question": f"P{i}?", "answer": f"A{i}"} for i in range(40)]
    )
    write_json(
        dataset / "multi-hop.json",
        [{"question": "M?", "thinking_process": "Step 1", "answer": "MA"}],
    )
    write_json(dataset / "grounding.json", [{"question": "Q0?", "answer": "A0"}])
    write_jsonl(settings.paths.sft / "test.jsonl", [{"question": "Q1?", "answer": "A1"}])
    settings.data["sft"]["paraphrased_sample_size"] = None

    stats = build_sft(settings, retriever=FakeRetriever())
    train = read_jsonl(settings.paths.sft / "train.jsonl")
    val = read_jsonl(settings.paths.sft / "val.jsonl")
    questions = {r["question"] for r in train + val}
    assert "Q0?" not in questions and "Q1?" not in questions
    assert stats["excluded_heldout"] == 2 and stats["val_answers_seen_in_train"] == 0
    assert {r["answer"] for r in train}.isdisjoint({r["answer"] for r in val})
    record = next(r for r in train + val if r["file_type"] == "multi-hop")
    assert record["thinking_process"] == "Step 1"
    assert record["context"][0]["text"].endswith("...") and len(record["context"][0]["text"]) == 503


class TestTestset:
    FORM = {
        "Wed Aug 27 2025": {
            "Full Name": "Reviewer",
            "Q1: Is an email exchange an arbitration agreement?\nProposed Answer: Yes, under Section 7.\nSections Cited: 7": "Yes",
            "Q2: Second question?\nProposed Answer: Second answer.": "Not Sure",
            "Comments for Q1": "fine",
        }
    }

    def test_parse_review(self):
        items = parse_review(self.FORM)
        assert items == [
            {
                "question": "Is an email exchange an arbitration agreement?",
                "answer": "Yes, under Section 7.",
                "verdict": "Yes",
            },
            {"question": "Second question?", "answer": "Second answer.", "verdict": "Not Sure"},
        ]

    def test_build_testset_keeps_approved_and_attaches_citations(self, tmp_path):
        form = tmp_path / "form.json"
        form.write_text(json.dumps(self.FORM), encoding="utf-8")
        grounding = tmp_path / "grounding.json"
        write_json(
            grounding,
            [
                {
                    "id": "ARB_Q1",
                    "act": "Arb Act",
                    "sections_cited": ["7"],
                    "question": "Is an email exchange an arbitration  agreement?",
                }
            ],
        )
        stats = build_testset([form], grounding, tmp_path / "test.jsonl")
        assert stats == {"reviewed": 2, "approved": 1, "with_citations": 1}
        assert read_jsonl(tmp_path / "test.jsonl")[0]["id"] == "ARB_Q1"

    def test_attach_grounding_without_match(self):
        assert attach_grounding([{"question": "q", "answer": "a"}], []) == [
            {"question": "q", "answer": "a"}
        ]
