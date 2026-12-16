"""Checks on the committed data release (data/dataset, data/sft, results)."""

import json

import pytest

from legalai.dataset.split import normalize_text
from legalai.io import read_json, read_jsonl
from tests.conftest import REPO_ROOT

DATASET = REPO_ROOT / "data" / "dataset"
SFT = REPO_ROOT / "data" / "sft"


@pytest.fixture(scope="module")
def splits():
    return {name: read_jsonl(SFT / f"{name}.jsonl") for name in ("train", "val", "test")}


def test_dataset_files_have_questions_and_answers():
    for path in DATASET.glob("*.json"):
        rows = read_json(path)
        assert rows, path
        if path.stem == "grounding":  # retrieval-eval items need citations; answers are optional
            assert all(r.get("question") and r.get("sections_cited") for r in rows)
            assert sum(1 for r in rows if not r.get("answer")) == 8  # Registration Act, documented
        else:
            assert all(r.get("question") and r.get("answer") for r in rows), path


def test_no_question_leaks_between_splits(splits):
    questions = {
        name: {normalize_text(r["question"]) for r in rows} for name, rows in splits.items()
    }
    assert questions["test"].isdisjoint(questions["train"] | questions["val"])
    assert questions["train"].isdisjoint(questions["val"])


def test_test_set_is_expert_approved_grounding_subset(splits):
    grounding = {normalize_text(g["question"]) for g in read_json(DATASET / "grounding.json")}
    assert len(splits["test"]) == 74
    for row in splits["test"]:
        assert normalize_text(row["question"]) in grounding
        assert row["sections_cited"] and row["act"] and row["id"]


def test_sft_records_have_chat_fields(splits):
    for row in splits["train"][:200] + splits["val"][:50]:
        assert {"question", "answer", "context", "file_type"} <= row.keys()


def test_reported_metrics_match_predictions():
    metrics = json.loads(
        (REPO_ROOT / "results" / "generation" / "llama" / "metrics.json").read_text("utf-8")
    )
    predictions = read_jsonl(REPO_ROOT / "results" / "generation" / "llama" / "predictions.jsonl")
    assert metrics["summary"]["n"] == len(predictions) == 74
