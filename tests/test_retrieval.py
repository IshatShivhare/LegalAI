from legalai.retrieval.documents import dedupe_hits, make_doc_id, sections_to_documents, split_text


def test_doc_ids_are_deterministic_and_slugged():
    assert make_doc_id("Indian Contract Act, 1872", "15A") == "indian-contract-act-1872__15a"
    assert make_doc_id("Indian Contract Act, 1872", "15A", 2) == "indian-contract-act-1872__15a__c2"
    assert make_doc_id("X", "Schedule I") == make_doc_id("X", "Schedule I")


def test_split_text_prefers_sentence_boundaries():
    text = "First sentence is here. Second sentence is longer than the first one."
    pieces = split_text(text, max_chars=40)
    assert "".join(pieces) == text
    assert pieces[0] == "First sentence is here."
    assert all(len(p) <= 40 for p in pieces)


def test_sections_to_documents_chunks_and_dedupes():
    sections = [
        {"act": "A", "section_id": "1", "title": "T", "text": "Sentence. " * 50},
        {"act": "A", "section_id": "1", "title": "dup", "text": "Another body text here."},
        {"act": "A", "section_id": "2", "title": "T2", "text": "tiny"},
        {
            "act": "A",
            "section_id": "3",
            "title": "S",
            "text": "Schedule body text.",
            "metadata": "schedule",
        },
    ]
    docs = sections_to_documents(sections, max_chars=200)
    ids = [d.id for d in docs]
    assert len(ids) == len(set(ids))
    chunked = [d for d in docs if d.metadata["section_id"] == "1"]
    assert len(chunked) == 3 and chunked[0].metadata["total_chunks"] == 3
    assert all(d.metadata["section_id"] != "2" for d in docs)  # too short to index
    schedule = next(d for d in docs if d.metadata["section_id"] == "3")
    assert schedule.metadata["is_schedule"] is True
    assert all(isinstance(v, str | int | float | bool) for d in docs for v in d.metadata.values())


def test_dedupe_hits():
    hit = {"act": "A", "section_id": "21", "chunk_number": None, "text": "same"}
    assert dedupe_hits([hit, dict(hit), dict(hit, section_id="8")]) == [
        hit,
        dict(hit, section_id="8"),
    ]
