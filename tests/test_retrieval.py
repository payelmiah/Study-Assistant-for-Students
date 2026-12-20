import pytest

from app.services.documents import UnsupportedFileError, chunk_text, extract_text
from app.services.retrieval import BM25Index


def test_chunking_overlaps_and_covers_all_words():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text([(1, " ".join(words))], chunk_size=100, overlap=20)
    assert [len(c.text.split()) for c in chunks] == [100, 100, 90]
    assert chunks[1].text.split()[0] == "w80"
    assert chunks[-1].text.split()[-1] == "w249"
    assert all(c.page == 1 for c in chunks)


def test_chunking_rejects_bad_settings():
    with pytest.raises(ValueError):
        chunk_text([(None, "text")], chunk_size=10, overlap=10)


def test_extract_plain_text_and_reject_unknown_types():
    assert extract_text("notes.md", b"Hello") == [(None, "Hello")]
    with pytest.raises(UnsupportedFileError):
        extract_text("slides.pptx", b"...")


def test_bm25_ranks_relevant_chunk_first(notes):
    sentences = [(i, line) for i, line in enumerate(notes.strip().splitlines(), start=1)]
    index = BM25Index(chunk_text(sentences, chunk_size=50, overlap=0))
    hits = index.search("Where is glucose produced in the Calvin cycle?", top_k=2)
    assert hits, "expected at least one hit"
    assert "Calvin cycle" in hits[0][0].text
    assert hits[0][0].page == 4


def test_bm25_returns_nothing_for_unrelated_query(notes):
    index = BM25Index(chunk_text([(None, notes)], chunk_size=50, overlap=10))
    assert index.search("medieval french poetry") == []
