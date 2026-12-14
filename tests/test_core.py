"""Tests for the parts that don't need Postgres or Ollama.  Run: pytest"""
import pytest

from app.answer import NOT_FOUND, build_context, check_citations
from app.chunker import chunk_document, chunk_page
from app.db import to_pgvector
from app.pdf_loader import clean


def words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert chunk_page(words(50), size=200, overlap=40) == [words(50)]


def test_chunks_overlap_and_cover_everything():
    chunks = chunk_page(words(500), size=200, overlap=40)
    assert len(chunks) == 3                        # starts at 0, 160, 320
    assert chunks[0].split()[-40:] == chunks[1].split()[:40]
    assert chunks[-1].split()[-1] == "w499"        # nothing lost at the end


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_page(words(10), size=10, overlap=10)


def test_chunks_keep_page_numbers():
    pages = [{"page": 1, "text": words(10)}, {"page": 7, "text": words(10)}]
    out = chunk_document(pages, size=200, overlap=40)
    assert [c["page"] for c in out] == [1, 7]
    assert [c["chunk_index"] for c in out] == [0, 1]


def test_clean_joins_hyphenated_words():
    assert clean("regu-\nlation  is\n\nhere") == "regulation is here"


def test_citation_check():
    assert check_citations("Attendance must be 75% [1].", 3) == (True, {1})
    assert check_citations("No citation here.", 3)[0] is False
    assert check_citations("Made-up source [9].", 3)[0] is False
    assert check_citations(NOT_FOUND, 3) == (True, set())


def test_context_numbering():
    ctx = build_context([{"doc_name": "a.pdf", "page": 2, "content": "hello"}])
    assert ctx.startswith("[1] (a.pdf, page 2)")


def test_pgvector_literal():
    assert to_pgvector([0.5, -1.0]) == "[0.500000,-1.000000]"
