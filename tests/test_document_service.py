from backend.services.document_service import DocumentService


def test_chunk_text_respects_size_and_overlap():
    service = DocumentService()
    service.chunk_size = 100
    service.chunk_overlap = 20
    text = "word " * 200
    chunks = service.chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_normalize_whitespace():
    service = DocumentService()
    result = service.chunk_text("  hello   world  \n\n\n  foo  ")
    assert result == ["hello world foo"]


def test_empty_text_returns_no_chunks():
    service = DocumentService()
    assert service.chunk_text("") == []
    assert service.chunk_text("   ") == []
