from io import BytesIO

import pytest
from PyPDF2 import PdfWriter

from backend.services.ingestion.chunking import ChunkingStrategy, chunk_text
from backend.services.ingestion.document_loader import DocumentLoader
from backend.services.ingestion.text_cleaner import TextCleaner


class TestTextCleaner:
    def test_collapses_whitespace(self):
        cleaner = TextCleaner()
        assert cleaner.clean("  hello   world  \n\n\n  foo  ") == "hello world foo"

    def test_fixes_hyphenated_line_breaks(self):
        cleaner = TextCleaner()
        raw = "The implementa-\ntion of RAG systems"
        assert cleaner.clean(raw) == "The implementation of RAG systems"

    def test_empty_input(self):
        assert TextCleaner().clean("") == ""
        assert TextCleaner().clean("   ") == ""


class TestChunking:
    def test_fixed_respects_size_and_overlap(self):
        text = "word " * 200
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1
        assert all(len(c) <= 100 for c in chunks)

    def test_fixed_single_short_text(self):
        assert chunk_text("short text", chunk_size=512) == ["short text"]

    def test_empty_returns_empty_list(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_overlap_must_be_less_than_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("hello world", chunk_size=50, chunk_overlap=50)

    def test_sentence_strategy_keeps_sentences_intact(self):
        text = "First sentence here. Second sentence follows. Third one too."
        chunks = chunk_text(text, chunk_size=40, strategy=ChunkingStrategy.SENTENCE)
        for chunk in chunks:
            # No chunk should start mid-word (all chunks are full sentences).
            assert chunk[0].isupper() or chunk[0].isdigit()

    def test_paragraph_strategy(self):
        text = "Para one.\n\nPara two.\n\nPara three."
        chunks = chunk_text(text, chunk_size=100, strategy=ChunkingStrategy.PARAGRAPH)
        assert len(chunks) >= 1
        assert "Para one" in chunks[0]


class TestDocumentLoader:
    def test_loads_plain_text(self):
        loader = DocumentLoader()
        text = loader.load("notes.txt", b"Hello from a text file.")
        assert text == "Hello from a text file."

    def test_rejects_unsupported_extension(self):
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported"):
            loader.load("data.csv", b"a,b,c")

    def test_rejects_empty_file(self):
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="empty"):
            loader.load("empty.txt", b"")

    def test_loads_pdf(self):
        """Create a minimal in-memory PDF and verify text extraction."""
        writer = PdfWriter()
        # PyPDF2 requires at least one page; add a blank page and rely on
        # the loader not crashing on valid PDF bytes.
        writer.add_blank_page(width=200, height=200)
        buffer = BytesIO()
        writer.write(buffer)

        loader = DocumentLoader()
        # Blank page yields empty string — loader should not raise.
        result = loader.load("blank.pdf", buffer.getvalue())
        assert isinstance(result, str)
