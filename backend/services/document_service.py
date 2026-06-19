"""
document_service.py — Ingestion orchestrator.

Wires together the three pipeline stages:
  load → clean → chunk

This class is what the rest of the app (RAGService, API routes) calls.
Individual stages live in backend/services/ingestion/ for clarity and testing.
"""

from __future__ import annotations

import logging

from backend.services.ingestion.chunking import ChunkingStrategy, chunk_text
from backend.services.ingestion.document_loader import DocumentLoader, SUPPORTED_EXTENSIONS
from backend.services.ingestion.text_cleaner import TextCleaner
from backend.utils.config import get_settings

logger = logging.getLogger(__name__)

# Re-export so API layer can validate uploads without importing ingestion directly.
__all__ = ["DocumentService", "SUPPORTED_EXTENSIONS"]


class DocumentService:
    """
    End-to-end document ingestion: file bytes → list of text chunks.

    Chunk size and overlap are read from environment config (.env) but can
    be overridden per instance for experiments.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED,
    ) -> None:
        settings = get_settings()
        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )
        self.strategy = strategy

        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()

    def extract_text(self, filename: str, content: bytes) -> str:
        """
        Load and clean a file, returning a single cleaned text string.

        Used when you want the full text (e.g. preview) without chunking.
        """
        raw = self.loader.load(filename, content)
        return self.cleaner.clean(raw)

    def chunk_text(self, text: str) -> list[str]:
        """
        Clean (if not already) and split text into retrieval chunks.

        Args:
            text: Raw or pre-cleaned text.

        Returns:
            List of chunk strings, each ≤ chunk_size characters (approximately).
        """
        cleaned = self.cleaner.clean(text)
        chunks = chunk_text(
            cleaned,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            strategy=self.strategy,
        )
        logger.debug(
            "Produced %d chunks (size=%d, overlap=%d, strategy=%s)",
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
            self.strategy.value,
        )
        return chunks

    def ingest(self, filename: str, content: bytes) -> list[str]:
        """
        Full pipeline: load file → clean → chunk.

        This is the primary method for file uploads.
        """
        raw = self.loader.load(filename, content)
        cleaned = self.cleaner.clean(raw)
        return chunk_text(
            cleaned,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            strategy=self.strategy,
        )
