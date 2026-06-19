"""
Document ingestion pipeline package.

Pipeline stages:
  1. document_loader  → read raw bytes from files (PDF, TXT, etc.)
  2. text_cleaner     → normalize and sanitize extracted text
  3. chunking         → split long text into retrieval-sized pieces
"""

from backend.services.ingestion.chunking import ChunkingStrategy, chunk_text
from backend.services.ingestion.document_loader import DocumentLoader, SUPPORTED_EXTENSIONS
from backend.services.ingestion.text_cleaner import TextCleaner

__all__ = [
    "ChunkingStrategy",
    "DocumentLoader",
    "SUPPORTED_EXTENSIONS",
    "TextCleaner",
    "chunk_text",
]
