"""
document_loader.py — Stage 1 of the ingestion pipeline.

Responsibility: turn a file (bytes + filename) into a single raw text string.

Why a dedicated loader?
  - Parsing logic differs per format (PDF vs DOCX vs plain text).
  - Keeping loaders isolated makes it easy to add new formats later
    (e.g. HTML, CSV) without touching cleaning or chunking code.
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)

# Extensions this pipeline knows how to read.
# The API layer should reject uploads outside this set early.
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


class DocumentLoader:
    """
    Loads documents from in-memory byte content.

    Usage:
        loader = DocumentLoader()
        raw_text = loader.load("report.pdf", file_bytes)
    """

    def load(self, filename: str, content: bytes) -> str:
        """
        Detect file type from extension and delegate to the right parser.

        Args:
            filename: Original filename (used only for extension detection).
            content:  Raw file bytes from an upload or disk read.

        Returns:
            Extracted text as a single string (may still be messy — cleaning
            happens in the next pipeline stage).

        Raises:
            ValueError: Unsupported extension or empty content.
        """
        suffix = Path(filename).suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        if not content:
            raise ValueError(f"File '{filename}' is empty")

        logger.info("Loading document: %s (%d bytes)", filename, len(content))

        if suffix in {".txt", ".md"}:
            return self._load_plain_text(content)

        if suffix == ".pdf":
            return self._load_pdf(content, filename)

        if suffix == ".docx":
            return self._load_docx(content)

        # Defensive — all supported suffixes are handled above.
        raise ValueError(f"Unhandled extension: {suffix}")

    @staticmethod
    def _load_plain_text(content: bytes) -> str:
        """
        Decode UTF-8 text files.

        `errors="replace"` prevents a single bad byte from crashing ingestion;
        the replacement character (�) is visible in output so you can spot issues.
        """
        return content.decode("utf-8", errors="replace")

    @staticmethod
    def _load_pdf(content: bytes, filename: str) -> str:
        """
        Extract text from every page of a PDF using PyPDF2.

        PDF text extraction caveats (important for RAG quality):
          - Scanned PDFs (images) contain NO extractable text — you need OCR.
          - Multi-column layouts may merge columns into one jumbled line.
          - Headers/footers on every page create repeated noise.
          - Tables and formulas often extract poorly.

        We join pages with newlines so downstream chunking can optionally
        respect page boundaries if needed later.
        """
        reader = PdfReader(BytesIO(content))

        if reader.is_encrypted:
            # Try empty password (common for "protected" PDFs that still allow reading).
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError(
                    f"PDF '{filename}' is password-protected and cannot be read"
                )

        pages: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception as exc:
                logger.warning(
                    "Failed to extract page %d from %s: %s",
                    page_num,
                    filename,
                    exc,
                )
                page_text = ""

            if page_text.strip():
                pages.append(page_text)

        if not pages:
            logger.warning("No text extracted from PDF: %s", filename)
            return ""

        return "\n".join(pages)

    @staticmethod
    def _load_docx(content: bytes) -> str:
        """Extract paragraph text from a Word document."""
        doc = DocxDocument(BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
