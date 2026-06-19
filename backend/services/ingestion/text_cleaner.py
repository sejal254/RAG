"""
text_cleaner.py — Stage 2 of the ingestion pipeline.

Responsibility: transform messy extracted text into clean, embeddable prose.

Why cleaning matters for RAG:
  - PDF extractors emit broken words ("implementa-\\ntion"), extra spaces,
    and control characters that hurt embedding quality.
  - Noisy text → noisy vectors → worse retrieval → worse LLM answers.
  - Cleaning is cheap compared to embedding; always do it before chunking.
"""

from __future__ import annotations

import re
import unicodedata


class TextCleaner:
    """
    Normalizes raw document text for chunking and embedding.

    Each method is intentionally small and composable so you can
    enable/disable steps as you learn what helps your corpus.
    """

    # Matches most Unicode control characters except newline/tab (handled separately).
    _CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    # PDF extractors often break words across lines with a hyphen.
    _HYPHENATED_LINE_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")

    # Collapse runs of whitespace (spaces, tabs, newlines) into a single space.
    _WHITESPACE_RUN = re.compile(r"\s+")

    def clean(self, text: str) -> str:
        """
        Run the full cleaning pipeline on raw extracted text.

        Order matters:
          1. Unicode normalization (compatibility forms → standard forms)
          2. Remove control characters
          3. Fix PDF hyphenation artifacts
          4. Normalize line endings
          5. Collapse whitespace
          6. Strip leading/trailing space
        """
        if not text:
            return ""

        text = self.normalize_unicode(text)
        text = self.remove_control_characters(text)
        text = self.fix_hyphenated_line_breaks(text)
        text = self.normalize_line_endings(text)
        text = self.collapse_whitespace(text)
        return text.strip()

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """
        Apply NFKC normalization.

        Example: "ﬁ" (ligature) → "fi", full-width digits → ASCII digits.
        Embeddings trained on normal ASCII/Unicode behave more consistently
        after this step.
        """
        return unicodedata.normalize("NFKC", text)

    def remove_control_characters(self, text: str) -> str:
        """Strip invisible control bytes that PDF parsers sometimes insert."""
        return self._CONTROL_CHARS.sub("", text)

    def fix_hyphenated_line_breaks(self, text: str) -> str:
        """
        Rejoin words split across lines in PDF extraction.

        Before: "The implementa-\\ntion of RAG"
        After:  "The implementation of RAG"
        """
        return self._HYPHENATED_LINE_BREAK.sub(r"\1\2", text)

    @staticmethod
    def normalize_line_endings(text: str) -> str:
        """Convert Windows (\\r\\n) and old Mac (\\r) newlines to \\n."""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def collapse_whitespace(self, text: str) -> str:
        """
        Replace any whitespace run with a single space.

        This produces dense, embedding-friendly text. If you need to preserve
        paragraph structure, use ChunkingStrategy.PARAGRAPH instead of collapsing
        here — or skip this step and chunk by paragraph first.
        """
        return self._WHITESPACE_RUN.sub(" ", text)
