"""
chunking.py — Stage 3 of the ingestion pipeline.

Responsibility: split long documents into smaller pieces for vector indexing.

WHY CHUNKING IS NECESSARY
-------------------------
Language models and embedding models operate on *limited context windows*
(typically hundreds to a few thousand tokens). A 50-page PDF is far too large
to embed or retrieve as a single unit.

Chunking solves three problems at once:

  1. **Embedding limits** — Models produce one vector per input; inputs must
     fit within the model's max sequence length (~256–8192 tokens depending
     on the model).

  2. **Retrieval precision** — Smaller chunks let you retrieve *just* the
     paragraph that answers a question, instead of an entire document where
     the signal is diluted among irrelevant text.

  3. **LLM context budget** — RAG injects retrieved chunks into the prompt.
     You can only fit a few chunks; each should be focused and relevant.

CHUNKING STRATEGIES (overview)
------------------------------
┌─────────────────────┬──────────────────────────────────────────────────────┐
│ Strategy            │ When to use                                          │
├─────────────────────┼──────────────────────────────────────────────────────┤
│ FIXED (default)     │ General-purpose; fast; works on any text. Splits by  │
│                     │ character count with overlap. May cut mid-sentence.  │
├─────────────────────┼──────────────────────────────────────────────────────┤
│ SENTENCE            │ Prose-heavy docs (articles, reports). Keeps semantic │
│                     │ units intact. Slightly slower; needs punctuation.    │
├─────────────────────┼──────────────────────────────────────────────────────┤
│ PARAGRAPH           │ Docs with clear paragraph breaks (markdown, Word).   │
│                     │ Best semantic coherence; uneven chunk sizes.         │
└─────────────────────┴──────────────────────────────────────────────────────┘

TRADEOFFS OF CHUNK SIZE
-----------------------
Small chunks (128–256 chars):
  + More precise retrieval — less irrelevant text per hit
  + More chunks → finer-grained index
  - Lose surrounding context (a definition may be split from its term)
  - More embeddings to store and search

Large chunks (1024–2048 chars):
  + Preserve more context per retrieval
  + Fewer total chunks → faster indexing
  - Retrieval is "blurrier" — relevant sentence buried in noise
  - May exceed embedding model limits or dilute the vector

Rule of thumb: start with 512 characters (~100–130 tokens) and 10–20% overlap,
then evaluate retrieval quality on your actual questions.

WHY OVERLAP?
------------
Without overlap, a sentence that straddles a chunk boundary gets cut in half.
Neither chunk contains the full thought → retrieval misses it.

Overlap (e.g. 64 chars) duplicates boundary text in adjacent chunks so at least
one chunk always contains the complete sentence.
"""

from __future__ import annotations

import re
from enum import Enum


class ChunkingStrategy(str, Enum):
    """Available text-splitting strategies."""

    FIXED = "fixed"          # Character-count windows with overlap
    SENTENCE = "sentence"    # Group whole sentences up to chunk_size
    PARAGRAPH = "paragraph"  # One paragraph per chunk (merge small ones)


# Rough sentence boundary: period/question/exclamation followed by whitespace.
# Not perfect (Mr. Smith, U.S.A.) but good enough for RAG preprocessing.
_SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    strategy: ChunkingStrategy = ChunkingStrategy.FIXED,
) -> list[str]:
    """
    Split cleaned text into chunks ready for embedding.

    Args:
        text:          Cleaned document text.
        chunk_size:    Target maximum characters per chunk.
        chunk_overlap: Characters repeated between consecutive FIXED chunks.
        strategy:      Which splitting algorithm to use.

    Returns:
        List of non-empty text chunks.
    """
    if not text or not text.strip():
        return []

    # Overlap only applies to the fixed sliding-window strategy.
    if strategy == ChunkingStrategy.FIXED and chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )

    if strategy == ChunkingStrategy.FIXED:
        return _chunk_fixed(text, chunk_size, chunk_overlap)
    if strategy == ChunkingStrategy.SENTENCE:
        return _chunk_by_sentences(text, chunk_size)
    if strategy == ChunkingStrategy.PARAGRAPH:
        return _chunk_by_paragraphs(text, chunk_size)

    raise ValueError(f"Unknown chunking strategy: {strategy}")


def _chunk_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Fixed-size sliding window (most common RAG default).

    Walks the string in steps of (chunk_size - chunk_overlap).
    Simple and deterministic; may split mid-word or mid-sentence.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        # Slide the window back by `overlap` chars so boundary text appears twice.
        start = end - chunk_overlap

    return chunks


def _chunk_by_sentences(text: str, chunk_size: int) -> list[str]:
    """
    Sentence-aware chunking.

    Splits on sentence boundaries, then greedily packs sentences into chunks
    until adding the next sentence would exceed chunk_size.

    Preserves semantic units — a sentence is never cut in half.
    """
    sentences = _SENTENCE_PATTERN.split(text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        # +1 for the space between joined sentences
        added_len = len(sentence) + (1 if current else 0)

        if current and current_len + added_len > chunk_size:
            chunks.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += added_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def _chunk_by_paragraphs(text: str, chunk_size: int) -> list[str]:
    """
    Paragraph-aware chunking.

    Splits on blank lines (\\n\\n). Merges consecutive small paragraphs until
    chunk_size would be exceeded. Best for markdown and structured documents.
    """
    # Split on two or more newlines (paragraph breaks).
    paragraphs = re.split(r"\n{2,}", text.strip())
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        added_len = len(para) + (2 if current else 0)  # \\n\\n separator

        if current and current_len + added_len > chunk_size:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks
