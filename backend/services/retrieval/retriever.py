"""
Retriever — the retrieval stage of the RAG pipeline.

RETRIEVAL PIPELINE (end-to-end)
-------------------------------
  User Question
       │
       ▼
  Query Rewriting          ← resolve pronouns, expand vague queries
       │
       ▼
  Query Embedding          ← question → 384-d vector (sentence-transformers)
       │
       ▼
  Vector Search (FAISS)    ← find top-k nearest vectors (cosine similarity)
       │                  ← optionally + BM25 (hybrid search)
       ▼
  Metadata Filtering       ← restrict to specific documents/tags
       │
       ▼
  Ranked SourceChunks      ← text + score + source + chunk_index
       │
       ▼
  Context Generation       ← format chunks for LLM prompt

FAISS (Facebook AI Similarity Search)
-------------------------------------
Library for efficient similarity search over dense vectors.

Index types:
  - IndexFlatIP:  exact search, O(n) — what we use (fine for < 1M vectors)
  - IndexIVFFlat: approximate, partitions space into clusters (faster at scale)
  - IndexHNSW:    graph-based ANN, very fast, high recall

APPROXIMATE NEAREST NEIGHBORS (ANN)
-----------------------------------
Exact search compares query to EVERY vector — perfect but slow at scale.
ANN trades tiny accuracy loss for 10–100x speedup by probing only likely regions.

When to switch to ANN:
  - > 100K vectors and latency matters
  - Willing to tune recall vs speed (efSearch, nprobe params)

Interview Q: "Explain FAISS IndexFlat vs IndexIVF."
A: Flat stores all vectors and does brute-force search — exact, simple.
   IVF clusters vectors and searches only the nearest clusters — approximate,
   much faster for large corpora, requires training on data distribution.
"""

from __future__ import annotations

import logging
import time

from backend.models.schemas import SourceChunk
from backend.services.embedding_service import EmbeddingService, get_embedding_service
from backend.services.retrieval.hybrid_search import HybridSearch
from backend.services.retrieval.query_rewriter import QueryRewriter
from backend.services.vector_store import VectorStore
from backend.utils.config import get_settings

logger = logging.getLogger(__name__)


class Retriever:
    """
    Orchestrates query rewriting, embedding, search, and filtering.

    This is the single entry point for all retrieval operations in RAG.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedding_service: EmbeddingService | None = None,
        query_rewriter: QueryRewriter | None = None,
    ) -> None:
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store = vector_store or VectorStore(self.embedding_service)
        self.hybrid_search = HybridSearch(self.vector_store, self.embedding_service)
        self.query_rewriter = query_rewriter or QueryRewriter()
        self.settings = get_settings()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        search_mode: str | None = None,
        source_filter: list[str] | None = None,
        history: str = "",
        rewrite: bool | None = None,
        llm_service=None,
    ) -> tuple[list[SourceChunk], str, float]:
        """
        Full retrieval pipeline.

        Returns:
            (chunks, rewritten_query, latency_ms)

        Example:
            chunks, rewritten, ms = retriever.retrieve(
                "What about its revenue?",
                top_k=5,
                history="User: Tell me about Acme Corp\\nAssistant: Acme is a tech company.",
            )
            # rewritten ≈ "Acme Corp revenue"
            # chunks[0].score ≈ 0.82 (cosine similarity or RRF score)
        """
        k = top_k or self.settings.top_k
        mode = search_mode or self.settings.search_mode
        should_rewrite = rewrite if rewrite is not None else self.settings.enable_query_rewrite

        start = time.perf_counter()

        # Stage 1: Query rewriting
        rewritten = question
        if should_rewrite:
            rewritten = self.query_rewriter.rewrite(
                question, history=history, llm_service=llm_service
            )

        # Stage 2 & 3: Embed query + search (handled inside hybrid_search / vector_store)
        logger.info(
            "Retrieval: mode=%s top_k=%d query=%r rewritten=%r filter=%s",
            mode, k, question[:80], rewritten[:80], source_filter,
        )

        chunks = self.hybrid_search.search(
            query=rewritten,
            top_k=k,
            mode=mode,
            source_filter=source_filter,
        )

        # Apply similarity threshold (filter low-confidence results)
        threshold = self.settings.similarity_threshold
        if threshold > 0 and mode == "semantic":
            chunks = [c for c in chunks if c.score >= threshold]

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "Retrieved %d chunks in %.1fms (top score=%.3f)",
            len(chunks),
            latency_ms,
            chunks[0].score if chunks else 0.0,
        )
        return chunks, rewritten, latency_ms

    def index_chunks(
        self,
        chunks: list[str],
        source: str,
        document_id: str = "",
        tags: list[str] | None = None,
    ) -> int:
        """
        Embed chunks, store in FAISS, and update BM25 index.

        MULTI-DOCUMENT SUPPORT
        ----------------------
        Each document gets a unique document_id. Multiple files can coexist
        in the same FAISS index. source_filter at query time restricts
        retrieval to specific documents.
        """
        added = self.vector_store.add_documents(
            texts=chunks,
            sources=[source] * len(chunks),
            chunk_indices=list(range(len(chunks))),
            document_ids=[document_id] * len(chunks),
            tags=[tags or []] * len(chunks),
        )
        self.hybrid_search.add_to_bm25(chunks)
        return added

    def get_document_info(self) -> tuple[int, list[str], list[dict]]:
        return self.vector_store.get_stats()

    def clear(self) -> None:
        self.vector_store.clear()
        self.hybrid_search.clear()
