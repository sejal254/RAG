"""
semantic_search.py — High-level semantic search orchestration.

This module ties together embeddings (meaning vectors) and FAISS (fast lookup)
into the retrieval step of RAG.

SEMANTIC SEARCH vs KEYWORD SEARCH
---------------------------------
Keyword (BM25 / grep):
  - Matches exact tokens: "car" won't find "automobile"
  - Fast, interpretable, no ML model needed
  - Fails on paraphrases and synonyms

Semantic (embedding + vector similarity):
  - Matches meaning: "car" WILL find "automobile", "vehicle", "sedan"
  - Requires an embedding model (sentence-transformers)
  - Slightly slower at ingest (must embed every chunk)
  - Much better for natural-language questions

TYPICAL RAG RETRIEVAL FLOW
--------------------------
  User question
       │
       ▼
  embed_query()          ← question becomes a 384-d vector
       │
       ▼
  FAISS search (top_k)   ← find closest chunk vectors (cosine similarity)
       │
       ▼
  Return chunk texts     ← feed as context to the LLM
"""

from __future__ import annotations

import logging

from backend.models.schemas import SourceChunk
from backend.services.embedding_service import EmbeddingService, get_embedding_service
from backend.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class SemanticSearch:
    """
    Retrieves document chunks by semantic similarity to a query.

    Wraps VectorStore with a clearer API focused on the search use case.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store = vector_store or VectorStore(self.embedding_service)

    @property
    def dimension(self) -> int:
        """
        VECTOR DIMENSIONS of the embedding model in use.

        all-MiniLM-L6-v2 → 384. Every chunk and every query is represented
        as a point in 384-dimensional space before similarity is computed.
        """
        return self.embedding_service.dimension

    def index_chunks(
        self,
        chunks: list[str],
        source: str,
    ) -> int:
        """
        Embed and store a list of text chunks for later semantic search.

        WHAT ARE EMBEDDINGS? (indexing perspective)
        -------------------------------------------
        Each chunk is converted from words → numbers. Those numbers are stored
        in FAISS so we can later ask: "which stored vectors are closest to
        my question's vector?"

        Args:
            chunks: Text pieces from the ingestion pipeline.
            source: Document name or identifier.

        Returns:
            Number of chunks indexed.
        """
        if not chunks:
            return 0

        return self.vector_store.add_documents(
            texts=chunks,
            sources=[source] * len(chunks),
            chunk_indices=list(range(len(chunks))),
        )

    def search(self, query: str, top_k: int = 5) -> list[SourceChunk]:
        """
        Run semantic search: find chunks whose *meaning* best matches the query.

        SEMANTIC SEARCH (step by step):
          1. Query text → embedding vector (384 numbers capturing meaning)
          2. Compare query vector to all stored chunk vectors
          3. Rank by COSINE SIMILARITY (angle between vectors in meaning space)
          4. Return top_k highest-scoring chunks with their original text

        The score on each SourceChunk is cosine similarity:
          - 1.0 = identical meaning direction
          - 0.0 = unrelated
        """
        logger.debug("Semantic search: query=%r top_k=%d", query[:80], top_k)
        return self.vector_store.search(query, top_k=top_k)

    def explain_similarity(self, query: str, chunk_text: str) -> dict:
        """
        Educational helper: show the cosine similarity between a query and a chunk.

        Useful for learning/debugging — not used in the main retrieval path.
        """
        query_vec = self.embedding_service.embed_query(query)
        chunk_vec = self.embedding_service.embed_texts([chunk_text])[0]

        # Cosine similarity = dot product when vectors are L2-normalized.
        score = sum(a * b for a, b in zip(query_vec, chunk_vec))

        return {
            "query": query,
            "chunk_preview": chunk_text[:200],
            "cosine_similarity": round(score, 4),
            "vector_dimension": len(query_vec),
            "interpretation": (
                "strong match" if score > 0.7
                else "moderate match" if score > 0.5
                else "weak match"
            ),
        }
