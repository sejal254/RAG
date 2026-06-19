"""
Hybrid search — combine semantic (dense) and keyword (sparse) retrieval.

CONCEPT
-------
Semantic search finds meaning ("automobile" matches "car").
Keyword search (BM25) finds exact terms ("GPT-4" matches "GPT-4" exactly).

Hybrid = best of both. Critical for:
  - Proper nouns, acronyms, product codes (BM25 wins)
  - Paraphrased questions (semantic wins)

SIMILARITY SEARCH vs KEYWORD SEARCH
------------------------------------
| Method   | Strength                          | Weakness                    |
|----------|-----------------------------------|-----------------------------|
| Semantic | Synonyms, paraphrases             | Misses exact rare tokens    |
| BM25     | Exact keyword matches, rare terms | Misses semantic similarity  |
| Hybrid   | Combines both via score fusion    | More complex, slower ingest |

SCORE FUSION — Reciprocal Rank Fusion (RRF)
--------------------------------------------
Instead of adding incompatible scores (cosine 0–1 vs BM25 unbounded),
RRF merges *rankings*:

  RRF_score(d) = Σ  1 / (k + rank_i(d))    for each retriever i

Example: doc A ranks #1 in semantic and #3 in BM25 → high fused score.
         doc B ranks #10 in both → low fused score.

Alternatives:
  - Weighted linear combination (requires score normalization)
  - Cross-encoder reranking (slow but most accurate)
  - Elasticsearch hybrid (dense + sparse in one index)

Interview Q: "When would you use hybrid search over pure semantic?"
A: When corpus has many proper nouns, IDs, legal citations, or technical
   terms that embeddings handle poorly. Also when users query with exact phrases.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.models.schemas import SourceChunk
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorStore
from backend.utils.config import get_settings

logger = logging.getLogger(__name__)

RRF_K = 60  # Standard RRF constant — dampens impact of low ranks


class HybridSearch:
    """
    Combines FAISS semantic search with BM25 keyword search via RRF.

    BM25 index is rebuilt whenever documents are added (in-memory + persisted).
    """

    BM25_FILE = "bm25_corpus.json"

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._load_bm25()

    def _bm25_path(self) -> Path:
        return self.vector_store.index_dir / self.BM25_FILE

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _load_bm25(self) -> None:
        path = self._bm25_path()
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                self._tokenized_corpus = json.load(f)
            if self._tokenized_corpus:
                self._bm25 = BM25Okapi(self._tokenized_corpus)
                logger.info("Loaded BM25 corpus (%d docs)", len(self._tokenized_corpus))

    def _save_bm25(self) -> None:
        with self._bm25_path().open("w", encoding="utf-8") as f:
            json.dump(self._tokenized_corpus, f)

    def add_to_bm25(self, texts: list[str]) -> None:
        """Add new chunks to the BM25 corpus (called after FAISS ingest)."""
        for text in texts:
            self._tokenized_corpus.append(self._tokenize(text))
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        self._save_bm25()

    def clear(self) -> None:
        self._tokenized_corpus = []
        self._bm25 = None
        if self._bm25_path().exists():
            self._bm25_path().unlink()

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self._bm25 or not self._tokenized_corpus:
            return []
        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, score) for idx, score in ranked[:top_k] if score > 0]

    @staticmethod
    def _reciprocal_rank_fusion(
        rankings: list[list[int]],
        k: int = RRF_K,
    ) -> list[tuple[int, float]]:
        """
        Merge multiple ranked lists using Reciprocal Rank Fusion.

        Example:
          semantic ranks: [doc_2, doc_0, doc_5]  (indices)
          bm25 ranks:     [doc_0, doc_2, doc_8]
          → fused ranking favors docs appearing high in BOTH lists
        """
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, doc_idx in enumerate(ranking):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        source_filter: list[str] | None = None,
        semantic_weight: float | None = None,
    ) -> list[SourceChunk]:
        """
        Run hybrid, semantic-only, or keyword-only search.

        Args:
            query:           Search query (ideally rewritten).
            top_k:           Number of results to return.
            mode:            "hybrid", "semantic", or "keyword".
            source_filter:   Restrict to specific document sources (metadata filter).
            semantic_weight: Weight for semantic in hybrid (0–1); rest goes to BM25.

        Returns:
            SourceChunk list with fused similarity scores.
        """
        settings = get_settings()
        weight = semantic_weight if semantic_weight is not None else settings.hybrid_semantic_weight
        fetch_k = top_k * 3  # Over-fetch before filtering/fusion

        semantic_results = self.vector_store.search(
            query, top_k=fetch_k, source_filter=source_filter
        )
        for r in semantic_results:
            r.search_type = "semantic"

        if mode == "semantic":
            return semantic_results[:top_k]

        bm25_raw = self._bm25_search(query, top_k=fetch_k)
        bm25_results = self._build_bm25_chunks(bm25_raw, source_filter)

        if mode == "keyword":
            return bm25_results[:top_k]

        # Hybrid: fuse rankings via RRF
        semantic_ranking = self._indices_from_chunks(semantic_results)
        bm25_ranking = [idx for idx, _ in bm25_raw]
        fused = self._reciprocal_rank_fusion([semantic_ranking, bm25_ranking])

        chunk_map = {i: c for i, c in self._all_chunks_indexed(source_filter).items()}
        results: list[SourceChunk] = []
        for idx, rrf_score in fused[:top_k]:
            if idx in chunk_map:
                chunk = chunk_map[idx]
                chunk.score = rrf_score
                chunk.search_type = "hybrid"
                results.append(chunk)
        return results

    def _build_bm25_chunks(
        self,
        bm25_raw: list[tuple[int, float]],
        source_filter: list[str] | None,
    ) -> list[SourceChunk]:
        results = []
        for idx, score in bm25_raw:
            if idx >= len(self.vector_store.metadata):
                continue
            meta = self.vector_store.metadata[idx]
            if source_filter and meta["source"] not in source_filter:
                continue
            results.append(SourceChunk(
                text=meta["text"],
                score=float(score),
                source=meta["source"],
                chunk_index=meta["chunk_index"],
                document_id=meta.get("document_id", ""),
                search_type="keyword",
            ))
        return results

    def _indices_from_chunks(self, chunks: list[SourceChunk]) -> list[int]:
        indices = []
        for chunk in chunks:
            for i, meta in enumerate(self.vector_store.metadata):
                if (
                    meta["text"] == chunk.text
                    and meta["source"] == chunk.source
                    and meta["chunk_index"] == chunk.chunk_index
                ):
                    indices.append(i)
                    break
        return indices

    def _all_chunks_indexed(
        self, source_filter: list[str] | None
    ) -> dict[int, SourceChunk]:
        result = {}
        for i, meta in enumerate(self.vector_store.metadata):
            if source_filter and meta["source"] not in source_filter:
                continue
            result[i] = SourceChunk(
                text=meta["text"],
                score=0.0,
                source=meta["source"],
                chunk_index=meta["chunk_index"],
                document_id=meta.get("document_id", ""),
            )
        return result
