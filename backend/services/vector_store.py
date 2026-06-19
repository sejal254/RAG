"""
vector_store.py — Persist embedding vectors in FAISS and run semantic search.

SEMANTIC SEARCH — finding text by meaning, not keywords
-------------------------------------------------------
Traditional (keyword) search:
  Query: "feline companion"
  Document contains: "domestic cat"
  Result: NO MATCH (no shared words)

Semantic search with embeddings:
  1. Embed the query  → query vector
  2. Compare query vector to every stored chunk vector
  3. Return chunks whose vectors are *closest* in meaning space
  Result: MATCH (vectors are nearby because meanings are similar)

This module handles steps 2–3 using FAISS (Facebook AI Similarity Search).

COSINE SIMILARITY IN THIS MODULE
--------------------------------
We store L2-normalized vectors (see embedding_service.py) and use FAISS
IndexFlatIP (Inner Product). For unit vectors:

    dot_product(a, b) == cosine_similarity(a, b)

Scores near 1.0 = very similar meaning. Scores near 0.0 = unrelated.

FAISS INDEXFLATIP
-----------------
"Flat" = exact search (checks every vector — no approximation).
"IP"   = Inner Product — returns cosine similarity scores when vectors
         are normalized.

For small-to-medium corpora (< 1M chunks), exact search is fast enough.
For larger scale, FAISS offers approximate indexes (IVF, HNSW) that trade
a tiny bit of recall for much faster search.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from backend.models.schemas import SourceChunk
from backend.services.embedding_service import EmbeddingService
from backend.utils.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS-backed vector database with JSON metadata sidecar.

    Stores:
      - index.faiss    → pure numeric vectors (fast similarity search)
      - metadata.json  → original text + source info (returned to the user)

    FAISS only stores numbers; it cannot tell you *what* text a vector came from.
    That's why we keep a parallel metadata list indexed by the same position.
    """

    METADATA_FILE = "metadata.json"

    def __init__(
        self,
        embedding_service: EmbeddingService,
        index_dir: Path | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        settings = get_settings()
        self.index_dir = index_dir or settings.faiss_index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict] = []
        self._load_or_create()

    @property
    def index(self) -> faiss.IndexFlatIP:
        if self._index is None:
            raise RuntimeError("FAISS index is not initialized")
        return self._index

    @property
    def metadata(self) -> list[dict]:
        return self._metadata

    def _index_path(self) -> Path:
        return self.index_dir / "index.faiss"

    def _metadata_path(self) -> Path:
        return self.index_dir / self.METADATA_FILE

    def _load_or_create(self) -> None:
        """
        Load an existing FAISS index from disk, or create a fresh one.

        VECTOR DIMENSIONS must match between the saved index and the embedding
        model. all-MiniLM-L6-v2 → 384 dimensions. If you switch models, delete
        the old index and re-ingest all documents.
        """
        index_path = self._index_path()
        metadata_path = self._metadata_path()
        dim = self.embedding_service.dimension  # 384 for all-MiniLM-L6-v2

        if index_path.exists() and metadata_path.exists():
            logger.info("Loading FAISS index from %s", index_path)
            self._index = faiss.read_index(str(index_path))
            with metadata_path.open("r", encoding="utf-8") as f:
                self._metadata = json.load(f)
        else:
            logger.info("Creating new FAISS index (dim=%d)", dim)
            # IndexFlatIP: exact inner-product search on `dim`-dimensional vectors.
            self._index = faiss.IndexFlatIP(dim)
            self._metadata = []

    def _save(self) -> None:
        """Persist index + metadata so vectors survive server restarts."""
        faiss.write_index(self.index, str(self._index_path()))
        with self._metadata_path().open("w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

    def add_documents(
        self,
        texts: list[str],
        sources: list[str],
        chunk_indices: list[int],
        document_ids: list[str] | None = None,
        tags: list[list[str]] | None = None,
    ) -> int:
        """
        Embed text chunks and store the vectors in FAISS.

        INGESTION PIPELINE (embedding stage):
          text chunks  →  EmbeddingService  →  384-d vectors  →  FAISS index

        WHAT GETS STORED:
          FAISS index:  [[0.12, -0.45, ...], [0.08, 0.33, ...], ...]  (numbers only)
          metadata:     [{"text": "...", "source": "doc.pdf", "chunk_index": 0}, ...]

        The i-th vector in FAISS corresponds to the i-th entry in metadata.
        FAISS assigns internal IDs 0, 1, 2, … as vectors are added.

        Args:
            texts:         Chunk strings from the ingestion pipeline.
            sources:       Filename or label for each chunk.
            chunk_indices: Position of each chunk within its source document.

        Returns:
            Number of vectors added.
        """
        if not texts:
            return 0

        # Step 1: Convert human text → embedding vectors (384 floats each).
        embeddings = self.embedding_service.embed_texts(texts)

        # Step 2: FAISS requires float32 numpy arrays, shape (n_chunks, 384).
        vectors = np.array(embeddings, dtype=np.float32)

        # Step 3: Append vectors to the index (IDs assigned sequentially).
        self.index.add(vectors)

        doc_ids = document_ids or [""] * len(texts)
        tag_list = tags or [[] for _ in texts]

        # Step 4: Store the original text alongside (FAISS can't recover text).
        for text, source, chunk_index, doc_id, doc_tags in zip(
            texts, sources, chunk_indices, doc_ids, tag_list
        ):
            self._metadata.append(
                {
                    "text": text,
                    "source": source,
                    "chunk_index": chunk_index,
                    "document_id": doc_id,
                    "tags": doc_tags,
                }
            )

        self._save()
        logger.info("Added %d vectors to FAISS (total=%d)", len(texts), self.index.ntotal)
        return len(texts)

    def search(
        self,
        query: str,
        top_k: int,
        source_filter: list[str] | None = None,
    ) -> list[SourceChunk]:
        """
        SEMANTIC SEARCH — retrieve the top-k most meaning-similar chunks.

        How it works step by step:
          1. Embed the user's question into the same 384-d space as documents.
          2. FAISS computes cosine similarity (via inner product) between the
             query vector and EVERY stored vector.
          3. Return the k chunks with the highest similarity scores.

        COSINE SIMILARITY scores in the results:
          0.85+  → very strong match (near-paraphrase)
          0.60–0.85 → good match (related content)
          0.40–0.60 → weak match (tangentially related)
          < 0.40 → likely irrelevant

        (Exact thresholds depend on your corpus — tune by experimenting.)

        WHY top_k?
        ----------
        You can't feed an entire library into an LLM prompt. Retrieving the
        5 most relevant chunks gives the LLM focused context without exceeding
        its token limit.

        Args:
            query:  Natural-language question from the user.
            top_k:  How many best-matching chunks to return.

        Returns:
            List of SourceChunk objects, sorted by similarity (best first).
        """
        if self.index.ntotal == 0:
            return []

        # Embed the query — must use the same model as stored documents.
        query_vector = np.array(
            [self.embedding_service.embed_query(query)],
            dtype=np.float32,
        )

        # Over-fetch when filtering so we still return top_k after filter.
        fetch_k = min(top_k * 5, self.index.ntotal) if source_filter else min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, fetch_k)

        results: list[SourceChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._metadata[idx]
            if source_filter and meta["source"] not in source_filter:
                continue
            results.append(
                SourceChunk(
                    text=meta["text"],
                    score=float(score),
                    source=meta["source"],
                    chunk_index=meta["chunk_index"],
                    document_id=meta.get("document_id", ""),
                    search_type="semantic",
                )
            )
            if len(results) >= top_k:
                break
        return results

    def get_stats(self) -> tuple[int, list[str], list[dict]]:
        """Return total chunks, unique sources, and per-document metadata."""
        sources = sorted({m["source"] for m in self._metadata})
        docs: dict[str, dict] = {}
        for m in self._metadata:
            doc_id = m.get("document_id") or m["source"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "document_id": doc_id,
                    "source": m["source"],
                    "chunks": 0,
                    "tags": m.get("tags", []),
                }
            docs[doc_id]["chunks"] += 1
        return len(self._metadata), sources, list(docs.values())

    def clear(self) -> None:
        """Delete all vectors and metadata (fresh start)."""
        dim = self.embedding_service.dimension
        self._index = faiss.IndexFlatIP(dim)
        self._metadata = []
        self._save()
