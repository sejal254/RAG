"""
embedding_service.py — Convert text into dense vector representations (embeddings).

WHAT ARE EMBEDDINGS?
--------------------
An embedding is a fixed-length list of numbers (a *vector*) that represents the
*meaning* of a piece of text. Similar meanings → similar vectors.

  "The cat sat on the mat"  →  [0.12, -0.45, 0.88, ..., 0.03]   (384 numbers)
  "A kitten rested on a rug" →  [0.11, -0.43, 0.86, ..., 0.05]   (very close!)
  "Stock prices fell today"  →  [-0.67, 0.22, -0.11, ..., 0.91]  (far away)

Traditional search matches *exact keywords* ("cat" ≠ "kitten").
Embedding search matches *semantic meaning* ("cat" ≈ "kitten").

HOW IT WORKS (high level)
-------------------------
1. A pre-trained neural network (here: sentence-transformers) reads your text.
2. The network's final hidden layer is pooled into one vector per sentence.
3. That vector captures topic, sentiment, and relationships learned from
   millions of text examples during training.

MODEL: all-MiniLM-L6-v2
-----------------------
  - Architecture: MiniLM (distilled BERT — smaller and faster than full BERT)
  - Output dimension: 384 floats per text chunk
  - Speed: ~14,000 sentences/sec on GPU; fast enough on CPU for prototyping
  - Quality: Strong baseline for semantic similarity and retrieval tasks

See vector_store.py for how these vectors are stored (FAISS) and searched.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.utils.config import get_settings

logger = logging.getLogger(__name__)

# Default model — 384-dimensional embeddings, good speed/quality tradeoff.
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingService:
    """
    Wraps sentence-transformers to turn text chunks into embedding vectors.

    This is the bridge between human-readable text and math that FAISS can search.
    """

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model or DEFAULT_MODEL

        logger.info("Loading embedding model: %s", self.model_name)
        # SentenceTransformer downloads the model on first run (~80 MB for MiniLM).
        self._model = SentenceTransformer(self.model_name)

    @property
    def dimension(self) -> int:
        """
        VECTOR DIMENSIONS — how many numbers describe each piece of text?

        all-MiniLM-L6-v2 produces **384-dimensional** vectors. Each dimension is
        a float (e.g. 0.12, -0.45) capturing some learned aspect of meaning.

        Think of it like GPS coordinates, but in 384-dimensional space:
          - 2D: (latitude, longitude) pinpoints a location on Earth
          - 384D: (d₀, d₁, …, d₃₈₃) pinpoints a location in "meaning space"

        More dimensions can capture finer distinctions, but also require more
        storage and compute. 384 is a practical sweet spot for retrieval.

        FAISS requires every stored vector to have the *same* dimension — you
        cannot mix vectors from different models in one index.
        """
        return self._model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Convert a batch of text chunks into embedding vectors.

        WHAT ARE EMBEDDINGS? (applied here)
        -----------------------------------
        Each input string becomes one vector. If you pass 10 chunks, you get
        10 vectors back — each a list of 384 floats.

        Example (simplified to 3 dimensions for readability):
          "machine learning" → [0.8, 0.1, 0.3]
          "deep learning"    → [0.7, 0.2, 0.4]   ← close to above (related topic)
          "banana bread"     → [0.1, 0.9, 0.1]   ← far away (different topic)

        WHY BATCH?
        ----------
        Encoding multiple texts at once is faster than one-by-one because
        the GPU/CPU can parallelize matrix operations across the batch.

        NORMALIZE_EMBEDDINGS=True
        -------------------------
        Each vector is scaled to unit length (magnitude = 1). This is crucial
        because we use FAISS IndexFlatIP (inner product). For unit vectors:

            inner_product(A, B) == cosine_similarity(A, B)

        See vector_store.py search() for why cosine similarity matters.
        """
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2-normalize → enables cosine via dot product
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single search query using the *same model* as document chunks.

        SEMANTIC SEARCH requires symmetric embedding:
          - Documents were embedded with this model at ingest time.
          - The query must be embedded the same way at search time.
          - If you change models, you must re-embed all stored documents.

        The resulting 384-d vector lives in the same "meaning space" as your
        indexed chunks, so FAISS can measure how close the query is to each chunk.
        """
        return self.embed_texts([query])[0]

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute COSINE SIMILARITY between two texts (educational helper).

        COSINE SIMILARITY — measuring how alike two vectors are
        --------------------------------------------------------
        Formula:  cos(θ) = (A · B) / (||A|| × ||B||)

        Because our vectors are L2-normalized (||A|| = ||B|| = 1), this
        simplifies to the dot product: A · B.

        Score range:
          +1.0 → identical direction (same meaning)
           0.0 → orthogonal (unrelated)
          -1.0 → opposite direction (rare for text embeddings)

        Example scores with all-MiniLM-L6-v2:
          similarity("dog", "puppy")     ≈ 0.85  (high — similar meaning)
          similarity("dog", "automobile") ≈ 0.20  (low — different topics)

        This method is useful for debugging and learning; the main search path
        uses FAISS batch search in VectorStore.search() instead.
        """
        vectors = np.array(self.embed_texts([text_a, text_b]), dtype=np.float32)
        # Dot product of two unit vectors == cosine similarity.
        return float(np.dot(vectors[0], vectors[1]))


@lru_cache
def get_embedding_service() -> EmbeddingService:
    """Singleton — load the ~80 MB model once, reuse across all requests."""
    return EmbeddingService()
