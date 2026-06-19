"""Tests for semantic embeddings and FAISS vector storage."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend.services.embedding_service import DEFAULT_MODEL, EmbeddingService
from backend.services.semantic_search import SemanticSearch
from backend.services.vector_store import VectorStore


@pytest.fixture
def mock_embeddings():
    """Return deterministic 384-d unit vectors keyed by text content."""
    dim = 384

    def fake_encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True):
        vecs = []
        for text in texts:
            rng = np.random.default_rng(hash(text) % (2**32))
            v = rng.standard_normal(dim).astype(np.float32)
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.stack(vecs)

    return fake_encode


@pytest.fixture
def embedding_service(mock_embeddings, tmp_path, monkeypatch):
    """EmbeddingService with mocked SentenceTransformer."""
    monkeypatch.setenv("FAISS_INDEX_PATH", str(tmp_path / "faiss_index"))

    with patch("backend.services.embedding_service.SentenceTransformer") as mock_cls:
        mock_model = MagicMock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_model.encode.side_effect = mock_embeddings
        mock_cls.return_value = mock_model

        service = EmbeddingService(model_name=DEFAULT_MODEL)
        yield service


@pytest.fixture
def vector_store(embedding_service, tmp_path):
    store = VectorStore(embedding_service, index_dir=tmp_path / "faiss_index")
    yield store
    store.clear()


class TestEmbeddingService:
    def test_default_model_is_minilm(self):
        assert DEFAULT_MODEL == "all-MiniLM-L6-v2"

    def test_dimension_is_384(self, embedding_service):
        assert embedding_service.dimension == 384

    def test_embed_texts_returns_correct_shape(self, embedding_service):
        vectors = embedding_service.embed_texts(["hello", "world"])
        assert len(vectors) == 2
        assert len(vectors[0]) == 384

    def test_embed_query_returns_single_vector(self, embedding_service):
        vec = embedding_service.embed_query("what is RAG?")
        assert len(vec) == 384

    def test_similarity_identical_text_is_high(self, embedding_service):
        score = embedding_service.similarity("machine learning", "machine learning")
        assert score == pytest.approx(1.0, abs=0.01)

    def test_empty_batch_returns_empty(self, embedding_service):
        assert embedding_service.embed_texts([]) == []


class TestVectorStore:
    def test_add_and_search(self, vector_store):
        texts = [
            "Python is a programming language.",
            "Cats are popular pets.",
            "Machine learning uses neural networks.",
        ]
        added = vector_store.add_documents(
            texts=texts,
            sources=["doc.txt"] * 3,
            chunk_indices=[0, 1, 2],
        )
        assert added == 3
        assert vector_store.index.ntotal == 3

        results = vector_store.search("programming in Python", top_k=2)
        assert len(results) == 2
        assert all(isinstance(r.score, float) for r in results)

    def test_search_empty_index(self, vector_store):
        assert vector_store.search("anything", top_k=5) == []

    def test_persistence(self, embedding_service, tmp_path):
        index_dir = tmp_path / "persist_test"
        store1 = VectorStore(embedding_service, index_dir=index_dir)
        store1.add_documents(
            texts=["persistent chunk"],
            sources=["test.txt"],
            chunk_indices=[0],
        )

        store2 = VectorStore(embedding_service, index_dir=index_dir)
        assert store2.index.ntotal == 1
        assert store2.metadata[0]["text"] == "persistent chunk"


class TestSemanticSearch:
    def test_index_and_search(self, embedding_service, tmp_path):
        search = SemanticSearch(
            vector_store=VectorStore(embedding_service, tmp_path / "semantic"),
        )
        count = search.index_chunks(
            ["Embeddings capture semantic meaning.", "FAISS enables fast vector search."],
            source="notes.txt",
        )
        assert count == 2

        results = search.search("what are embeddings?", top_k=1)
        assert len(results) == 1
        assert results[0].source == "notes.txt"

    def test_explain_similarity(self, embedding_service, tmp_path):
        search = SemanticSearch(
            vector_store=VectorStore(embedding_service, tmp_path / "explain"),
        )
        info = search.explain_similarity("dog", "puppy")
        assert info["vector_dimension"] == 384
        assert "cosine_similarity" in info
        assert info["interpretation"] in ("strong match", "moderate match", "weak match")
