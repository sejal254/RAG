from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.schemas import ChatResponse, SourceChunk


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_rag():
    with patch("backend.api.routes.get_rag_service") as mock_get:
        service = MagicMock()
        service.get_document_info.return_value = (10, ["doc1.txt"], [])
        service.ingest_text.return_value = (2, "doc-uuid-123")
        service.ingest_file.return_value = (3, "doc-uuid-456")
        service.query.return_value = ChatResponse(
            answer="Test answer [Source: doc1.txt]",
            sources=[SourceChunk(
                text="chunk", score=0.9, source="doc1.txt", chunk_index=0
            )],
            citations=["doc1.txt"],
            session_id="session-123",
        )
        mock_get.return_value = service
        yield service


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health_check(client, mock_rag):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["chunks_indexed"] == 10


def test_ingest_text(client, mock_rag):
    response = client.post(
        "/api/v1/ingest",
        json={"text": "Hello world " * 50, "source": "test"},
    )
    assert response.status_code == 200
    assert response.json()["document_id"] == "doc-uuid-123"


def test_chat(client, mock_rag):
    response = client.post(
        "/api/v1/chat",
        json={"question": "What is this about?", "session_id": "abc"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Test answer [Source: doc1.txt]"
    assert data["citations"] == ["doc1.txt"]
