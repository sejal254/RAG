from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    EvaluationRequest,
    EvaluationResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    UploadResponse,
)
from backend.services.rag_service import get_rag_service
from backend.utils.monitoring import get_metrics

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    rag = get_rag_service()
    total_chunks, sources, _ = rag.get_document_info()
    return HealthResponse(
        status="ok",
        documents_indexed=len(sources),
        chunks_indexed=total_chunks,
        metrics=get_metrics().snapshot(),
    )


@router.get("/metrics")
def metrics() -> dict:
    """Pipeline metrics for monitoring dashboards."""
    return get_metrics().snapshot()


@router.get("/documents", response_model=DocumentInfo)
def list_documents() -> DocumentInfo:
    rag = get_rag_service()
    total_chunks, sources, documents = rag.get_document_info()
    return DocumentInfo(
        total_chunks=total_chunks,
        sources=sources,
        documents=documents,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_text(payload: IngestRequest) -> IngestResponse:
    rag = get_rag_service()
    try:
        added, doc_id = rag.ingest_text(
            payload.text,
            payload.source,
            tags=payload.tags,
            document_id=payload.document_id,
        )
    except Exception as exc:
        logger.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    total_chunks, _, _ = rag.get_document_info()
    return IngestResponse(
        message="Text ingested successfully",
        chunks_added=added,
        total_chunks=total_chunks,
        document_id=doc_id,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    rag = get_rag_service()
    try:
        added, doc_id = rag.ingest_file(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    total_chunks, _, _ = rag.get_document_info()
    return UploadResponse(
        message="File uploaded and indexed",
        filename=file.filename,
        chunks_added=added,
        total_chunks=total_chunks,
        document_id=doc_id,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    rag = get_rag_service()
    try:
        return rag.query(
            question=payload.question,
            top_k=payload.top_k,
            session_id=payload.session_id,
            search_mode=payload.search_mode,
            source_filter=payload.source_filter,
            rewrite_query=payload.rewrite_query,
        )
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate_retrieval(payload: EvaluationRequest) -> EvaluationResponse:
    """Evaluate retrieval accuracy against labeled QA pairs."""
    if len(payload.questions) != len(payload.expected_sources):
        raise HTTPException(
            status_code=400,
            detail="questions and expected_sources must have the same length",
        )
    rag = get_rag_service()
    result = rag.evaluate_retrieval(
        payload.questions,
        payload.expected_sources,
        top_k=payload.top_k,
    )
    return EvaluationResponse(**result)


@router.delete("/documents")
def clear_documents() -> dict[str, str]:
    rag = get_rag_service()
    rag.clear_index()
    return {"message": "All documents cleared from the index"}
