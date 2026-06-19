"""
RAGService — complete Retrieval-Augmented Generation pipeline.

COMPLETE RAG PIPELINE
---------------------
  1. Document Upload     → PDF/TXT/DOCX bytes
  2. Chunking            → overlapping text pieces
  3. Embedding           → 384-d vectors (sentence-transformers)
  4. Vector Storage      → FAISS + BM25 index
  5. User Question       → natural language query
  6. Query Rewriting     → standalone search query (optional)
  7. Retrieval           → top-k chunks by hybrid search
  8. Context Generation  → format chunks for LLM
  9. LLM Response        → grounded answer with citations

WHY RAG REDUCES HALLUCINATIONS
------------------------------
Pure LLM: answers from training data → may invent facts.
RAG: retrieves real documents first → instructs LLM to use ONLY those docs.
Still not perfect — LLM may misread context or ignore it — but much better.

LIMITATIONS OF RAG
------------------
  - Retrieval quality ceiling: garbage in → garbage out
  - Chunk boundaries may split relevant info across chunks
  - Cannot answer questions outside indexed documents
  - Latency: embed + search + LLM = 1–5 seconds per query
  - Scanned PDFs need OCR (not included)
  - No real-time data unless re-indexed

PRODUCTION CONSIDERATIONS
-------------------------
  - Async ingestion queue for large uploads
  - Per-tenant index isolation
  - Rate limiting and auth on /chat
  - Evaluation harness (hit rate@k, faithfulness)
  - Monitoring: retrieval scores, latency, empty results rate
  - Index versioning when embedding model changes
"""

from __future__ import annotations

import logging
import time
import uuid
from functools import lru_cache

from backend.models.schemas import ChatResponse, SourceChunk
from backend.services.document_service import DocumentService
from backend.services.embedding_service import get_embedding_service
from backend.services.llm_service import get_llm_service
from backend.services.memory.conversation_memory import ConversationMemory
from backend.services.prompts.templates import PromptTemplates
from backend.services.retrieval.retriever import Retriever
from backend.utils.config import get_settings
from backend.utils.monitoring import get_metrics, timed_stage

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates the full RAG pipeline from ingest to answer."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.document_service = DocumentService()
        self.embedding_service = get_embedding_service()
        self.retriever = Retriever(embedding_service=self.embedding_service)
        self.llm_service = get_llm_service()
        self.memory = ConversationMemory()
        self.metrics = get_metrics()

    def ingest_text(
        self,
        text: str,
        source: str,
        tags: list[str] | None = None,
        document_id: str | None = None,
    ) -> tuple[int, str]:
        doc_id = document_id or str(uuid.uuid4())
        chunks = self.document_service.chunk_text(text)
        if not chunks:
            return 0, doc_id

        added = self.retriever.index_chunks(
            chunks, source=source, document_id=doc_id, tags=tags
        )
        self.metrics.record_ingest(added)
        logger.info("Ingested %d chunks | source=%s doc_id=%s", added, source, doc_id)
        return added, doc_id

    def ingest_file(
        self,
        filename: str,
        content: bytes,
        tags: list[str] | None = None,
    ) -> tuple[int, str]:
        doc_id = str(uuid.uuid4())
        chunks = self.document_service.ingest(filename, content)
        if not chunks:
            return 0, doc_id

        added = self.retriever.index_chunks(
            chunks, source=filename, document_id=doc_id, tags=tags
        )
        self.metrics.record_ingest(added)
        logger.info("Ingested %d chunks | file=%s doc_id=%s", added, filename, doc_id)
        return added, doc_id

    def query(
        self,
        question: str,
        top_k: int | None = None,
        session_id: str | None = None,
        search_mode: str | None = None,
        source_filter: list[str] | None = None,
        rewrite_query: bool | None = None,
    ) -> ChatResponse:
        """
        Full RAG query pipeline with timing, memory, and citations.

        Example flow:
          question="What was revenue growth?"
          → rewrite (if follow-up)
          → hybrid search top_k=5
          → build context from chunks
          → LLM generate with citations
          → return answer + sources + latency breakdown
        """
        self.metrics.record_request()
        latency: dict[str, float] = {}
        session_id = self.memory.get_or_create(session_id)
        history = self.memory.get_history_text(session_id)

        try:
            # Stage 1–3: Rewrite + Embed + Retrieve
            with timed_stage("retrieval", latency):
                chunks, rewritten, retrieval_ms = self.retriever.retrieve(
                    question=question,
                    top_k=top_k,
                    search_mode=search_mode,
                    source_filter=source_filter,
                    history=history,
                    rewrite=rewrite_query,
                    llm_service=self.llm_service,
                )
            latency["retrieval_ms"] = retrieval_ms
            self.metrics.record_retrieval(retrieval_ms, [c.score for c in chunks])

            if not chunks:
                answer = (
                    "No relevant documents found. "
                    "Upload documents or try rephrasing your question."
                )
                return ChatResponse(
                    answer=answer,
                    sources=[],
                    session_id=session_id,
                    rewritten_query=rewritten,
                    pipeline_latency_ms=latency,
                )

            # Stage 4: Context generation
            with timed_stage("context", latency):
                context = PromptTemplates.format_context(
                    [{"source": c.source, "chunk_index": c.chunk_index, "text": c.text}
                     for c in chunks]
                )

            # Stage 5: LLM generation
            with timed_stage("llm", latency):
                answer = self.llm_service.generate(
                    question=question,
                    context=context,
                    conversation_history=history,
                )
            latency["llm_ms"] = latency.get("llm_ms", 0)
            self.metrics.record_llm(latency.get("llm_ms", 0))

            # Stage 6: Extract citations from answer
            citations = PromptTemplates.extract_citations(answer)

            # Stage 7: Store conversation turn
            self.memory.add_turn(session_id, question, answer)

            return ChatResponse(
                answer=answer,
                sources=chunks,
                citations=citations,
                session_id=session_id,
                rewritten_query=rewritten if rewritten != question else None,
                pipeline_latency_ms=latency,
            )

        except Exception:
            self.metrics.record_error()
            logger.exception("RAG query failed")
            raise

    def get_document_info(self) -> tuple[int, list[str], list[dict]]:
        return self.retriever.get_document_info()

    def clear_index(self) -> None:
        self.retriever.clear()
        logger.info("Index cleared")

    def evaluate_retrieval(
        self,
        questions: list[str],
        expected_sources: list[list[str]],
        top_k: int = 5,
    ) -> dict:
        """Run retrieval evaluation against ground-truth QA pairs."""
        from backend.services.evaluation.metrics import RAGEvaluator
        evaluator = RAGEvaluator(self.retriever)
        return evaluator.evaluate(questions, expected_sources, top_k=top_k)


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()
