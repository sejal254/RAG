"""
Lightweight in-process metrics for RAG pipeline monitoring.

PRODUCTION ALTERNATIVES
-----------------------
- Prometheus + Grafana: industry standard for metrics dashboards
- OpenTelemetry: distributed tracing across services
- Datadog / New Relic: hosted APM with LLM-specific dashboards

Interview question: "What metrics do you track for a RAG system?"
Answer: retrieval latency, LLM latency, hit rate@k, token usage, error rate,
        empty-retrieval rate, average similarity score.
"""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class PipelineMetrics:
    """Thread-safe counters and latency sums for the RAG pipeline."""

    request_count: int = 0
    ingest_count: int = 0
    error_count: int = 0
    total_retrieval_ms: float = 0.0
    total_llm_ms: float = 0.0
    retrieval_scores: list[float] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def record_request(self) -> None:
        with self._lock:
            self.request_count += 1

    def record_ingest(self, chunks: int) -> None:
        with self._lock:
            self.ingest_count += chunks

    def record_error(self) -> None:
        with self._lock:
            self.error_count += 1

    def record_retrieval(self, latency_ms: float, scores: list[float]) -> None:
        with self._lock:
            self.total_retrieval_ms += latency_ms
            self.retrieval_scores.extend(scores)

    def record_llm(self, latency_ms: float) -> None:
        with self._lock:
            self.total_llm_ms += latency_ms

    def snapshot(self) -> dict:
        with self._lock:
            n = max(self.request_count, 1)
            scores = self.retrieval_scores
            return {
                "requests": self.request_count,
                "ingested_chunks": self.ingest_count,
                "errors": self.error_count,
                "avg_retrieval_ms": round(self.total_retrieval_ms / n, 2),
                "avg_llm_ms": round(self.total_llm_ms / n, 2),
                "avg_similarity_score": (
                    round(sum(scores) / len(scores), 4) if scores else 0.0
                ),
            }


_metrics = PipelineMetrics()


def get_metrics() -> PipelineMetrics:
    return _metrics


@contextmanager
def timed_stage(stage: str, store: dict[str, float]):
    """Context manager to measure stage latency."""
    start = time.perf_counter()
    yield
    store[f"{stage}_ms"] = round((time.perf_counter() - start) * 1000, 2)
