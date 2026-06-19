"""
RAG evaluation metrics — measure retrieval quality objectively.

WHY EVALUATION MATTERS
-----------------------
RAG fails silently: bad retrieval → confident wrong answers.
Metrics let you tune chunk_size, top_k, search mode with data — not guesswork.

KEY METRICS
-----------
Hit Rate@k:  Did at least one relevant doc appear in top-k results?
MRR:         Mean Reciprocal Rank — how high was the first relevant result?
Precision@k: What fraction of top-k results were relevant?

Interview Q: "How do you evaluate a RAG system?"
A: Retrieval metrics (hit@k, MRR) on labeled QA pairs, plus end-to-end
   metrics like RAGAS (faithfulness, answer relevance, context precision).
   A/B test prompt and retrieval changes against a golden dataset.

PRODUCTION SKILLS DEMONSTRATED
------------------------------
  - Data-driven iteration (not just "it seems to work")
  - Regression detection when changing chunk size or embedding model
  - SLA monitoring via automated eval pipelines in CI
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from backend.models.schemas import SourceChunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    hit_rate_at_k: float
    mrr: float
    precision_at_k: float
    details: list[dict]


class RAGEvaluator:
    """Evaluate retrieval accuracy against ground-truth source labels."""

    def __init__(self, retriever) -> None:
        self.retriever = retriever

    def evaluate(
        self,
        questions: list[str],
        expected_sources: list[list[str]],
        top_k: int = 5,
    ) -> dict:
        """
        Run evaluation over a labeled dataset.

        Example:
          questions = ["What is the revenue?", "Who is the CEO?"]
          expected_sources = [["annual_report.pdf"], ["annual_report.pdf"]]

          hit_rate@5 = 1.0  (both questions found correct doc in top 5)
          mrr = 1.0         (correct doc was rank 1 both times)
        """
        hits = 0
        reciprocal_ranks: list[float] = []
        precisions: list[float] = []
        details = []

        for question, expected in zip(questions, expected_sources):
            chunks, rewritten, ms = self.retriever.retrieve(question, top_k=top_k)
            retrieved_sources = [c.source for c in chunks]

            hit = any(src in retrieved_sources for src in expected)
            if hit:
                hits += 1

            rr = 0.0
            for rank, src in enumerate(retrieved_sources, start=1):
                if src in expected:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

            relevant_in_k = sum(1 for s in retrieved_sources if s in expected)
            precisions.append(relevant_in_k / max(len(chunks), 1))

            details.append({
                "question": question,
                "rewritten": rewritten,
                "expected": expected,
                "retrieved": retrieved_sources,
                "hit": hit,
                "reciprocal_rank": round(rr, 4),
                "latency_ms": ms,
            })

        n = len(questions)
        metrics = RetrievalMetrics(
            hit_rate_at_k=round(hits / n, 4) if n else 0.0,
            mrr=round(sum(reciprocal_ranks) / n, 4) if n else 0.0,
            precision_at_k=round(sum(precisions) / n, 4) if n else 0.0,
            details=details,
        )
        logger.info(
            "Eval: hit@%d=%.2f mrr=%.2f precision@%d=%.2f",
            top_k, metrics.hit_rate_at_k, metrics.mrr, top_k, metrics.precision_at_k,
        )
        return {
            "hit_rate_at_k": metrics.hit_rate_at_k,
            "mrr": metrics.mrr,
            "precision_at_k": metrics.precision_at_k,
            "details": metrics.details,
        }
