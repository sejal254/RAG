"""Tests for retrieval evaluation metrics."""

from unittest.mock import MagicMock

from backend.services.evaluation.metrics import RAGEvaluator


def test_perfect_retrieval():
    retriever = MagicMock()
    retriever.retrieve.return_value = (
        [MagicMock(source="report.pdf", score=0.9)],
        "report.pdf revenue",
        10.0,
    )
    evaluator = RAGEvaluator(retriever)
    result = evaluator.evaluate(
        questions=["What is revenue?"],
        expected_sources=[["report.pdf"]],
        top_k=5,
    )
    assert result["hit_rate_at_k"] == 1.0
    assert result["mrr"] == 1.0


def test_miss_retrieval():
    retriever = MagicMock()
    retriever.retrieve.return_value = (
        [MagicMock(source="wrong.pdf", score=0.3)],
        "query",
        5.0,
    )
    evaluator = RAGEvaluator(retriever)
    result = evaluator.evaluate(
        questions=["What is revenue?"],
        expected_sources=[["report.pdf"]],
        top_k=5,
    )
    assert result["hit_rate_at_k"] == 0.0
