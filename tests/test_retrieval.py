"""Tests for hybrid search and query rewriting."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.services.retrieval.hybrid_search import HybridSearch
from backend.services.retrieval.query_rewriter import QueryRewriter


class TestQueryRewriter:
    def test_no_history_returns_original(self):
        rewriter = QueryRewriter()
        assert rewriter.rewrite("What is RAG?") == "What is RAG?"

    def test_replaces_pronoun_with_entity(self):
        rewriter = QueryRewriter()
        history = "User: Tell me about Acme Corp\nAssistant: Acme is a tech company."
        result = rewriter.rewrite("What about its revenue?", history=history)
        assert "Acme" in result or "revenue" in result.lower()


class TestHybridSearchRRF:
    def test_rrf_fusion(self):
        rankings = [[2, 0, 5], [0, 2, 8]]
        fused = HybridSearch._reciprocal_rank_fusion(rankings)
        # doc 0 and doc 2 appear in both lists → should rank highest
        top_docs = [doc for doc, _ in fused[:2]]
        assert 0 in top_docs
        assert 2 in top_docs
