"""
Query rewriting — improve retrieval for conversational and vague queries.

CONCEPT
-------
Users ask "How much did it grow?" not "What was Acme Corp revenue growth in Q3?"
Query rewriting transforms the user's question into a standalone search query
that works better with embedding/BM25 retrieval.

USE CASE
--------
- Follow-up questions with pronouns (it, they, that)
- Overly short queries ("revenue?")
- Ambiguous queries needing disambiguation from history

IMPLEMENTATION
--------------
1. Rule-based fallback (always available, no API cost)
2. LLM-based rewrite when API key is configured (better quality)

Alternatives:
  - HyDE (Hypothetical Document Embeddings): generate a fake answer, embed it
  - Multi-query: generate 3 paraphrases, retrieve for each, merge results
  - Step-back prompting: ask a broader question first

Interview Q: "What's the difference between query rewriting and HyDE?"
A: Rewriting reformulates the question. HyDE generates a hypothetical document
   that would answer the question, then embeds that document for search.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


class QueryRewriter:
    """Rewrite user queries for better retrieval."""

    def rewrite(
        self,
        question: str,
        history: str = "",
        use_llm: bool = True,
        llm_service=None,
    ) -> str:
        """
        Rewrite a question into a standalone retrieval query.

        Example:
          History: "User: Tell me about Acme Corp"
          Question: "What about its revenue?"
          Rewritten: "Acme Corp revenue"
        """
        if not history.strip():
            return self._rule_based_rewrite(question)

        if use_llm and llm_service and llm_service.is_configured():
            try:
                rewritten = llm_service.rewrite_query(question, history)
                logger.info("LLM query rewrite: %r → %r", question, rewritten)
                return rewritten
            except Exception:
                logger.warning("LLM rewrite failed, falling back to rules")

        return self._rule_based_rewrite(question, history)

    @staticmethod
    def _rule_based_rewrite(question: str, history: str = "") -> str:
        """
        Simple rule-based rewrite — no API call needed.

        Extracts proper nouns from history and appends to short/vague questions.
        """
        q = question.strip()
        if not history:
            return q

        # Extract capitalized phrases (likely entity names) from history.
        entities = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", history)
        entities = list(dict.fromkeys(entities))  # dedupe, preserve order

        # If question has pronouns and we found entities, prepend the last entity.
        pronoun_pattern = r"\b(it|its|they|their|them|that|this|those)\b"
        if entities and re.search(pronoun_pattern, q, re.IGNORECASE):
            entity = entities[-1]
            q = re.sub(pronoun_pattern, entity, q, count=1, flags=re.IGNORECASE)
            logger.info("Rule-based rewrite: appended entity %r", entity)

        return q
