"""
LLM integration for RAG — OpenAI-compatible with local model support.

WORKFLOW
--------
  Retrieved Context + Question + History
              │
              ▼
       PromptTemplates (structured prompt)
              │
              ▼
       OpenAI-compatible API  ← OpenAI, Ollama, vLLM, LiteLLM
              │
              ▼
         LLM Response (with citations)

LOCAL MODEL SUPPORT
-------------------
Set in .env:
  OPENAI_BASE_URL=http://localhost:11434/v1   # Ollama
  LLM_MODEL=llama3
  OPENAI_API_KEY=ollama                        # Ollama ignores the key

Same code works — the OpenAI SDK is just an HTTP client to a compatible endpoint.

Interview Q: "How would you swap OpenAI for a local model?"
A: Change OPENAI_BASE_URL and LLM_MODEL. Optionally add a provider abstraction
   layer if APIs diverge (different auth, streaming format).
"""

from __future__ import annotations

import logging
from functools import lru_cache

from openai import OpenAI

from backend.services.prompts.templates import PromptTemplates
from backend.utils.config import get_settings

logger = logging.getLogger(__name__)


class LLMService:
    """
    OpenAI-compatible chat completion client with RAG prompt templates.

    Supports: OpenAI, Azure OpenAI, Ollama, vLLM, LiteLLM, any /v1/chat/completions API.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.llm_model
        self.max_tokens = settings.max_tokens
        self.temperature = settings.temperature
        self._api_key = settings.openai_api_key
        self._client = OpenAI(
            api_key=settings.openai_api_key or "not-needed",
            base_url=settings.openai_base_url,
        )

    def is_configured(self) -> bool:
        """Check if a real API key is set (needed for query rewriting)."""
        return bool(self._api_key and self._api_key not in ("", "not-needed", "your-api-key-here"))

    def generate(
        self,
        question: str,
        context: str,
        conversation_history: str = "",
    ) -> str:
        """
        Generate an answer grounded in retrieved context.

        PROMPT CONSTRUCTION
        -------------------
        system: rules (cite sources, refuse if unknown)
        user:   context + history + question

        TEMPERATURE (why 0.2 for RAG):
          Low temperature → deterministic, factual answers.
          High temperature → creative but higher hallucination risk.

        TOKEN LIMITS:
          max_tokens caps OUTPUT only. Monitor total input tokens to stay
          within model context window (e.g. 128K for GPT-4o).
        """
        user_message = PromptTemplates.rag_user_prompt(
            context=context,
            question=question,
            conversation_history=conversation_history,
        )

        logger.info(
            "LLM call: model=%s temp=%.1f max_tokens=%d context_len=%d",
            self.model, self.temperature, self.max_tokens, len(context),
        )

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PromptTemplates.SYSTEM_RAG},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        answer = response.choices[0].message.content or ""
        logger.info("LLM response length=%d chars", len(answer))
        return answer

    def rewrite_query(self, question: str, history: str) -> str:
        """
        Use LLM to rewrite a conversational query into a standalone search query.

        Uses low temperature and short max_tokens — we want a precise query, not prose.
        """
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PromptTemplates.SYSTEM_QUERY_REWRITE},
                {"role": "user", "content": PromptTemplates.query_rewrite_prompt(question, history)},
            ],
            max_tokens=128,
            temperature=0.0,
        )
        return (response.choices[0].message.content or question).strip()


@lru_cache
def get_llm_service() -> LLMService:
    return LLMService()
