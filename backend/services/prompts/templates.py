"""
Prompt templates for RAG — the bridge between retrieved context and LLM output.

PROMPT ENGINEERING (theory)
---------------------------
A prompt is instructions + context + question. Quality of the prompt directly
controls answer quality — often more than model choice.

Key principles for RAG prompts:
  1. Tell the model to use ONLY provided context (reduces hallucinations)
  2. Instruct it to say "I don't know" when context is insufficient
  3. Require citations so answers are verifiable
  4. Structure context clearly (numbered sources)

HALLUCINATIONS
--------------
When the LLM generates plausible but false information not in the context.
RAG reduces hallucinations by grounding answers in retrieved documents, but
does NOT eliminate them — the model may still ignore context or misread it.

Interview Q: "How does RAG reduce hallucinations?"
A: Retrieves relevant facts first, instructs model to cite sources, and tells
   it to refuse when context is insufficient. Still need eval + citations.

CONTEXT WINDOWS
---------------
LLMs have a max token limit (e.g. 128K for GPT-4o). Your prompt must fit:
  system prompt + conversation history + retrieved chunks + question + answer.
If you exceed the limit, the API truncates or errors. That's why we limit top_k
and chunk_size.

TEMPERATURE
-----------
Controls randomness (0.0 = deterministic, 1.0 = creative).
RAG answers should use low temperature (0.1–0.3) for factual consistency.
High temperature increases hallucination risk.

TOKEN LIMITS
------------
max_tokens caps the *output* length. Input tokens (context) are billed separately.
Always budget: embedding tokens + retrieval context + history + generation.
"""

from __future__ import annotations


class PromptTemplates:
    """
    Centralized prompt templates — single place to tune RAG behavior.

    Alternatives:
      - LangChain PromptTemplate / ChatPromptTemplate
      - Jinja2 templates in files
      - DSPy (programmatic prompt optimization)

    We use plain Python strings for transparency and learning.
    """

    SYSTEM_RAG = """You are a precise document assistant. Answer ONLY using the provided context.

Rules:
1. If the context does not contain enough information, say: "I don't have enough information in the provided documents to answer this."
2. Cite sources inline using [Source: filename] after each claim.
3. Do not use outside knowledge or invent facts.
4. Be concise and direct."""

    SYSTEM_QUERY_REWRITE = """You rewrite user questions into standalone search queries for document retrieval.
Given conversation history, expand pronouns and implicit references.
Return ONLY the rewritten query — no explanation."""

    @staticmethod
    def rag_user_prompt(
        context: str,
        question: str,
        conversation_history: str = "",
    ) -> str:
        """
        Build the user message with injected retrieved context.

        Example output structure:
          ### Retrieved Context
          [1] Source: report.pdf
          Revenue grew 15%...

          ### Conversation History
          User: What about last quarter?

          ### Question
          What was the revenue growth?

          Answer using ONLY the context above. Cite sources as [Source: filename].
        """
        parts = [f"### Retrieved Context\n{context}"]

        if conversation_history.strip():
            parts.append(f"### Conversation History\n{conversation_history}")

        parts.append(f"### Question\n{question}")
        parts.append(
            "Answer using ONLY the context above. "
            "Cite sources inline as [Source: filename]."
        )
        return "\n\n".join(parts)

    @staticmethod
    def query_rewrite_prompt(question: str, history: str) -> str:
        """
        Prompt for query rewriting / query expansion.

        Use case: User asks "What about its revenue?" after discussing Acme Corp.
        Rewritten: "What is Acme Corp's revenue?"
        """
        return (
            f"Conversation history:\n{history}\n\n"
            f"Latest question: {question}\n\n"
            "Rewrite the latest question as a standalone search query:"
        )

    @staticmethod
    def format_context(chunks: list[dict]) -> str:
        """
        Format retrieved chunks into numbered context blocks for the LLM.

        Example:
          [1] Source: annual_report.pdf (chunk 3)
          Revenue increased by 15% year-over-year...
        """
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            parts.append(
                f"[{i}] Source: {chunk['source']} (chunk {chunk['chunk_index']})\n"
                f"{chunk['text']}"
            )
        return "\n\n".join(parts)

    @staticmethod
    def extract_citations(answer: str) -> list[str]:
        """
        Parse [Source: filename] citations from LLM output for the API response.

        Example: "Revenue grew 15% [Source: report.pdf]" → ["report.pdf"]
        """
        import re
        return re.findall(r"\[Source:\s*([^\]]+)\]", answer)
