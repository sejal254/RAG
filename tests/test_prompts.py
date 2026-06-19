"""Tests for prompt templates and citations."""

from backend.services.prompts.templates import PromptTemplates


def test_format_context():
    chunks = [{"source": "doc.pdf", "chunk_index": 0, "text": "Hello world"}]
    ctx = PromptTemplates.format_context(chunks)
    assert "[1] Source: doc.pdf" in ctx
    assert "Hello world" in ctx


def test_extract_citations():
    answer = "Revenue grew 15% [Source: annual_report.pdf] in Q3."
    citations = PromptTemplates.extract_citations(answer)
    assert citations == ["annual_report.pdf"]


def test_rag_prompt_includes_context_and_question():
    prompt = PromptTemplates.rag_user_prompt(
        context="Some context",
        question="What is revenue?",
    )
    assert "Some context" in prompt
    assert "What is revenue?" in prompt
    assert "Cite sources" in prompt
