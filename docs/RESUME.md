# Resume Bullet Points

## Project Title
**Personal RAG Assistant** — Retrieval-Augmented Generation Platform

## Bullet Points (pick 3–5)

- Architected an end-to-end RAG pipeline (FastAPI + Streamlit) processing PDF/TXT/DOCX uploads through chunking, embedding, FAISS vector storage, hybrid retrieval, and OpenAI-compatible LLM generation with source citations

- Implemented hybrid search combining FAISS semantic retrieval (sentence-transformers, 384-d MiniLM) with BM25 keyword search using Reciprocal Rank Fusion — improving recall on paraphrased queries and exact technical terms

- Built query rewriting for conversational follow-ups and conversation memory with bounded session history — enabling multi-turn document Q&A without degraded retrieval quality

- Deployed containerized application with Docker Compose, GitHub Actions CI/CD, structured logging, and retrieval evaluation framework (Hit Rate@k, MRR, Precision@k) — 41 unit tests

- Engineered RAG prompt templates with context injection, citation requirements, and refusal instructions — reducing hallucinations by grounding LLM responses in retrieved document chunks

## Skills
Python · FastAPI · Streamlit · RAG · FAISS · sentence-transformers · BM25 · OpenAI API · Docker · CI/CD · pytest · Prompt Engineering · Information Retrieval · NLP · LLM

## One-Liner
Built a personal RAG assistant with hybrid search (FAISS + BM25), conversation memory, source citations, evaluation metrics, and Docker deployment — 41 tests, OpenAI-compatible LLM interface.
