# LinkedIn Post

---

**I built a personal RAG assistant from scratch — here's what I learned.**

Most "RAG tutorials" stop at `embed → FAISS → GPT`. I wanted something I'd actually put on a resume.

So I built a full pipeline:

- **Ingestion**: PDF/TXT/DOCX → clean → chunk → embed (sentence-transformers)
- **Hybrid Search**: FAISS semantic + BM25 keyword with Reciprocal Rank Fusion
- **LLM**: OpenAI-compatible (works with Ollama for local models)
- **Conversation Memory**: multi-turn follow-ups with query rewriting
- **Citations**: inline source references in every answer
- **Evaluation**: Hit@k, MRR, Precision@k metrics
- **DevOps**: Docker, GitHub Actions CI/CD, 41 unit tests

The architecture:

```
Question → Query Rewrite → Hybrid Search → Context → LLM → Answer + Citations
```

Key insight: **RAG fails silently.** Bad retrieval looks like a bad LLM. That's why I added retrieval evaluation API, pipeline latency monitoring, and structured logging at every stage.

Tech stack: Python · FastAPI · Streamlit · FAISS · sentence-transformers · BM25 · OpenAI API

#MachineLearning #NLP #RAG #LLM #Python #AIEngineering #FastAPI #GenerativeAI

---

**Short version:**

Built a personal RAG app: hybrid search (FAISS + BM25), conversation memory, source citations, eval metrics (Hit@k/MRR), Docker + CI/CD. 41 tests. Educational codebase for learning embeddings, retrieval, and prompt engineering.
