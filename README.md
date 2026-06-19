# Personal RAG Assistant

A personal **Retrieval-Augmented Generation (RAG)** application built with FastAPI, Streamlit, FAISS, sentence-transformers, and an OpenAI-compatible LLM interface. Designed as a portfolio project demonstrating end-to-end NLP/LLM engineering.

[![CI](https://github.com/yourusername/RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/RAG/actions)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PERSONAL RAG ASSISTANT PIPELINE                     │
└─────────────────────────────────────────────────────────────────────────────┘

  INGESTION                          RETRIEVAL                         GENERATION
  ─────────                          ─────────                         ──────────

  Upload PDF/TXT/DOCX                User Question                     Retrieved Context
        │                                  │                                  │
        ▼                                  ▼                                  ▼
  Document Loader                  Query Rewriter ──────────────►  Prompt Templates
  (PyPDF2)                         (pronoun resolution)            (context injection)
        │                                  │                                  │
        ▼                                  ▼                                  ▼
  Text Cleaner                     Hybrid Search                     OpenAI-compatible LLM
  (normalize)                      ┌──────────┬──────────┐          (GPT-4o / Ollama)
        │                          │ Semantic │  BM25    │                  │
        ▼                          │ (FAISS)  │(keyword) │                  ▼
  Chunking (512/64)                └────┬─────┴────┬─────┘          Answer + Citations
        │                             RRF Fusion                           │
        ▼                                  │                                  ▼
  Embedding (MiniLM-L6-v2)            Top-k Chunks              Conversation Memory
  384-d vectors                            │                    (multi-turn sessions)
        │                                  ▼
        ▼                          Metadata Filter
  FAISS + BM25 Index               (by document/source)
  (persistent)
```

---

## Features

| Feature | Description | Engineering Skill |
|---------|-------------|-------------------|
| **Hybrid Search** | Semantic (FAISS) + keyword (BM25) with RRF fusion | Information retrieval, score normalization |
| **Query Rewriting** | Resolves pronouns in follow-up questions | Conversational AI, prompt engineering |
| **Conversation Memory** | Multi-turn sessions with bounded history | Stateful API design, context management |
| **Source Citations** | Inline `[Source: filename]` in LLM answers | Grounding, verifiability |
| **Metadata Filtering** | Restrict search to specific documents | Multi-tenant patterns |
| **Multi-Document** | Multiple files in one index with unique IDs | Data modeling |
| **Evaluation Metrics** | Hit@k, MRR, Precision@k | ML evaluation, data-driven iteration |
| **Structured Logging** | Pipeline stage logging with latency | Observability |
| **Monitoring** | In-process metrics (requests, latency, scores) | Observability |
| **Docker + CI/CD** | Containerized deployment, GitHub Actions | DevOps |
| **41 Unit Tests** | API, retrieval, memory, eval, ingestion | Test-driven development |

---

## Quick Start

### Local

```bash
git clone <repo> && cd RAG
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY

# Terminal 1 — Backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Frontend
streamlit run frontend/app.py
```

- API docs: http://localhost:8000/docs
- UI: http://localhost:8501

### Docker

```bash
cp .env.example .env   # configure API key
docker compose up --build
```

### Local LLM (Ollama)

```env
OPENAI_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3
OPENAI_API_KEY=ollama
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Health + pipeline metrics |
| GET | `/api/v1/metrics` | Request/retrieval/LLM metrics |
| GET | `/api/v1/documents` | List indexed documents |
| POST | `/api/v1/upload` | Upload and index file |
| POST | `/api/v1/ingest` | Ingest raw text |
| POST | `/api/v1/chat` | RAG Q&A with memory + citations |
| POST | `/api/v1/evaluate` | Retrieval accuracy evaluation |
| DELETE | `/api/v1/documents` | Clear index |

### Chat Request Example

```json
{
  "question": "What about its revenue?",
  "session_id": "abc-123",
  "top_k": 5,
  "search_mode": "hybrid",
  "source_filter": ["annual_report.pdf"],
  "rewrite_query": true
}
```

---

## Project Structure

```
RAG/
├── backend/
│   ├── api/routes.py              # REST endpoints
│   ├── models/schemas.py          # Pydantic contracts
│   ├── services/
│   │   ├── ingestion/             # Load → clean → chunk
│   │   ├── retrieval/             # Hybrid search, query rewrite
│   │   ├── prompts/templates.py   # RAG prompt engineering
│   │   ├── memory/                # Conversation sessions
│   │   ├── evaluation/metrics.py  # Hit@k, MRR, Precision@k
│   │   ├── embedding_service.py   # sentence-transformers
│   │   ├── vector_store.py        # FAISS persistence
│   │   ├── llm_service.py         # OpenAI-compatible LLM
│   │   └── rag_service.py         # Pipeline orchestrator
│   └── utils/                     # Config, logging, monitoring
├── frontend/app.py                # Streamlit UI
├── tests/                         # 41 unit tests
├── docs/                          # Architecture, resume, LinkedIn
├── Dockerfile + docker-compose.yml
└── .github/workflows/ci.yml
```

---

## NLP & LLM Concepts

### NLP Concepts Used
- **Text chunking** — sliding window, sentence, paragraph strategies
- **Embeddings** — dense vector representations (384-d MiniLM)
- **Semantic similarity** — cosine similarity in vector space
- **BM25** — sparse keyword retrieval (TF-IDF variant)
- **Hybrid retrieval** — Reciprocal Rank Fusion (RRF)

### LLM Concepts Used
- **RAG** — retrieve then generate (grounding)
- **Prompt engineering** — system rules, context injection, citations
- **Temperature** — controlling output randomness (0.2 for factual)
- **Context window** — token budget for prompt + history + chunks
- **Hallucination mitigation** — retrieval grounding + refusal instructions

---

## Why RAG Reduces Hallucinations

Pure LLMs answer from training data — they may invent plausible-sounding facts. RAG:
1. Retrieves **real documents** relevant to the question
2. Instructs the LLM to use **only** those documents
3. Requires **citations** so answers are verifiable
4. Tells the model to **refuse** when context is insufficient

RAG does not eliminate hallucinations — the LLM may still misread context — but it dramatically reduces them for domain-specific Q&A.

## Limitations

- Retrieval quality caps answer quality (garbage in → garbage out)
- Chunk boundaries may split relevant information
- Scanned PDFs require OCR (not included)
- In-memory conversation memory (not persistent across restarts)
- Exact FAISS search — switch to ANN (IVF/HNSW) at >100K vectors

## Future Improvements

- **Auth & rate limiting** on `/chat`
- **Async ingestion queue** (Celery/RQ) for large uploads
- **Redis** for conversation memory persistence
- **Prometheus/Grafana** instead of in-process metrics
- **RAGAS** for end-to-end faithfulness evaluation
- **Index versioning** when changing embedding models

---

## Evaluation

```bash
# Run unit tests
pytest tests/ -v

# Evaluate retrieval via API
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "questions": ["What is the revenue?"],
    "expected_sources": [["annual_report.pdf"]],
    "top_k": 5
  }'
```

---

## Environment Variables

See [`.env.example`](.env.example) for all options.

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | LLM API key |
| `OPENAI_BASE_URL` | OpenAI | Compatible endpoint (Ollama, vLLM) |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | sentence-transformers model |
| `SEARCH_MODE` | hybrid | semantic / keyword / hybrid |
| `TOP_K` | 5 | Chunks retrieved per query |
| `CHUNK_SIZE` | 512 | Characters per chunk |

---

## Documentation

- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [AI Mentor Guide](docs/MENTOR_GUIDE.md) — theory, alternatives, interview prep
- [LinkedIn Post](docs/LINKEDIN.md)
- [Resume Bullet Points](docs/RESUME.md)

---

## License

MIT
