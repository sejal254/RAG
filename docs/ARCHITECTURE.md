# Architecture Deep Dive

## System Design

```
                    ┌─────────────────────────────────────────┐
                    │            Streamlit Frontend           │
                    │  Upload · Chat · Search Mode · Filters  │
                    └───────────────────┬─────────────────────┘
                                        │ HTTP/JSON
                    ┌───────────────────▼─────────────────────┐
                    │              FastAPI Backend            │
                    │                                         │
                    │  ┌─────────┐  ┌──────────┐  ┌───────┐  │
                    │  │ Routes  │→ │RAGService│→ │Metrics│  │
                    │  └─────────┘  └────┬─────┘  └───────┘  │
                    └────────────────────┼────────────────────┘
                                         │
              ┌──────────────────────────┼──────────────────────────┐
              │                          │                          │
              ▼                          ▼                          ▼
     ┌────────────────┐        ┌─────────────────┐       ┌────────────────┐
     │   Ingestion    │        │    Retrieval    │       │   Generation   │
     │                │        │                 │       │                │
     │ DocumentLoader │        │ QueryRewriter   │       │ PromptTemplates│
     │ TextCleaner    │        │ HybridSearch    │       │ LLMService     │
     │ Chunking       │        │  ├─ FAISS       │       │ (OpenAI API)   │
     │ EmbeddingSvc   │        │  └─ BM25        │       │                │
     └───────┬────────┘        └────────┬────────┘       └────────────────┘
             │                          │
             ▼                          ▼
     ┌──────────────────────────────────────────┐
     │           Persistent Storage             │
     │  data/faiss_index/index.faiss            │
     │  data/faiss_index/metadata.json          │
     │  data/faiss_index/bm25_corpus.json       │
     └──────────────────────────────────────────┘
```

## Data Flow: Ingestion

```
file bytes
  → DocumentLoader.load()          # PyPDF2 / docx / txt
  → TextCleaner.clean()            # normalize, fix hyphens
  → chunk_text()                   # 512 chars, 64 overlap
  → EmbeddingService.embed_texts() # 384-d vectors
  → VectorStore.add_documents()    # FAISS index
  → HybridSearch.add_to_bm25()     # keyword index
```

## Data Flow: Query

```
question + session_id
  → ConversationMemory.get_history()
  → QueryRewriter.rewrite()        # "its revenue" → "Acme Corp revenue"
  → HybridSearch.search()          # semantic + BM25 → RRF fusion
  → PromptTemplates.format_context()
  → LLMService.generate()          # grounded answer + citations
  → ConversationMemory.add_turn()
  → ChatResponse (answer, sources, citations, latency)
```

## Component Decisions

| Decision | Choice | Alternative | Why |
|----------|--------|-------------|-----|
| Vector DB | FAISS | Pinecone, Weaviate, Chroma | Local, free, no external deps |
| Embeddings | all-MiniLM-L6-v2 | OpenAI ada-002, BGE | Runs locally, fast, 384-d |
| Keyword search | BM25 (rank-bm25) | Elasticsearch | Lightweight, no infra |
| Score fusion | RRF | Weighted linear | No score normalization needed |
| LLM client | OpenAI SDK | LangChain, LiteLLM | Minimal abstraction, any compatible API |
| Memory | In-memory dict | Redis | Simple for MVP; Redis for deployed apps |
| Frontend | Streamlit | React + Next.js | Rapid prototyping, Python-native |

## Deployment

### Docker Compose (recommended)

```bash
docker compose up --build
# Backend: :8000  Frontend: :8501
```

### Manual Deployment

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 4
streamlit run frontend/app.py --server.port 8501
```

### CI/CD

GitHub Actions on push/PR:
1. Install dependencies
2. Run `pytest tests/ -v`
3. Build Docker image
4. Smoke test health endpoint

## Scaling Path

| Scale | Change |
|-------|--------|
| 10K chunks | Current setup (IndexFlatIP) |
| 100K+ chunks | FAISS IndexIVFFlat or IndexHNSW |
| Multi-user | Redis sessions + auth middleware |
| Large files | Celery async ingestion |
| Multi-tenant | Separate FAISS index per tenant |

## Future Improvements

1. Cross-encoder reranking (ms-marco-MiniLM)
2. Parent-child chunking (small chunks for retrieval, large for context)
3. RAGAS end-to-end evaluation (faithfulness, answer relevance)
4. Streaming LLM responses (SSE)
5. OCR for scanned PDFs (Tesseract / Azure Document Intelligence)
6. OpenTelemetry distributed tracing
