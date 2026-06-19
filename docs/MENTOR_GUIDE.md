# AI Mentor Guide — RAG Concepts, Alternatives & Interview Prep

This guide explains every major concept in the project. Read it alongside the code comments.

---

## 1. Embeddings

### Theory
An embedding maps text to a fixed-length vector of floats that captures semantic meaning. Similar texts → nearby vectors in high-dimensional space.

### Why Used
Enables semantic search — find "automobile" when user searches "car" without exact keyword match.

### Alternatives
| Method | Pros | Cons |
|--------|------|------|
| sentence-transformers (ours) | Free, local, fast | Quality < OpenAI ada-003 |
| OpenAI text-embedding-3 | Higher quality | API cost, latency |
| TF-IDF vectors | Simple, interpretable | No semantic understanding |
| BM25 | Great for keywords | No paraphrase matching |

### Interview Questions
- **Q: What is the difference between sparse and dense retrieval?**
  A: Sparse (BM25) uses high-dimensional word counts — good for exact terms. Dense (embeddings) uses low-dimensional learned vectors — good for semantic similarity.

- **Q: Why normalize embedding vectors?**
  A: L2 normalization makes dot product equal to cosine similarity, simplifying FAISS index choice (IndexFlatIP).

---

## 2. FAISS & Approximate Nearest Neighbors

### Theory
FAISS (Facebook AI Similarity Search) efficiently finds the k vectors closest to a query vector.

- **IndexFlatIP**: Exact search — compares query to every vector. O(n).
- **IndexIVFFlat**: Partitions space into clusters, searches nearest clusters only. Approximate, O(√n).
- **IndexHNSW**: Graph-based navigation. Very fast approximate search.

### Why Used
IndexFlatIP is perfect for <100K vectors — exact results, simple, no training needed.

### Alternatives
| Store | When |
|-------|------|
| Pinecone | Managed, scalable, paid |
| Weaviate | Hybrid search built-in |
| Chroma | Developer-friendly, embedded |
| pgvector | Already using PostgreSQL |

### Interview Questions
- **Q: When would you switch from Flat to IVF?**
  A: When exact search latency exceeds SLA (>100ms at 100K+ vectors) and you accept ~1-5% recall loss.

- **Q: Explain cosine similarity vs Euclidean distance for text.**
  A: Cosine measures angle (direction/meaning). Euclidean measures magnitude+direction. For normalized text embeddings, cosine is standard because vector length doesn't carry meaning.

---

## 3. Hybrid Search

### Theory
Combines dense (semantic) and sparse (keyword) retrieval. Semantic finds paraphrases; BM25 finds exact terms, acronyms, product codes.

**Reciprocal Rank Fusion (RRF):**
```
RRF_score(doc) = Σ  1/(k + rank_i(doc))
```
Merges rankings without normalizing incompatible score scales.

### Why Used
Pure semantic search misses "GPT-4" when user queries "GPT-4". Pure BM25 misses "automobile" for "car". Hybrid gets both.

### Alternatives
- Weighted linear combination (requires score normalization)
- Cross-encoder reranking (best quality, slowest)
- Elasticsearch hybrid query
- ColBERT (late interaction — best of both worlds)

### Interview Questions
- **Q: How does RRF work and why is it better than averaging scores?**
  A: RRF uses rank positions, not raw scores. BM25 scores (unbounded) and cosine scores (0-1) aren't comparable — RRF avoids normalization problems.

---

## 4. Chunking

### Theory
Split long documents into pieces that fit embedding models and retrieval precision.

### Why Used
A 50-page PDF can't be one vector. Chunks let you retrieve the exact paragraph answering a question.

### Alternatives
| Strategy | Best For |
|----------|----------|
| Fixed-size (ours) | General purpose |
| Sentence-based | Prose, articles |
| Paragraph-based | Markdown, Word docs |
| Semantic chunking | Variable-length meaningful units (requires model) |
| Parent-child | Small chunks for search, large parent for LLM context |

### Interview Questions
- **Q: What happens if chunk size is too small? Too large?**
  A: Too small → lose context (definition separated from term). Too large → diluted retrieval, irrelevant text in LLM prompt.

- **Q: Why overlap?**
  A: Prevents sentences at chunk boundaries from being split — neither chunk contains the full thought.

---

## 5. Prompt Engineering & Hallucinations

### Theory
The prompt controls LLM behavior. RAG prompts inject retrieved context and constrain the model to use only that context.

### Why Used
Without constraints, LLMs confidently invent facts. Our system prompt requires citations and refusal when context is insufficient.

### Key Parameters
| Parameter | Our Value | Effect |
|-----------|-----------|--------|
| temperature | 0.2 | Low randomness → factual |
| max_tokens | 1024 | Cap output length |
| system prompt | cite + refuse | Reduce hallucinations |

### Interview Questions
- **Q: How does RAG reduce but not eliminate hallucinations?**
  A: Grounds answers in retrieved docs, but LLM may misread context, combine facts incorrectly, or ignore instructions. Need eval + citations to catch.

- **Q: What is the context window problem in RAG?**
  A: System prompt + history + retrieved chunks + question must fit in model token limit. Too many chunks → truncation or error.

---

## 6. Query Rewriting

### Theory
Transform conversational queries ("What about its revenue?") into standalone search queries ("Acme Corp revenue") using conversation history.

### Why Used
Follow-up questions contain pronouns and implicit references that fail in retrieval without context.

### Alternatives
- HyDE (generate hypothetical document, embed it)
- Multi-query (generate 3 paraphrases, merge results)
- Step-back prompting (ask broader question first)

### Interview Questions
- **Q: Query rewriting vs HyDE?**
  A: Rewriting reformulates the question. HyDE generates a fake answer document and embeds that for search — better for complex questions but adds LLM latency.

---

## 7. Conversation Memory

### Theory
Store prior (question, answer) pairs per session so follow-ups have context for rewriting and optionally LLM prompting.

### Why Used
Multi-turn chat is natural — users ask follow-ups, not isolated questions.

### Scalable Pattern
Keep last N turns (we use 10). For longer conversations: summarize old turns or use query rewriting only (don't send full history to LLM).

### Interview Questions
- **Q: How do you handle memory without exceeding context window?**
  A: Bounded turn buffer, summarization of old turns, or query rewriting only (cheapest — history used for rewrite, not LLM prompt).

---

## 8. Evaluation Metrics

### Theory
| Metric | Formula | Meaning |
|--------|---------|---------|
| Hit Rate@k | % queries with ≥1 relevant doc in top-k | Did we find anything useful? |
| MRR | Mean of 1/rank_of_first_relevant | How high was the first hit? |
| Precision@k | Relevant in top-k / k | How clean are results? |

### Why Used
RAG fails silently — bad retrieval looks like bad LLM. Metrics let you tune chunk_size, top_k, search mode with data.

### Interview Questions
- **Q: How do you evaluate RAG end-to-end?**
  A: Retrieval metrics (hit@k, MRR) on labeled data + RAGAS (faithfulness, answer relevance, context precision) for generation quality.

---

## 9. Real-World Engineering

### What This Project Demonstrates

| Feature | Skill Demonstrated |
|---------|-------------------|
| Modular architecture | Separation of concerns, testability |
| Hybrid search | Information retrieval engineering |
| Docker + CI/CD | DevOps, reproducible deployments |
| Structured logging | Observability, debugging |
| Evaluation API | Data-driven ML iteration |
| OpenAI-compatible LLM | Provider abstraction, local model support |
| 41 unit tests | Quality assurance |
| Educational comments | Communication, mentorship |

### Interview Questions
- **Q: Walk me through your RAG architecture.**
  A: Upload → chunk → embed → FAISS+BM25 index. Query → rewrite → hybrid search top-k → prompt with context → LLM → citations. Monitor hit rate and latency.

- **Q: How would you debug a RAG system giving wrong answers?**
  A: Check retrieval scores (are right chunks returned?), inspect prompt (is context formatted correctly?), check chunk boundaries, run eval metrics, log each pipeline stage.

- **Q: How would you scale this to 1M documents?**
  A: FAISS IVF/HNSW, async ingestion queue, cross-encoder reranking on top-100, caching frequent queries, separate read replicas.

---

## 10. Complete Workflow Example

```
User uploads "annual_report.pdf"
  → 47 chunks indexed in FAISS + BM25

User: "Tell me about Acme Corp"        (session: abc-123)
  → retrieve: chunks about Acme Corp
  → LLM: "Acme Corp is a technology company... [Source: annual_report.pdf]"

User: "What about its revenue?"        (same session)
  → rewrite: "Acme Corp revenue"
  → retrieve: revenue chunks (hybrid search)
  → LLM: "Revenue grew 15% YoY [Source: annual_report.pdf]"

Response includes:
  - answer with citations
  - source chunks with similarity scores
  - rewritten query (for transparency)
  - latency breakdown (retrieval_ms, llm_ms)
```
