from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    chunks_indexed: int
    metrics: dict | None = None


class SourceChunk(BaseModel):
    text: str
    score: float
    source: str
    chunk_index: int
    document_id: str = ""
    search_type: str = "semantic"  # semantic | keyword | hybrid


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    top_k: int | None = Field(default=None, ge=1, le=20)
    session_id: str | None = None
    search_mode: str | None = None  # semantic | keyword | hybrid
    source_filter: list[str] | None = None  # metadata filtering
    rewrite_query: bool | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    citations: list[str] = []
    session_id: str | None = None
    rewritten_query: str | None = None
    pipeline_latency_ms: dict[str, float] | None = None


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = "manual_input"
    tags: list[str] = Field(default_factory=list)
    document_id: str | None = None


class IngestResponse(BaseModel):
    message: str
    chunks_added: int
    total_chunks: int
    document_id: str


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_added: int
    total_chunks: int
    document_id: str


class DocumentInfo(BaseModel):
    total_chunks: int
    sources: list[str]
    documents: list[dict] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    """Ground-truth QA pairs for retrieval evaluation."""
    questions: list[str]
    expected_sources: list[list[str]]  # expected source filenames per question
    top_k: int = 5


class EvaluationResponse(BaseModel):
    hit_rate_at_k: float
    mrr: float
    precision_at_k: float
    details: list[dict]
