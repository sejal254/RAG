from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (OpenAI-compatible — works with OpenAI, Ollama, vLLM, LiteLLM)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Vector store
    faiss_index_path: str = "data/faiss_index"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5

    # Retrieval
    search_mode: str = "hybrid"  # "semantic", "keyword", or "hybrid"
    hybrid_semantic_weight: float = 0.6
    enable_query_rewrite: bool = True
    similarity_threshold: float = 0.0

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    backend_url: str = "http://localhost:8000"

    # Generation
    max_tokens: int = 1024
    temperature: float = 0.2

    # Memory
    max_conversation_turns: int = 10

    # Logging & monitoring
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def faiss_index_dir(self) -> Path:
        path = Path(self.faiss_index_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
