from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.utils.config import get_settings
from backend.utils.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Personal RAG Assistant API",
        description=(
            "Retrieval-Augmented Generation with hybrid search, "
            "conversation memory, citations, and evaluation metrics"
        ),
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1", tags=["rag"])

    @app.get("/")
    def root() -> dict[str, str]:
        return {"message": "Personal RAG Assistant API", "docs": "/docs", "version": "2.0.0"}

    logger.info(
        "App initialized | model=%s | embedding=%s | search=%s",
        settings.llm_model,
        settings.embedding_model,
        settings.search_mode,
    )
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
    )
