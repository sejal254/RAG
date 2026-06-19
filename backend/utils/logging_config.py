"""
Structured logging configuration for application observability.

WHY LOGGING MATTERS IN RAG
--------------------------
RAG pipelines fail silently: bad retrieval looks like bad LLM answers.
Logs let you trace: query → rewritten query → retrieved chunks → prompt → response.

Interview question: "How do you debug a deployed RAG system?"
Answer: Structured logs with correlation IDs per request, logging retrieval scores,
        chunk IDs, token counts, and latency at each pipeline stage.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from backend.utils.config import get_settings


class StructuredFormatter(logging.Formatter):
    """JSON-like key=value format for log aggregation tools (Datadog, ELK)."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in logging.LogRecord("", 0, "", 0, "", (), None).__dict__
            and k not in ("message", "msg", "args")
        }
        if extras:
            extra_str = " | ".join(f"{k}={v}" for k, v in extras.items())
            return f"{base} | {extra_str}"
        return base


def setup_logging() -> None:
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    if settings.log_json:
        handler.setFormatter(StructuredFormatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        ))
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        ))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def log_pipeline_event(logger: logging.Logger, stage: str, **kwargs: Any) -> None:
    """Log a RAG pipeline stage with structured metadata."""
    logger.info("pipeline.%s", stage, extra={"stage": stage, **kwargs})
