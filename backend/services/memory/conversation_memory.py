"""
Conversation memory for multi-turn RAG.

CONCEPT
-------
Without memory, each question is isolated. "What about its revenue?" fails
because the retriever doesn't know "its" refers to Acme Corp from turn 1.

Memory stores prior (question, answer) pairs per session_id and:
  1. Feeds history to query rewriting (resolve pronouns)
  2. Optionally includes recent turns in the LLM prompt

USE CASE
--------
- Follow-up questions in chat UI
- Clarification dialogs ("Can you elaborate on point 2?")

IMPLEMENTATION
--------------
In-memory dict keyed by session_id (deployed apps often use Redis or PostgreSQL).

Alternatives:
  - LangChain ConversationBufferMemory
  - Redis with TTL for session expiry
  - Full conversation summarization (compress old turns)

Interview Q: "How do you handle conversation history in RAG without blowing
the context window?"
A: Summarize old turns, keep last N turns, or use query rewriting only
   (don't send full history to LLM — just rewrite the latest question).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from threading import Lock

from backend.utils.config import get_settings


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class Session:
    session_id: str
    turns: list[Turn] = field(default_factory=list)


class ConversationMemory:
    """Thread-safe in-memory conversation store."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = Lock()
        self._max_turns = get_settings().max_conversation_turns

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = Session(session_id=session_id)
        return session_id

    def get_or_create(self, session_id: str | None) -> str:
        if session_id and session_id in self._sessions:
            return session_id
        return self.create_session()

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                session = Session(session_id=session_id)
                self._sessions[session_id] = session
            session.turns.append(Turn(question=question, answer=answer))
            # Keep only the most recent N turns to bound memory and context size.
            if len(session.turns) > self._max_turns:
                session.turns = session.turns[-self._max_turns :]

    def get_history_text(self, session_id: str) -> str:
        """Format conversation history as plain text for prompts."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return ""
            lines = []
            for turn in session.turns:
                lines.append(f"User: {turn.question}")
                lines.append(f"Assistant: {turn.answer}")
            return "\n".join(lines)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
