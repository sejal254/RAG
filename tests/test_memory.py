"""Tests for conversation memory."""

from backend.services.memory.conversation_memory import ConversationMemory


def test_create_and_add_turns():
    memory = ConversationMemory()
    sid = memory.create_session()
    memory.add_turn(sid, "What is RAG?", "RAG combines retrieval with generation.")
    history = memory.get_history_text(sid)
    assert "What is RAG?" in history
    assert "retrieval" in history


def test_max_turns_bounded():
    memory = ConversationMemory()
    memory._max_turns = 3
    sid = memory.create_session()
    for i in range(5):
        memory.add_turn(sid, f"Q{i}", f"A{i}")
    session = memory._sessions[sid]
    assert len(session.turns) == 3
    assert session.turns[0].question == "Q2"
