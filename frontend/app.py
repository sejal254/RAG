"""Streamlit frontend for the Personal RAG Assistant application."""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_BASE = f"{BACKEND_URL}/api/v1"
TIMEOUT = 120.0

st.set_page_config(
    page_title="Personal RAG Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_get(path: str) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.get(f"{API_BASE}{path}")
        response.raise_for_status()
        return response.json()


def api_post(path: str, json: dict | None = None, files: dict | None = None) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.post(f"{API_BASE}{path}", json=json, files=files)
        response.raise_for_status()
        return response.json()


def api_delete(path: str) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.delete(f"{API_BASE}{path}")
        response.raise_for_status()
        return response.json()


def init_session() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar() -> None:
    st.sidebar.title("🧠 Personal RAG Assistant")
    st.sidebar.caption(f"Backend: `{BACKEND_URL}`")

    try:
        health = api_get("/health")
        metrics = health.get("metrics", {})
        st.sidebar.success(
            f"Connected · {health['documents_indexed']} docs · "
            f"{health['chunks_indexed']} chunks"
        )
        if metrics:
            st.sidebar.caption(
                f"Requests: {metrics.get('requests', 0)} · "
                f"Avg retrieval: {metrics.get('avg_retrieval_ms', 0)}ms"
            )
    except Exception as exc:
        st.sidebar.error(f"Backend unreachable: {exc}")
        st.sidebar.info("Start: `uvicorn backend.main:app --reload`")
        return

    st.sidebar.divider()
    st.sidebar.subheader("Upload documents")
    uploaded = st.sidebar.file_uploader(
        "TXT, MD, PDF, DOCX",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploaded and st.sidebar.button("Index files", type="primary"):
        for file in uploaded:
            try:
                result = api_post(
                    "/upload",
                    files={"file": (file.name, file.getvalue(), file.type)},
                )
                st.sidebar.success(
                    f"{file.name}: {result['chunks_added']} chunks "
                    f"(id: {result['document_id'][:8]}…)"
                )
            except Exception as exc:
                st.sidebar.error(f"{file.name}: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("Settings")
    search_mode = st.sidebar.selectbox(
        "Search mode",
        ["hybrid", "semantic", "keyword"],
        help="Hybrid = semantic + BM25 keyword search",
    )
    st.session_state.search_mode = search_mode

    source_filter = st.sidebar.multiselect(
        "Filter by document",
        options=_get_sources(),
        help="Restrict retrieval to selected documents",
    )
    st.session_state.source_filter = source_filter or None

    st.sidebar.divider()
    if st.sidebar.button("Clear index"):
        try:
            api_delete("/documents")
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.sidebar.warning("Index and conversation cleared")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))

    if st.sidebar.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()


def _get_sources() -> list[str]:
    try:
        docs = api_get("/documents")
        return docs.get("sources", [])
    except Exception:
        return []


def render_chat() -> None:
    st.title("Ask your documents")
    st.markdown(
        "Full RAG pipeline: **hybrid search** · **query rewriting** · "
        "**citations** · **conversation memory**"
    )

    top_k = st.slider("Top-k retrieval", 1, 10, 5)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                st.caption(f"Citations: {', '.join(message['citations'])}")
            if message.get("sources"):
                with st.expander(f"Sources ({len(message['sources'])})"):
                    for src in message["sources"]:
                        st.markdown(
                            f"**[{src['search_type']}] {src['source']}** "
                            f"(score: {src['score']:.3f})\n\n"
                            f"{src['text'][:400]}…"
                        )
            if message.get("latency"):
                st.caption(f"Latency: {message['latency']}")

    if prompt := st.chat_input("Ask a question…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating…"):
                try:
                    payload = {
                        "question": prompt,
                        "top_k": top_k,
                        "session_id": st.session_state.session_id,
                        "search_mode": st.session_state.get("search_mode", "hybrid"),
                    }
                    if st.session_state.get("source_filter"):
                        payload["source_filter"] = st.session_state.source_filter

                    result = api_post("/chat", json=payload)

                    if result.get("session_id"):
                        st.session_state.session_id = result["session_id"]

                    st.markdown(result["answer"])

                    if result.get("rewritten_query"):
                        st.caption(f"Rewritten query: _{result['rewritten_query']}_")

                    if result.get("citations"):
                        st.caption(f"Citations: {', '.join(result['citations'])}")

                    if result.get("sources"):
                        with st.expander(f"Sources ({len(result['sources'])})"):
                            for src in result["sources"]:
                                st.markdown(
                                    f"**[{src.get('search_type', 'semantic')}] "
                                    f"{src['source']}** (score: {src['score']:.3f})\n\n"
                                    f"{src['text'][:400]}…"
                                )

                    latency_str = ""
                    if result.get("pipeline_latency_ms"):
                        lat = result["pipeline_latency_ms"]
                        latency_str = (
                            f"retrieval={lat.get('retrieval_ms', 0)}ms · "
                            f"llm={lat.get('llm_ms', 0)}ms"
                        )
                        st.caption(latency_str)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result.get("sources", []),
                        "citations": result.get("citations", []),
                        "latency": latency_str,
                    })
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


def main() -> None:
    init_session()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
