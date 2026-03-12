import sys
import os
import logging
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DOCS_DIR
from pipeline.ingestion import ingest_documents
from embeddings.embedder import Embedder
from vectordb.faiss_db import FAISSVectorDB
from pipeline.search import SemanticSearch
from agents.retriever_agent import RetrieverAgent
from agents.llm_agent import LLMAgent
from agents.memory_agent import MemoryAgent
from agents.query_agent import QueryAgent

logging.basicConfig(level=logging.WARNING)

st.set_page_config(
    page_title="RAG Semantic AI",
    page_icon="🧠",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading embedding model …")
def load_embedder():
    return Embedder()

@st.cache_resource(show_spinner="Loading vector database …")
def load_vector_db(_embedder):
    return FAISSVectorDB(dimension=_embedder.dimension)

def get_agent():
    if "agent" not in st.session_state:
        embedder = load_embedder()
        vector_db = load_vector_db(embedder)
        search = SemanticSearch(embedder, vector_db)
        retriever = RetrieverAgent(search)
        llm = LLMAgent()
        memory = MemoryAgent()
        st.session_state["agent"] = QueryAgent(retriever, llm, memory)
        st.session_state["embedder"] = embedder
        st.session_state["vector_db"] = vector_db
    return st.session_state["agent"]

def ingest_uploaded_files(uploaded_files):
    os.makedirs(DOCS_DIR, exist_ok=True)
    saved = []
    for uf in uploaded_files:
        dest = os.path.join(DOCS_DIR, uf.name)
        with open(dest, "wb") as f:
            f.write(uf.read())
        saved.append(dest)
    return saved

def rebuild_index():
    embedder = st.session_state["embedder"]
    vector_db = st.session_state["vector_db"]
    chunks = ingest_documents(DOCS_DIR)
    if not chunks:
        return 0
    vector_db.reset()
    texts = [c["text"] for c in chunks]
    metadata = [{"source": c["source"], "chunk_id": c["chunk_id"], "text": c["text"]} for c in chunks]
    embeddings = embedder.embed_documents(texts)
    vector_db.add(embeddings, metadata)
    vector_db.save()
    if "agent" in st.session_state:
        del st.session_state["agent"]
    return len(chunks)

st.title("🧠 RAG Semantic AI Assistant")
st.caption("Retrieval-Augmented Generation · FAISS · sentence-transformers · OpenAI")

with st.sidebar:
    st.header("📂 Document Ingestion")
    uploaded = st.file_uploader(
        "Upload documents (.txt, .md, .pdf)",
        accept_multiple_files=True,
        type=["txt", "md", "pdf"],
    )
    if uploaded and st.button("Ingest Documents"):
        with st.spinner("Saving and indexing …"):
            ingest_uploaded_files(uploaded)
            _ = get_agent()
            n = rebuild_index()
        st.success(f"Indexed {n} chunks from {len(uploaded)} file(s)")

    st.divider()
    vector_db = load_vector_db(load_embedder())
    st.metric("Indexed Vectors", vector_db.size)

    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Top-K Retrieval", 1, 10, 5)
    show_sources = st.checkbox("Show source chunks", value=True)

    if st.button("Clear Conversation"):
        st.session_state.pop("messages", None)
        if "agent" in st.session_state:
            st.session_state["agent"].memory.clear()
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📎 Sources"):
                for src in msg["sources"]:
                    st.write(f"• {src}")
        if msg["role"] == "assistant" and show_sources and msg.get("chunks"):
            with st.expander("🔍 Retrieved Chunks"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` (score: {chunk['score']:.2f})")
                    st.text(chunk["text"][:400] + ("…" if len(chunk["text"]) > 400 else ""))

if prompt := st.chat_input("Ask a question about your documents …"):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent = get_agent()
    agent.retriever.top_k = top_k

    with st.chat_message("assistant"):
        with st.spinner("Thinking …"):
            try:
                result = agent.run(prompt)
                answer = result["answer"]
            except Exception as e:
                answer = f"⚠️ Error: {e}"
                result = {"answer": answer, "sources": [], "chunks": [], "usage": {}}

        st.markdown(answer)

        if show_sources and result.get("sources"):
            with st.expander("📎 Sources"):
                for src in result["sources"]:
                    st.write(f"• {src}")

        if show_sources and result.get("chunks"):
            with st.expander("🔍 Retrieved Chunks"):
                for i, chunk in enumerate(result["chunks"], 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` (score: {chunk['score']:.2f})")
                    st.text(chunk["text"][:400] + ("…" if len(chunk["text"]) > 400 else ""))

        if result.get("usage"):
            st.caption(f"Tokens used: {result['usage'].get('total_tokens', 'N/A')}")

    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": result.get("sources", []),
        "chunks": result.get("chunks", []),
    })
