# 🧠 RAG Semantic AI Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system built with a modular
multi-agent architecture. The system ingests documents, stores them as dense vector
embeddings in FAISS, retrieves relevant context at query time, and synthesises
grounded answers via an OpenAI LLM — all orchestrated through specialised agents.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Tech Stack](#tech-stack)
3. [Folder Structure](#folder-structure)
4. [Setup & Installation](#setup--installation)
5. [Configuration](#configuration)
6. [Usage — CLI](#usage--cli)
7. [Usage — Streamlit UI](#usage--streamlit-ui)
8. [Agent Design](#agent-design)
9. [Pipeline](#pipeline)
10. [Features](#features)
11. [Extending the System](#extending-the-system)
12. [Resume Description](#resume-description)

---

## Architecture

```
User Query
    ↓
QueryAgent  ←──────────────────────────── MemoryAgent
    ↓
RetrieverAgent
    ↓
SemanticSearch
    ↓
FAISSVectorDB  ←── Embedder (sentence-transformers)
    ↓
Context Builder
    ↓
LLMAgent  (OpenAI GPT)
    ↓
Answer + Citations
```

Extended multi-agent flow:

```
Loader Agent  →  Embedding Agent  →  Retriever Agent  →  LLM Agent
                                            ↑
                                      Memory Agent
                                            ↑
                                         Logger
```

---

## Tech Stack

| Component        | Tool / Library            |
|-----------------|---------------------------|
| Language         | Python 3.10+              |
| LLM              | OpenAI GPT-3.5 / GPT-4    |
| Agent / Chain    | LangChain                 |
| Embeddings       | sentence-transformers     |
| Vector DB        | FAISS                     |
| Text Processing  | spaCy, NLTK               |
| UI               | Streamlit                 |
| API (optional)   | FastAPI + Uvicorn         |
| Config           | python-dotenv             |
| PDF Loading      | pdfplumber                |

---

## Folder Structure

```
rag_semantic_ai/
│
├── main.py               # CLI entrypoint (ingest / query / ask)
├── config.py             # Centralised configuration via .env
├── requirements.txt
├── .env.example
│
├── data/
│   ├── docs/             # Drop your .txt / .md / .pdf files here
│   └── processed/        # Auto-generated FAISS index + metadata
│
├── agents/
│   ├── query_agent.py    # Orchestrator — coordinates all agents
│   ├── retriever_agent.py
│   ├── llm_agent.py
│   └── memory_agent.py
│
├── embeddings/
│   └── embedder.py       # sentence-transformers wrapper
│
├── vectordb/
│   └── faiss_db.py       # FAISS index management
│
├── pipeline/
│   ├── ingestion.py      # Load → clean → chunk
│   └── search.py         # Semantic search + context builder
│
├── ui/
│   └── app.py            # Streamlit dashboard
│
└── README.md
```

## Usage — CLI

```bash
# Step 1: Add documents to data/docs/ (.txt, .md, .pdf)

# Step 2: Ingest and build the vector index
python main.py ingest

# Step 3a: Interactive Q&A loop
python main.py query

# Step 3b: Single question
python main.py ask "What loan products does company offer?"
```

---

## Usage — Streamlit UI

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser. The UI lets you:
- Upload documents directly from the browser
- Ask questions in a chat interface
- View retrieved source chunks and citations
- Monitor token usage

---

## Agent Design

### QueryAgent
Top-level orchestrator. Wires together the retriever, memory, and LLM into a
single `run(query)` call. Returns the answer, sources, retrieved chunks, and
token usage.

### RetrieverAgent
Embeds the incoming query and performs a nearest-neighbour search over the FAISS
index. Returns the top-K most semantically similar chunks.

### LLMAgent
Sends the retrieved context + user question to OpenAI's chat completions endpoint
with a grounding system prompt. Logs token usage on every call.

### MemoryAgent
Maintains a sliding window of recent conversation turns (configurable). Prepends
conversation history to the retrieval context so the LLM can answer follow-up
questions coherently.

---

## Pipeline

### Ingestion (`pipeline/ingestion.py`)
```
load_documents()   → supports .txt, .md, .pdf
clean_text()       → normalise whitespace, strip non-ASCII
split_chunks()     → word-based sliding window with configurable overlap
```

### Search (`pipeline/search.py`)
```
embed_query()      → 384-dim vector (all-MiniLM-L6-v2)
faiss.search()     → L2 nearest-neighbour lookup
build_context()    → concatenate top-K chunks with source headers
```

---

## Features

- ✅ Document loader — .txt, .md, .pdf
- ✅ Text chunking with configurable size and overlap
- ✅ Dense vector embeddings via sentence-transformers
- ✅ FAISS vector database with persistent storage
- ✅ Semantic search (nearest-neighbour retrieval)
- ✅ LLM answering with source citations
- ✅ Multi-agent architecture
- ✅ Conversation memory (sliding window)
- ✅ Streamlit UI with file upload
- ✅ Centralised config via .env
- ✅ Structured logging to file + stdout
- ✅ CLI with ingest / query / ask subcommands

---

## Extending the System

- **Swap the LLM**: Replace `LLMAgent` with an Ollama or HuggingFace backend
- **Add a reranker**: Insert a cross-encoder reranking step between retrieval and context building
- **Hybrid search**: Combine FAISS semantic search with BM25 keyword search
- **FastAPI endpoint**: Wrap `QueryAgent.run()` in a POST `/query` route
- **LangChain tools**: Expose retrieval as a LangChain `Tool` for use in ReAct agents

---

## Resume Description

**Semantic RAG Assistant with Vector Database**
*Python · LangChain · OpenAI · FAISS · Embeddings · NLP · Multi-Agent*

- Built a semantic retrieval-augmented generation (RAG) system using Python, LangChain, and OpenAI APIs to perform embedding-based search over document collections, enabling context-aware question answering.
- Implemented vector database storage using FAISS and sentence-transformer embeddings, improving retrieval accuracy compared to keyword-based search.
- Designed a modular multi-agent architecture (QueryAgent, RetrieverAgent, LLMAgent, MemoryAgent) for document ingestion, retrieval, and reasoning, supporting scalable experimentation for AI research workflows.
- Developed configurable pipelines and logging utilities for reproducible experiments, enabling efficient testing of different LLM and embedding models.

---

*MIT License ·
