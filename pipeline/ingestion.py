import os
import re
import logging
from typing import List, Dict, Any

from config import DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)

def load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def load_md(path: str) -> str:
    return load_txt(path)

def load_pdf(path: str) -> str:
    try:
        import pdfplumber
        text = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        return "\n".join(text)
    except ImportError:
        logger.warning("pdfplumber not installed — skipping PDF: %s", path)
        return ""

LOADER_MAP = {
    ".txt": load_txt,
    ".md": load_md,
    ".pdf": load_pdf,
}

def load_documents(docs_dir: str = DOCS_DIR) -> List[Dict[str, Any]]:
    """Walk docs_dir and load all supported files."""
    docs = []
    for root, _, files in os.walk(docs_dir):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext not in LOADER_MAP:
                continue
            filepath = os.path.join(root, filename)
            logger.info(f"Loading: {filepath}")
            text = LOADER_MAP[ext](filepath)
            if text.strip():
                docs.append({"source": filepath, "text": text})
    logger.info(f"Loaded {len(docs)} document(s)")
    return docs

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return text.strip()

def split_chunks(
    text: str,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({
            "chunk_id": f"{os.path.basename(source)}_{chunk_id}",
            "source": source,
            "text": chunk_text,
        })
        chunk_id += 1
        start += chunk_size - overlap

    return chunks

def ingest_documents(docs_dir: str = DOCS_DIR) -> List[Dict[str, Any]]:
    """Full ingestion: load → clean → chunk."""
    raw_docs = load_documents(docs_dir)
    all_chunks = []

    for doc in raw_docs:
        cleaned = clean_text(doc["text"])
        chunks = split_chunks(cleaned, doc["source"])
        all_chunks.extend(chunks)
        logger.debug(f"{doc['source']} → {len(chunks)} chunks")

    logger.info(f"Total chunks: {len(all_chunks)}")
    return all_chunks
