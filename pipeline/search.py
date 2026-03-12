import logging
from typing import List, Dict, Any

from config import TOP_K, SIMILARITY_THRESHOLD
from embeddings.embedder import Embedder
from vectordb.faiss_db import FAISSVectorDB

logger = logging.getLogger(__name__)

class SemanticSearch:
    """
    Wraps the Embedder + FAISSVectorDB to provide a high-level
    semantic search interface.
    """

    def __init__(self, embedder: Embedder, vector_db: FAISSVectorDB):
        self.embedder = embedder
        self.vector_db = vector_db

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """Embed query and retrieve top-k relevant chunks."""
        logger.info(f"Searching for: '{query}'")
        query_vec = self.embedder.embed_query(query)
        results = self.vector_db.search(query_vec, top_k=top_k)

        filtered = [r for r in results if r["score"] <= threshold * 1000]
        if not filtered:
            filtered = results

        logger.info(f"Retrieved {len(filtered)} chunk(s)")
        return filtered

    def build_context(self, results: List[Dict[str, Any]]) -> str:
        """Concatenate retrieved chunks into a single context string."""
        parts = []
        for i, r in enumerate(results, 1):
            parts.append(f"[Source {i}: {r['source']}]\n{r['text']}")
        return "\n\n".join(parts)
