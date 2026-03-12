import logging
from typing import List, Dict, Any

from pipeline.search import SemanticSearch
from config import TOP_K

logger = logging.getLogger(__name__)

class RetrieverAgent:
    """
    Agent responsible for retrieving relevant document chunks
    given a natural language query.
    """

    def __init__(self, search: SemanticSearch, top_k: int = TOP_K):
        self.search = search
        self.top_k = top_k
        logger.info("RetrieverAgent initialised")

    def run(self, query: str) -> Dict[str, Any]:
        logger.info(f"[RetrieverAgent] Query: {query}")
        results = self.search.search(query, top_k=self.top_k)
        context = self.search.build_context(results)
        return {
            "query": query,
            "chunks": results,
            "context": context,
        }
