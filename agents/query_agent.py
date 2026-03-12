import logging
from typing import Dict, Any, Optional

from agents.retriever_agent import RetrieverAgent
from agents.llm_agent import LLMAgent
from agents.memory_agent import MemoryAgent

logger = logging.getLogger(__name__)

class QueryAgent:
    """
    Top-level orchestrator agent.
    Coordinates: RetrieverAgent → MemoryAgent → LLMAgent → Answer
    """

    def __init__(
        self,
        retriever: RetrieverAgent,
        llm: LLMAgent,
        memory: Optional[MemoryAgent] = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.memory = memory or MemoryAgent()
        logger.info("QueryAgent initialised")

    def run(self, query: str) -> Dict[str, Any]:
        logger.info(f"[QueryAgent] Processing query: '{query}'")

        retrieval = self.retriever.run(query)
        context = retrieval["context"]

        if not self.memory.is_empty:
            history_context = self.memory.format_for_context()
            context = f"{history_context}\n\n{context}"

        llm_result = self.llm.run(query, context)
        answer = llm_result["answer"]

        self.memory.add_turn(query, answer)

        sources = list({chunk["source"] for chunk in retrieval["chunks"]})

        result = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "chunks": retrieval["chunks"],
            "usage": llm_result["usage"],
        }

        logger.info(f"[QueryAgent] Answer generated ({llm_result['usage']['total_tokens']} tokens)")
        return result
