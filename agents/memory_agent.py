import logging
from collections import deque
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class MemoryAgent:
    """
    Maintains a sliding window of conversation turns to provide
    short-term memory context to the LLM.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._history: deque = deque(maxlen=max_turns)
        logger.info(f"MemoryAgent initialised (window={max_turns})")

    def add_turn(self, query: str, answer: str) -> None:
        self._history.append({"role_user": query, "role_assistant": answer})
        logger.debug(f"[MemoryAgent] Turn added. History length: {len(self._history)}")

    def get_history(self) -> List[Dict[str, str]]:
        return list(self._history)

    def format_for_context(self) -> str:
        """Return history as a readable string to prepend to LLM context."""
        if not self._history:
            return ""
        parts = ["=== Conversation History ==="]
        for turn in self._history:
            parts.append(f"User: {turn['role_user']}")
            parts.append(f"Assistant: {turn['role_assistant']}")
        parts.append("=== End of History ===")
        return "\n".join(parts)

    def clear(self) -> None:
        self._history.clear()
        logger.info("[MemoryAgent] History cleared")

    @property
    def is_empty(self) -> bool:
        return len(self._history) == 0
