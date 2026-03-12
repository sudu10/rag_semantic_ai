import logging
import json
import requests
from typing import Dict, Any, List

from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL, MAX_TOKENS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information, say so honestly. "
    "Always cite the source(s) you used at the end of your answer."
)


class LLMAgent:

    def __init__(
        self,
        model: str = LLM_MODEL,
        max_tokens: int = MAX_TOKENS,
        reasoning: bool = True,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning = reasoning
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        logger.info(f"LLMAgent initialised — model: {model}, reasoning: {reasoning}")

    def _call(self, messages: List[Dict]) -> Dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "reasoning": {"enabled": self.reasoning},
        }
        response = requests.post(
            url=OPENROUTER_BASE_URL,
            headers=self.headers,
            data=json.dumps(payload),
            timeout=60,
        )
        response.raise_for_status()
        return response.json()

    def run(self, query: str, context: str) -> Dict[str, Any]:
        logger.info(f"[LLMAgent] Query: '{query}'")

        user_content = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        messages: List[Dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        first = self._call(messages)
        assistant_msg = first["choices"][0]["message"]

        messages.append({
            "role": "assistant",
            "content": assistant_msg.get("content"),
            "reasoning_details": assistant_msg.get("reasoning_details"),
        })
        messages.append({
            "role": "user",
            "content": "Are you sure? Review your answer against the context and correct any mistakes.",
        })

        second = self._call(messages)
        final_msg = second["choices"][0]["message"]
        answer = (final_msg.get("content") or "").strip()

        usage = second.get("usage", {})
        logger.info(f"[LLMAgent] Total tokens: {usage.get('total_tokens', 'N/A')}")

        return {
            "answer": answer,
            "model": self.model,
            "reasoning_details": final_msg.get("reasoning_details"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }
