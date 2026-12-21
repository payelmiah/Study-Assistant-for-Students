"""LLM client for the Hugging Face Inference Providers router (OpenAI-compatible API).

Any OpenAI-compatible endpoint works: set HF_BASE_URL and HF_MODEL, e.g. a local
Ollama or vLLM server.
"""
from typing import Protocol

import requests

from app.config import get_settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 800) -> str: ...


class HuggingFaceLLM:
    def __init__(self, token: str, model: str, base_url: str, timeout: float = 60):
        self.token, self.model, self.base_url, self.timeout = token, model, base_url, timeout

    def complete(self, system: str, user: str, max_tokens: int = 800) -> str:
        try:
            resp = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.token}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.3,
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Could not reach the model provider: {exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"Model provider returned {resp.status_code}: {resp.text[:300]}")
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("Unexpected response format from the model provider") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("The model returned an empty answer")
        return content.strip()


_llm: LLM | None = None


def get_llm() -> LLM | None:
    """Return the configured LLM, or None when no token is set (offline mode)."""
    global _llm
    if _llm is None:
        s = get_settings()
        if s.hf_token:
            _llm = HuggingFaceLLM(s.hf_token, s.hf_model, s.hf_base_url, s.request_timeout)
    return _llm


def set_llm(llm: LLM | None) -> None:
    """Override the LLM (used in tests and for custom backends)."""
    global _llm
    _llm = llm
