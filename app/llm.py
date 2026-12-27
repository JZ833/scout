"""A tiny client for Ollama's HTTP API.

We call two endpoints:
  POST /api/embed  -> turns text into vectors (lists of numbers)
  POST /api/chat   -> asks the chat model a question

Talking to the HTTP API directly (instead of a wrapper library) keeps it
obvious what is happening, which is easier to explain in an interview.
"""
import httpx

from . import config

# Local models can be slow on CPU, so allow a long timeout.
_TIMEOUT = httpx.Timeout(300.0)


def embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per input text."""
    resp = httpx.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": texts},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def chat(messages: list[dict], temperature: float = 0.2) -> str:
    """Send a conversation to the chat model and return its reply text.

    messages looks like: [{"role": "system", "content": "..."},
                          {"role": "user", "content": "..."}]
    A low temperature keeps answers focused on the provided sources.
    """
    resp = httpx.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.CHAT_MODEL,
            "messages": messages,
            "stream": False,
            # Reasoning models (e.g. Qwen 3.x) "think" before answering, which
            # is slow on a laptop. Retrieval answers rarely need it.
            "think": config.THINK,
            "options": {"temperature": temperature},
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def is_up() -> bool:
    """True if the Ollama server answers."""
    try:
        return httpx.get(f"{config.OLLAMA_URL}/api/tags", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False
