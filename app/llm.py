"""A tiny client for Ollama's HTTP API.

We call two endpoints:
  POST /api/embed  -> turns text into vectors (lists of numbers)
  POST /api/chat   -> asks the chat model a question

Talking to the HTTP API directly (instead of a wrapper library) keeps it
obvious what is happening, which is easier to explain in an interview.
"""
import json
import time

import httpx

from . import config, trace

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


def chat(messages: list[dict], temperature: float = 0.2, schema: dict | None = None) -> str:
    """Send a conversation to the chat model and return its reply text.

    messages looks like: [{"role": "system", "content": "..."},
                          {"role": "user", "content": "..."}]
    A low temperature keeps answers focused on the provided sources.
    schema is an optional JSON schema that Ollama forces the reply to follow.
    """
    body = {
        "model": config.CHAT_MODEL,
        "messages": messages,
        "stream": False,
        # Reasoning models (e.g. Qwen 3.x) "think" before answering, which
        # is slow on a laptop. Retrieval answers rarely need it.
        "think": config.THINK,
        "options": {"temperature": temperature, "num_ctx": config.NUM_CTX},
    }
    if schema is not None:
        body["format"] = schema
    start = time.perf_counter()
    resp = httpx.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=_TIMEOUT)
    resp.raise_for_status()
    reply = resp.json()
    trace.add(config.CHAT_MODEL, time.perf_counter() - start,
              reply.get("prompt_eval_count", 0), reply.get("eval_count", 0))
    return reply["message"]["content"]


def chat_json(messages: list[dict], schema: dict) -> dict | None:
    """Like chat(), but return parsed JSON, or None if the reply isn't usable.

    Even with a schema a reply can be cut off halfway, so callers must decide
    what to do with None instead of assuming the model behaved.
    """
    try:
        data = json.loads(chat(messages, temperature=0, schema=schema))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def is_up() -> bool:
    """True if the Ollama server answers."""
    try:
        return httpx.get(f"{config.OLLAMA_URL}/api/tags", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False
