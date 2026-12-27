"""Check what we send to Ollama, using a fake HTTP reply."""
import runpy

import httpx
import pytest

from app import config, llm

SCHEMA = {"type": "object"}


@pytest.fixture
def reply_with(monkeypatch):
    sent = {}

    def setup(content):
        def post(url, json, timeout):
            sent.update(url=url, **json)
            return httpx.Response(200, json={"message": {"content": content}},
                                  request=httpx.Request("POST", url))
        monkeypatch.setattr(llm.httpx, "post", post)
        return sent

    return setup


def test_default_address_skips_the_slow_localhost_lookup(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    assert runpy.run_path(config.__file__)["OLLAMA_URL"] == "http://127.0.0.1:11434"


def test_chat_sets_context_size_and_no_format(reply_with):
    sent = reply_with("hello")
    assert llm.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert sent["options"]["num_ctx"] == config.NUM_CTX
    assert "format" not in sent


def test_chat_json_sends_schema_and_parses(reply_with):
    sent = reply_with('{"a": 1}')
    assert llm.chat_json([], SCHEMA) == {"a": 1}
    assert sent["format"] == SCHEMA


@pytest.mark.parametrize("bad", ["not json", '{"cut off": ', "[1, 2]", ""])
def test_chat_json_returns_none_for_unusable_replies(reply_with, bad):
    reply_with(bad)
    assert llm.chat_json([], SCHEMA) is None
