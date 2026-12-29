"""Shared test setup.

No test may reach the real Ollama: that would load a model onto the graphics
card and make results change from run to run.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, llm  # noqa: E402


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("A test tried to call the real Ollama")

    # Judging sentences needs the model. Tests about that switch it back on.
    monkeypatch.setattr(config, "CHECK_ORDERS", False)
    monkeypatch.setattr(llm.httpx, "post", blocked)
    monkeypatch.setattr(llm.httpx, "get", blocked)
