"""Records what each model call cost: which agent made it, how long, how many tokens.

Nothing is recorded unless someone asks for it with record(), so the normal
app pays nothing for this. Only numbers are kept, never prompts or documents.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class Call:
    step: str           # which agent asked, e.g. "writer"
    model: str
    seconds: float
    tokens_in: int
    tokens_out: int


_calls: ContextVar[list[Call] | None] = ContextVar("calls", default=None)
_step: ContextVar[str] = ContextVar("step", default="other")


@contextmanager
def record() -> Iterator[list[Call]]:
    """Collect every model call made inside the with block."""
    calls: list[Call] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Label the model calls made inside the with block.

    Wrap only the call itself, never a yield: a paused generator would leave
    its label on whatever runs next.
    """
    token = _step.set(name)
    try:
        yield
    finally:
        _step.reset(token)


def add(model: str, seconds: float, tokens_in: int, tokens_out: int) -> None:
    calls = _calls.get()
    if calls is not None:
        calls.append(Call(_step.get(), model, round(seconds, 2), tokens_in, tokens_out))


def totals(calls: list[dict]) -> dict[str, dict]:
    """Add up saved calls per step, in the order the steps first ran."""
    out: dict[str, dict] = {}
    for c in calls:
        t = out.setdefault(c["step"], {"calls": 0, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0})
        t["calls"] += 1
        for key in ("seconds", "tokens_in", "tokens_out"):
            t[key] += c[key]
    return out
