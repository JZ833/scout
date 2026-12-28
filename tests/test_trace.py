"""The recorder must label calls correctly and stay out of the way."""
import httpx
import pytest

from app import llm, trace
from app.agents import Checker, Planner, Source, Verdict, Writer
from app.claims import Claim

SOURCES = [Source(1, "a::0", "a.md", "Cats sleep 15 hours.")]


@pytest.fixture
def ollama(monkeypatch):
    """A fake Ollama that reports token counts, like the real one."""
    def post(url, json, timeout):
        content = '{"supported": true, "reason": "ok", "sub_questions": ["a"]}'
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "message": {"content": content}, "prompt_eval_count": 100, "eval_count": 7})
    monkeypatch.setattr(llm.httpx, "post", post)


def test_every_agent_labels_its_own_calls(ollama):
    problem = Verdict("Cats sleep 20 hours.", [1], "unsupported", "No.")
    with trace.record() as calls:
        Planner().run("How long do cats sleep?")
        Writer().run("q", ["a"], SOURCES)
        list(Checker().run([Claim("Cats sleep 15 hours.", [1])] * 2, SOURCES))
        Writer().revise("q", "report", [problem], SOURCES)
        llm.chat([])
    assert [c.step for c in calls] == ["planner", "writer", "checker", "checker", "writer (fix)", "other"]
    assert (calls[0].tokens_in, calls[0].tokens_out) == (100, 7)


def test_label_does_not_leak_while_the_checker_is_paused(ollama):
    with trace.record() as calls:
        verdicts = Checker().run([Claim("Cats sleep.", [1])] * 2, SOURCES)
        next(verdicts)
        llm.chat([])
    assert [c.step for c in calls] == ["checker", "other"]


def test_nothing_is_kept_outside_a_recording(ollama):
    with trace.record() as calls:
        pass
    llm.chat([])
    assert calls == []


def test_old_ollama_without_token_counts_still_works(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda url, json, timeout: httpx.Response(
        200, json={"message": {"content": "hi"}}, request=httpx.Request("POST", url)))
    with trace.record() as calls:
        assert llm.chat([]) == "hi"
    assert calls[0].tokens_in == 0


def test_totals_add_up_per_step():
    call = {"step": "checker", "model": "m", "seconds": 1.5, "tokens_in": 10, "tokens_out": 2}
    assert trace.totals([call, call, {**call, "step": "writer"}]) == {
        "checker": {"calls": 2, "seconds": 3.0, "tokens_in": 20, "tokens_out": 4},
        "writer": {"calls": 1, "seconds": 1.5, "tokens_in": 10, "tokens_out": 2}}
