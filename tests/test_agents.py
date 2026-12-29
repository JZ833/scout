"""Each agent alone, with a scripted model."""
import pytest

from app import config, llm, store
from app.agents import Checker, Planner, Researcher, Source, Verdict, Writer
from app.claims import split_claims

SOURCES = [Source(1, "a.md::0", "a.md", "Cats sleep 15 hours a day."),
           Source(2, "b.md::0", "b.md", "Dogs bark at strangers.")]


@pytest.fixture
def json_reply(monkeypatch):
    """Make llm.chat_json return a fixed reply, and record the prompts."""
    prompts = []

    def setup(reply):
        def fake(messages, schema):
            prompts.append(messages[-1]["content"])
            return reply
        monkeypatch.setattr(llm, "chat_json", fake)
        return prompts

    return setup


# --- Planner

def test_planner_cleans_and_caps(json_reply):
    many = [f"Question {i}?" for i in range(10)]
    json_reply({"sub_questions": [" What is A? ", "what is a?", "", 7, *many]})
    result = Planner().run("Big question")
    assert result[0] == "What is A?"
    assert len(result) == config.MAX_SUBQUESTIONS
    assert len({q.lower() for q in result}) == len(result)


@pytest.mark.parametrize("bad", [None, {}, {"sub_questions": []}, {"sub_questions": "What?"}])
def test_planner_falls_back_to_the_question(json_reply, bad):
    json_reply(bad)
    assert Planner().run("Big question") == ["Big question"]


# --- Researcher

def test_researcher_numbers_each_passage_once(monkeypatch):
    def hit(cid):
        return {"id": cid, "source": "a.md", "text": cid, "distance": 0.1, "orders": []}
    results = {"q1": [hit("x"), hit("y")], "q2": [hit("y"), hit("z")]}
    monkeypatch.setattr(store, "search", lambda q, k: results[q])

    sources = Researcher().run(["q1", "q2"])
    assert [(s.n, s.id) for s in sources] == [(1, "x"), (2, "y"), (3, "z")]
    assert sources[1].questions == ["q1", "q2"]


# --- Writer

def test_writer_gets_numbered_sources_and_problems(monkeypatch):
    prompts = []
    monkeypatch.setattr(llm, "chat", lambda m: prompts.append(m[-1]["content"]) or "  Report [1].  ")

    assert Writer().run("Q", ["sub one"], SOURCES) == "Report [1]."
    assert "[1] (a.md) Cats sleep" in prompts[0] and "sub one" in prompts[0]

    problem = Verdict("Cats fly [1].", [1], "unsupported", "Source says they sleep.")
    Writer().revise("Q", "Cats fly [1].", [problem], SOURCES)
    assert "Source says they sleep." in prompts[1]


# --- Checker

def check(report):
    return list(Checker().run(split_claims(report), SOURCES))


def test_checker_flags_missing_and_fake_citations_without_the_model():
    # chat_json is not faked here, so asking the model would raise.
    verdicts = check("Cats sleep. Dogs bark [9].")
    assert [v.status for v in verdicts] == ["uncited", "bad_citation"]


def test_checker_shows_the_model_only_the_cited_source(json_reply):
    prompts = json_reply({"supported": True, "reason": "Stated."})
    verdicts = check("Cats sleep 15 hours a day [1].")
    assert verdicts[0].status == "supported"
    assert "Cats sleep" in prompts[0] and "Dogs bark" not in prompts[0]


def test_checker_hides_citation_marks_from_the_model(json_reply):
    prompts = json_reply({"supported": True, "reason": "Stated."})
    verdict = check("Cats sleep [1] and dogs bark [1, 2].")[0]
    assert prompts[0].endswith("Claim: Cats sleep and dogs bark.")
    assert verdict.claim == "Cats sleep [1] and dogs bark [1, 2]."  # the report keeps them


def test_checker_reports_unsupported(json_reply):
    json_reply({"supported": False, "reason": "It says 15, not 20. }"})  # a stray brace is dropped
    verdict = check("Cats sleep 20 hours a day [1].")[0]
    assert (verdict.status, verdict.reason) == ("unsupported", "It says 15, not 20.")


@pytest.mark.parametrize("bad", [None, {}, {"supported": "true"}])
def test_failed_check_is_never_a_pass(json_reply, bad):
    json_reply(bad)
    assert check("Cats sleep [1].")[0].status == "unchecked"
