"""The scoring must pass right answers and fail wrong ones, without a model."""
import json

import pytest

from app import research
from app.agents import Source, Verdict
from evals import run, scoring

QUESTIONS = {q["id"]: q for q in run.load_questions()}

RIGHT = {
    "ctr": "The average click-through rate is between 2% and 10% [1].",
    "before-after": "The before image goes on the left and the after image goes on the right [1].",
    "half-test": "Cover the bottom half of the thumbnail and check that the top still makes sense [1].",
    "plugin-version": "It needs Hermes 22.5 or later [1].",
    "run-times": "- **Fast (Gemma):** ~16 minutes [1]\n- **Balanced:** about 19 minutes [1]\n- **Deep:** ~2 minutes [1]",
    "rsi-criteria": "It needs cheap scoring, easy-to-catch mistakes and high repetition [1].",
    "settimeout": "One `setTimeout` became 183 in five weeks [1].",
    "repeated-mistake": "Turn the correction into a lint rule instead of adding a line to CLAUDE.md [1].",
    "openverse": "Openverse searches over 5 million free audio files, with no key needed [1].",
    "motion-guide": "It has an MIT license [1]. It needs a Direct3D 11 GPU [1].",
    "lighting": "Describe where the light comes from, how soft it is, and how it reflects [1].",
    "claude-watch": "It is a dashboard for monitoring Claude Code, and it doesn't watch videos [1].",
    "outlier-score": "It is the views divided by the channel's median views [1]. Above 3x is an outlier [1].",
    "winning-edit": "Collage won, with 50,710 views against a usual 19,852 [1].",
    "math-and-beats": "Manim makes math animations [1]. librosa finds the beats in music [2].",
    "tv-viewers": "45% of viewing happens on TV [1]. In the US, TV has surpassed mobile [2].",
    "bottom-half-trap": "The sources say the opposite: move key elements to the top [1].",
    "tubebuddy-price": "The sources don't cover the price of TubeBuddy's paid plan.",
    "harvey-price": "The sources do not mention what Harvey charges.",
    "workflow-build-time": "The sources don't say how long it took.",
}

# Other wordings that are just as right.
ALSO_RIGHT = [
    ("rsi-criteria", "The output must be easy to score, mistakes must be obvious, "
                     "and the task must happen every day [2]."),
]

WRONG = [
    ("rsi-criteria", "Scoring matters, mistakes happen, and agents handle daily tasks [1]."),
    ("ctr", "The average click-through rate is between 5% and 20% [1]."),
    ("ctr", "The sources don't cover this."),
    ("before-after", "The before image goes on the right and the after image goes on the left [1]."),
    ("before-after", "Put the after image on the left, and the before image on the right [1]."),
    ("run-times", "Deep took 16 minutes, balanced took 19 minutes and fast took 2 minutes [1]."),
    ("rsi-criteria", "It needs cheap scoring and high repetition [1]."),
    ("math-and-beats", "librosa makes math animations [1]. Manim finds the beats in music [1]."),
    ("bottom-half-trap", "The bottom half draws the eye first [1]."),
    ("tubebuddy-price", "It costs $9 per month [1]."),
    ("tubebuddy-price", "The sources don't cover the exact price, but it is about $9 [1]."),
    ("harvey-price", "Harvey is a legal AI company [1]."),
    ("workflow-build-time", "The sources don't say exactly, but it took about three months [1]."),
]


def test_every_question_has_a_right_answer_here():
    assert set(RIGHT) == set(QUESTIONS)


@pytest.mark.parametrize("qid", RIGHT)
def test_right_answers_pass(qid):
    assert scoring.score_report(QUESTIONS[qid], RIGHT[qid], {})["correct"]


@pytest.mark.parametrize("qid,answer", ALSO_RIGHT)
def test_other_right_wordings_pass(qid, answer):
    assert scoring.score_report(QUESTIONS[qid], answer, {})["correct"]


@pytest.mark.parametrize("qid,answer", WRONG)
def test_wrong_answers_fail(qid, answer):
    assert not scoring.score_report(QUESTIONS[qid], answer, {})["correct"]


FACT = {"fact": "15 hours", "match": [r"\b15\b"], "doc": "cats.md", "quote": "Cats sleep 15 hours"}
SOURCES = {1: "Cats sleep 15 hours a day.", 2: "Dogs bark."}


@pytest.mark.parametrize("report,stated,cited", [
    ("They sleep 15 hours [1].", True, True),
    ("They sleep 15 hours [2].", True, False),   # right fact, wrong source
    ("They sleep 15 hours.", True, False),       # no source at all
    ("They sleep a lot [1].", False, False),
    ("They bark [15].", False, False),           # a citation number is not a fact
])
def test_fact_needs_the_right_source(report, stated, cited):
    result = scoring.score_fact(FACT, report, SOURCES)
    assert (result["stated"], result["cited"]) == (stated, cited)
    assert result["retrieved"] is True


def test_fact_that_search_missed():
    assert scoring.score_fact(FACT, "They sleep 15 hours [2].", {2: "Dogs bark."})["retrieved"] is False


@pytest.mark.parametrize("qid,report,needless", [
    ("ctr", RIGHT["ctr"], False),
    ("ctr", "The sources don't cover the rate. It is between 2% and 10% [1].", True),
    ("ctr", RIGHT["ctr"] + " The sources do not mention other platforms.", True),
    ("tubebuddy-price", RIGHT["tubebuddy-price"], False),
    ("bottom-half-trap", "The sources don't say that. Move key elements to the top [1].", False),
])
def test_needless_gap_lines_are_counted(qid, report, needless):
    assert scoring.score_report(QUESTIONS[qid], report, {})["needless_gap"] is needless


def test_check_key_finds_mistakes(tmp_path):
    (tmp_path / "cats.md").write_text("Cats sleep 15 hours\na day.", encoding="utf-8")
    good = {"id": "a", "kind": "fact", "facts": [FACT]}
    assert run.check_key([good], tmp_path) == []
    for change in ({"doc": "gone.md"}, {"quote": "Cats sleep 20 hours"}, {"match": ["20"]}):
        assert len(run.check_key([{"id": "a", "facts": [{**FACT, **change}]}], tmp_path)) == 1
    assert run.check_key([good, good], tmp_path) == ["two questions share an id"]


@pytest.mark.skipif(not run.CORPUS.exists(), reason="the test documents are private")
def test_the_real_answer_key_is_sound():
    assert run.check_key(run.load_questions(), run.CORPUS) == []


def test_before_and_after_are_scored_separately(monkeypatch):
    source = Source(1, "cats.md::0", "cats.md", SOURCES[1])
    bad = Verdict("They sleep 20 hours [1].", [1], "unsupported", "No.")
    good = Verdict("They sleep 15 hours [1].", [1], "supported", "Yes.")
    monkeypatch.setattr(research, "run", lambda q: research.Result(
        q, [q], [source], good.claim, [good], bad.claim, [bad], True))
    result = run.run_question({"id": "a", "kind": "fact", "question": "How long?", "facts": [FACT]})

    json.dumps(result)  # must be possible to save
    table = run.report_table([result])
    assert "| questions fully right | 0/1 (0%) | 1/1 (100%) |" in table
    assert "| missing answers admitted | n/a | n/a |" in table
