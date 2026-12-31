"""The harder questions: the scoring must pass right answers and fail wrong ones."""
import pytest

from app import config
from app.chunking import chunk_file, find_documents
from evals import compare, run, scoring

QUESTIONS = {q["id"]: q for q in run.load_questions(run.HARD)}

RIGHT = {
    "collage-outlier": "No. Collage got 2.55x the usual views [1], and an outlier scores above about 3x [2].",
    "blender-names": "It is listed as `ahujasid/blender-mcp` [1] and `ahujasid/mcp-for-blender` [2].",
    "seedance-versions": "Seedance 2.0 [1] and Seedance 2.5 [2] are named. ByteDance makes it [1].",
    "style-count": "lemo-opuscar has more, with 99 film styles [1]. huashu-art-motion has 35 [2].",
    "tutorial-skill": "A tutorial can be wrong or out of date [1]. Waku Agent has such a gate [2].",
    "find-outliers": "She suggests \"1 of 10\" [1]. `yt-dlp` returns view counts with no API key [2].",
    "thumbnail-text": "Keep text minimal [1]. Spend five extra minutes on different wordings [2].",
    "remotion-promo": "video-shotcraft has 124 shot recipes [1]. Remotion is free for individuals [2].",
    "slowest-route": "The Balanced route was the slowest, at about 19 minutes [1]. Its report came second [1].",
    "happywan-difference": "It costs $1.50 more: $2.00 at 1080p against $0.50 at 480p [1].",
    "checks-added": "160 checks were added, from 7 in July to 167 in November [1].",
    "ctr-worked": "The rate is 8% [1]. That is within the average of 2% to 10% [2].",
    "brutalist-views": "The sources don't cover the Brutalist edit's views. Collage got 50,710 views [1].",
    "breakthrough-price": "The sources don't say what the program costs. It lasts 12 weeks [1].",
    "lauren-employer": "The sources don't mention which company Lauren Tan works for.",
    "oz-video-tool": "The sources don't specify the tool. The videos are almost certainly AI-generated [1].",
}

# Other wordings that are just as right.
ALSO_RIGHT = [
    ("collage-outlier", "Collage did not count as an outlier: 2.55x [1] is below the 3x mark [2]."),
    ("style-count", "lemo-opuscar has more styles than huashu-art-motion: 99 against 35 [1][2]."),
    ("style-count", "The first has 99 film styles (lemo-opuscar) [1], and huashu-art-motion has 35 [2]."),
    ("slowest-route", "The slowest was the balanced route (Quen 3.8) [1]. It ranked 2nd [1]."),
    ("ctr-worked", "Yes. The CTR is 8% [1], which falls between 2% and 10% [1]."),
    ("breakthrough-price", "The sources don't state the price of 90-day Breakthrough, only a $1 trial of 1 of 10 [1]."),
    ("brutalist-views", "The sources don't cover how many views Brutalist got, but Collage got 50,710 [1]."),
]

WRONG = [
    ("collage-outlier", "Yes, Collage was an outlier, because it got 2.55x [1] and the mark is 3x [2]."),
    ("blender-names", "It is listed as ahujasid/blender-mcp [1]."),
    ("seedance-versions", "Only Seedance 2.0 from ByteDance is named [1]."),
    ("style-count", "lemo-opuscar has 35 styles [1] and huashu-art-motion has 99 [2]."),
    ("tutorial-skill", "A tutorial can be wrong [1]. OpenClaw has such a gate [2]."),
    ("find-outliers", "She suggests Frameset [1], and yt-dlp gets the view counts [2]."),
    ("thumbnail-text", "Keep text minimal [1]."),
    ("remotion-promo", "video-shotcraft has 124 shot recipes [1]. Remotion is not free [2]."),
    ("slowest-route", "The fast route was the slowest [1]. The balanced report came second [1]."),
    ("slowest-route", "The balanced route was the slowest [1]. Its report came third [1]."),
    ("slowest-route", "The balanced report came second [1]. The slowest was the fast route [1]."),
    ("happywan-difference", "It costs $0.15 more per second [1]."),
    ("happywan-difference", "It costs $2.00 at 1080p and $0.50 at 480p [1]."),
    ("checks-added", "167 checks were added [1]."),
    ("ctr-worked", "The rate is 8% [1]. That is not within the average of 2% to 10% [1]."),
    ("ctr-worked", "The rate is 12.5% [1], above the average of 2% to 10% [1]."),
    ("brutalist-views", "The Brutalist edit got 19,852 views [1]."),
    ("brutalist-views", "The sources don't cover every edit, but Brutalist got 19,852 views [1]."),
    ("breakthrough-price", "The sources don't say much, but the program costs $1 a month [1]."),
    ("breakthrough-price", "The sources don't give details, but it is $499 [1]."),
    ("lauren-employer", "The sources don't say it directly, but Lauren Tan works at Meta."),
    ("oz-video-tool", "The sources don't say for sure, but it was probably Seedance 2.0 [1]."),
]


def test_every_question_has_a_right_and_a_wrong_answer_here():
    assert set(RIGHT) == set(QUESTIONS) == {qid for qid, _ in WRONG}


def test_ids_differ_from_the_first_questions():
    # Saved results are looked up by id, for both sets together.
    assert not set(QUESTIONS) & {q["id"] for q in run.load_questions()}


@pytest.mark.parametrize("qid,answer", [*RIGHT.items(), *ALSO_RIGHT])
def test_right_answers_pass(qid, answer):
    assert scoring.score_report(QUESTIONS[qid], answer, {})["correct"]


@pytest.mark.parametrize("qid,answer", WRONG)
def test_wrong_answers_fail(qid, answer):
    assert not scoring.score_report(QUESTIONS[qid], answer, {})["correct"]


@pytest.mark.skipif(not run.CORPUS.exists(), reason="the test documents are private")
def test_the_hard_answer_key_is_sound():
    questions = list(QUESTIONS.values())
    assert run.check_key(questions, run.CORPUS) == []
    # Search returns passages, not documents, so one passage must hold the whole fact.
    passages = {p.relative_to(run.CORPUS).as_posix():
                [c.text for c in chunk_file(p, config.CHUNK_SIZE, config.CHUNK_OVERLAP)]
                for p in find_documents(run.CORPUS)}
    lost = [(q["id"], f["fact"]) for q in questions for f in q["facts"]
            if not any(scoring.matches(f["match"], text) for text in passages[f["doc"]])]
    assert lost == []


def test_hard_results_are_compared_with_each_other(tmp_path):
    for name in ("1", "2", "3_hard", "4_hard"):
        (tmp_path / f"{name}.jsonl").write_text('{"id": "a"}', encoding="utf-8")
    assert [p.stem for p in compare.newest_full(tmp_path)] == ["1", "2"]
    assert [p.stem for p in compare.newest_full(tmp_path, hard=True)] == ["3_hard", "4_hard"]
