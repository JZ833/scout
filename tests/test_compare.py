"""Comparing two runs must notice damage that the totals hide."""
import json

import pytest

from evals import check_checker, compare


def result(qid, correct=True, cited=True, calls=()):
    fact = {"fact": "f", "retrieved": True, "stated": correct, "cited": cited}
    return {"id": qid, "seconds": 2.0, "calls": list(calls),
            "score": {"correct": correct, "facts": [fact], "needless_gap": False}}


def by_id(*results):
    return {r["id"]: r for r in results}


def test_same_total_but_a_different_question_broke():
    old = by_id(result("a"), result("b", correct=False, cited=False))
    new = by_id(result("a", correct=False, cited=False), result("b"))
    found = compare.changes(old, new)
    assert (found["broken"], found["fixed"]) == (["a"], ["b"])
    assert "| questions fully right | 1/2 | 1/2 |" in compare.table(old, new)


def test_right_answer_with_a_worse_source_is_reported():
    found = compare.changes(by_id(result("a")), by_id(result("a", cited=False)))
    assert found["broken"] == [] and found["lost a correct source"] == ["a"]


def test_only_shared_questions_are_counted():
    old, new = by_id(result("a"), result("b")), by_id(result("a"), result("c"))
    assert compare.changes(old, new)["not in both"] == ["b", "c"]
    assert "| questions fully right | 1/1 | 1/1 |" in compare.table(old, new)


def test_results_saved_before_recording_existed():
    old = by_id({k: v for k, v in result("a").items() if k != "calls"})
    call = {"step": "writer", "model": "m", "seconds": 1.0, "tokens_in": 1200, "tokens_out": 30}
    table = compare.table(old, by_id(result("a", calls=[call])))
    assert "| tokens | not recorded | 1,200 in, 30 out |" in table
    assert "| writer | 1 | 1 | 1,200 | 30 |" in compare.step_table([result("a", calls=[call])])


def test_a_quick_run_never_becomes_the_baseline(tmp_path):
    for name, ids in [("1", "ab"), ("2", "ab"), ("3", "a"), ("4", "ab")]:
        text = "\n".join(json.dumps(result(i)) for i in ids)
        (tmp_path / f"{name}.jsonl").write_text(text, encoding="utf-8")
    assert [p.stem for p in compare.newest_full(tmp_path)] == ["2", "4"]


def test_broken_question_stops_the_change(tmp_path, monkeypatch, capsys):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    good.write_text(json.dumps(result("a")), encoding="utf-8")
    bad.write_text(json.dumps(result("a", correct=False)), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["compare", str(good), str(good)])
    compare.main()
    monkeypatch.setattr("sys.argv", ["compare", str(good), str(bad)])
    with pytest.raises(SystemExit) as stop:
        compare.main()
    assert stop.value.code  # not 0, so a script can stop on it


def test_checker_score_keeps_misses_and_false_alarms_apart():
    # A checker that says "supported" to everything.
    judged = [{"supported": s, "trap": t, "right": s}
              for s, t in [(True, "exact"), (True, "exact"), (False, "number"), (False, "swap")]]
    assert check_checker.summarize(judged) == {
        "false claims caught": (0, 2), "true claims accepted": (2, 2),
        "- number": (0, 1), "- swap": (0, 1)}


def test_checker_that_gives_no_answer_is_wrong(tmp_path, monkeypatch):
    (tmp_path / "cats.md").write_text("Cats sleep 15 hours a day.", encoding="utf-8")
    item = {"id": "x", "doc": "cats.md", "quote": "15 hours", "claim": "Cats sleep 20 hours.",
            "supported": False, "trap": "number"}
    for reply, right in [({"supported": False, "reason": "No."}, True), (None, False)]:
        monkeypatch.setattr("app.llm.chat_json", lambda m, s, reply=reply: reply)
        assert check_checker.judge(item, tmp_path)["right"] is right


def test_old_reports_are_scored_with_todays_key():
    question = {"id": "a", "kind": "fact", "facts": [{"fact": "15 hours", "match": [r"\b15\b"]}]}
    saved = {"id": "a", "report": "They sleep 15 hours [1].", "sources": [{"n": 1, "text": "15 hours"}],
             "score": {"correct": False, "facts": []}}  # an old score, without needless_gap
    score = compare.rescore({"a": saved}, [question])["a"]["score"]
    assert score["correct"] and score["needless_gap"] is False
    assert saved["score"]["correct"] is False  # the saved result itself is untouched


def test_planted_claims_are_balanced_and_use_known_quotes():
    claims = check_checker.load_claims()
    known = {(f["doc"], f["quote"]) for q in compare.load_questions() + compare.load_questions(compare.HARD) for f in q["facts"]}
    assert len({c["id"] for c in claims}) == len(claims) == 56
    assert sum(c["supported"] for c in claims) == 28
    assert all((c["doc"], c["quote"]) in known for c in claims)


@pytest.mark.skipif(not check_checker.CORPUS.exists(), reason="the test documents are private")
def test_every_planted_claim_has_a_passage():
    for c in check_checker.load_claims():
        assert check_checker.find_passage(c["doc"], c["quote"], check_checker.CORPUS)
