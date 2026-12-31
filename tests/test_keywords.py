"""Keyword search finds exact names, and is merged with the search by meaning."""
from app.keywords import KeywordIndex, merge, words

PASSAGES = {
    "a": "The video tool makes the video with the tool.",
    "b": "Seedance 2.5 looks more real but costs money.",
    "c": "The tool costs money, and the video costs time.",
}


def test_words_keep_version_numbers_and_split_names():
    assert words("Seedance 2.5, blender-mcp!") == ["seedance", "2.5", "blender", "mcp"]


def test_a_rare_name_beats_common_words():
    many = {**PASSAGES, **{f"more{i}": f"Video tool number {i} does the job." for i in range(20)}}
    assert KeywordIndex(many).rank("What does the Seedance video tool do?", 3)[0] == "b"


def test_passages_without_any_word_are_left_out():
    assert KeywordIndex(PASSAGES).rank("seedance", 3) == ["b"]
    assert KeywordIndex(PASSAGES).rank("zebra", 3) == []
    assert KeywordIndex({}).rank("seedance", 3) == []


def test_merge_prefers_what_both_lists_have():
    assert merge(["x", "both"], ["y", "both"])[0] == "both"
    assert merge(["x", "y"], []) == ["x", "y"]
