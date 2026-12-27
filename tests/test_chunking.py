"""Tests for chunking. They need no Ollama and no database.

Run: pytest -q
"""
import random
import string
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import chunk_file, split_text  # noqa: E402


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", size=100, overlap=10) == ["Hello world."]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n  ", size=100, overlap=10) == []


def test_chunks_respect_size():
    text = "word " * 2000
    for chunk in split_text(text, size=200, overlap=20):
        assert len(chunk) <= 200


def test_overlap_repeats_text_between_chunks():
    text = "".join(chr(65 + i % 26) for i in range(500))  # no sentence breaks
    chunks = split_text(text, size=100, overlap=20)
    assert chunks[0][-20:] == chunks[1][:20]


def test_nothing_is_lost():
    text = "".join(chr(65 + i % 26) for i in range(1234))
    chunks = split_text(text, size=100, overlap=0)
    assert "".join(chunks) == text


def test_prefers_sentence_boundary():
    text = "A" * 90 + ". " + "B" * 50
    first = split_text(text, size=100, overlap=10)[0]
    assert first.endswith(".")


def test_words_are_never_cut():
    text = " ".join(f"word{i}" for i in range(600))  # no sentence breaks
    words = set(text.split())
    chunks = split_text(text, size=200, overlap=30)
    assert len(chunks) > 10
    assert all(set(c.split()) <= words for c in chunks)


def test_overlap_starts_at_a_sentence():
    text = " ".join(f"This is sentence number {i}." for i in range(100))
    for chunk in split_text(text, size=300, overlap=40):
        assert chunk.startswith("This is") and chunk.endswith(".")


def test_any_text_and_settings_keep_every_word_and_finish():
    rng = random.Random(7)
    for _ in range(300):
        # Random letters, so 12 characters are enough to find a chunk's place.
        text = " ".join("".join(rng.choices(string.ascii_letters, k=rng.choice([1, 3, 8, 90])))
                        + rng.choice(["", "", ".", "?"]) for _ in range(rng.randint(1, 80)))
        size = rng.randint(12, 120)
        overlap = rng.randint(0, size - 1)
        chunks = split_text(text, size, overlap)
        assert all(0 < len(c) <= size for c in chunks)
        # Walk the chunks through the text: no gaps, and always something new.
        done = 0
        for chunk in chunks:
            at = text.rfind(chunk, 0, done + 1 + len(chunk))
            assert at != -1
            assert text[done:at].strip() == ""
            assert at + len(chunk) > done
            done = at + len(chunk)
        assert done == len(text)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_bad_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size=size, overlap=overlap)


def test_chunk_file_ids(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("x" * 250, encoding="utf-8")
    chunks = chunk_file(f, size=100, overlap=0)
    assert [c.id for c in chunks] == ["notes.md::0", "notes.md::1", "notes.md::2"]
    assert all(c.source == "notes.md" for c in chunks)
