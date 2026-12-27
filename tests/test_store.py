"""The index must match the documents folder. Real Chroma, fake embeddings."""
import threading
import time

import pytest

from app import config, llm, store


@pytest.fixture
def docs(monkeypatch, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(config, "CHUNK_SIZE", 100)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(store, "_client", None)
    monkeypatch.setattr(llm, "embed", lambda texts: [[1.0, float(len(t))] for t in texts])
    return folder


def indexed():
    return sorted(store._collection().get()["ids"])


def test_shortened_document_leaves_nothing_behind(docs):
    (docs / "a.md").write_text("word " * 60)
    assert store.ingest_folder(docs)["chunks"] == 3
    (docs / "a.md").write_text("Short now.")
    assert store.ingest_folder(docs) == {"files": ["a.md"], "chunks": 1, "removed": 2}
    assert store._collection().get()["documents"] == ["Short now."]


def test_deleted_document_is_removed_and_others_stay(docs):
    (docs / "a.md").write_text("Keep me.")
    (docs / "b.md").write_text("Delete me.")
    store.ingest_folder(docs)
    (docs / "b.md").unlink()
    assert store.ingest_folder(docs)["removed"] == 1
    assert indexed() == ["a.md::0"]


def test_same_name_in_two_folders_are_both_kept(docs):
    for sub in ("x", "y"):
        (docs / sub).mkdir()
        (docs / sub / "notes.md").write_text(f"From {sub}.")
    store.ingest_folder(docs)
    assert indexed() == ["x/notes.md::0", "y/notes.md::0"]


def test_nothing_is_removed_when_embedding_fails(docs, monkeypatch):
    (docs / "a.md").write_text("First.")
    (docs / "b.md").write_text("Second.")
    store.ingest_folder(docs)
    (docs / "b.md").unlink()

    def down(texts):
        raise RuntimeError("Ollama is down")
    monkeypatch.setattr(llm, "embed", down)
    with pytest.raises(RuntimeError):
        store.ingest_folder(docs)
    assert indexed() == ["a.md::0", "b.md::0"]


def test_two_ingests_at_once_take_turns(docs, monkeypatch):
    (docs / "a.md").write_text("First.")
    active, most = 0, 0

    def slow_embed(texts):
        nonlocal active, most
        active += 1
        most = max(most, active)
        time.sleep(0.05)
        active -= 1
        return [[1.0, 1.0] for _ in texts]

    monkeypatch.setattr(llm, "embed", slow_embed)
    store._collection()
    threads = [threading.Thread(target=store.ingest_folder, args=(docs,)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1
