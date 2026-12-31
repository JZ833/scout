"""The vector database layer (Chroma).

Ingest:   chunks -> embeddings (via Ollama) -> saved in Chroma
Search:   question -> embedding -> Chroma finds the closest chunks
          question -> words     -> keywords.py finds the chunks that contain them
          both lists are merged

"Closest" means smallest cosine distance between vectors: text with similar
meaning ends up with vectors pointing in similar directions.
"""
import json
import threading
from collections import Counter
from pathlib import Path

import chromadb

from . import config, guard, llm
from .chunking import chunk_file, find_documents
from .keywords import KeywordIndex, merge

_client = None
_CANDIDATES = 20  # how far down each list to look before merging them

# Built on the first search, and again after documents change.
_keyword_indexes: dict[Path, KeywordIndex] = {}
# Held while building, so a search can't save an index of the old passages
# after ingest has thrown it away.
_keyword_lock = threading.Lock()

# Ingest removes whatever it didn't just index, so two at once could delete
# each other's new passages.
_ingest_lock = threading.Lock()


def _collection():
    global _client
    if _client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def ingest_folder(folder: Path, batch_size: int = 32) -> dict:
    """Make the index match `folder`: add, update, and remove passages.

    Uses upsert with stable ids, so re-running ingest updates documents
    instead of creating duplicates. Passages from deleted or shortened
    documents are removed at the end, once everything else has worked.
    """
    with _ingest_lock:
        try:
            return _ingest(folder, batch_size)
        finally:  # also after a failure: some passages may have changed already
            with _keyword_lock:
                _keyword_indexes.pop(config.CHROMA_DIR, None)


def _ingest(folder: Path, batch_size: int) -> dict:
    col = _collection()
    names = []
    current: set[str] = set()
    # Verdicts from last time, so only new sentences go to the model.
    version, known = guard.version(), {}
    old = col.get(where={"guard": version}, include=["documents", "metadatas"])
    for text, meta in zip(old["documents"], old["metadatas"]):
        for part in (text, meta.get("section", "")):
            known.update(guard.verdicts(part, json.loads(meta["orders"])))
    for path in find_documents(folder):
        name = path.relative_to(folder).as_posix()
        names.append(name)
        chunks = chunk_file(path, config.CHUNK_SIZE, config.CHUNK_OVERLAP, name)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            col.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=llm.embed([c.text for c in batch]),
                # The model sees the section too, so it is checked for orders like the text.
                metadatas=[{"source": c.source, "index": c.index, "section": c.section, "guard": version,
                            "orders": json.dumps(guard.check(c.section, known) + guard.check(c.text, known))}
                           for c in batch],
            )
        current.update(c.id for c in chunks)

    stale = [cid for cid in col.get(include=[])["ids"] if cid not in current]
    for i in range(0, len(stale), 500):
        col.delete(ids=stale[i : i + 500])
    return {"files": names, "chunks": len(current), "removed": len(stale)}


def _keyword_index(col) -> KeywordIndex:
    with _keyword_lock:
        index = _keyword_indexes.get(config.CHROMA_DIR)
        if index is None:
            saved = col.get(include=["documents", "metadatas"])
            # With the file name and section: "Lauren Tan's talk" may be only in the heading.
            index = _keyword_indexes[config.CHROMA_DIR] = KeywordIndex({
                cid: f"{Path(meta['source']).stem}\n{meta.get('section', '')}\n{text}"
                for cid, text, meta in zip(saved["ids"], saved["documents"], saved["metadatas"])})
        return index


def _distance(a, b) -> float:
    """Cosine distance, the same number Chroma gives."""
    dot = sum(x * y for x, y in zip(a, b))
    return float(1 - dot / ((sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5 or 1))


def search(question: str, k: int | None = None) -> list[dict]:
    """Return the k chunks that fit the question best, by meaning and by words."""
    col = _collection()
    if col.count() == 0:
        return []
    k = min(k or config.TOP_K, col.count())
    [vector] = llm.embed([question])
    closest = col.query(query_embeddings=[vector], n_results=min(max(k, _CANDIDATES), col.count()), include=[])
    best = merge(closest["ids"][0], _keyword_index(col).rank(question, max(k, _CANDIDATES)))[:k]

    found = col.get(ids=best, include=["documents", "metadatas", "embeddings"])
    hits = {
        cid: {"id": cid, "text": doc, "source": meta["source"], "section": meta.get("section", ""),
              "distance": round(_distance(vector, embedding), 4),
              # An index made before the guard existed has no verdicts yet.
              "orders": json.loads(meta["orders"]) if "orders" in meta else guard.find_orders(doc)}
        for cid, doc, meta, embedding in zip(
            found["ids"], found["documents"], found["metadatas"], found["embeddings"])
    }
    return [hits[cid] for cid in best if cid in hits]  # Chroma returns them in its own order


def count() -> int:
    return _collection().count()


def documents() -> list[dict]:
    """Return each indexed document with its number of passages."""
    counts = Counter(m["source"] for m in _collection().get(include=["metadatas"])["metadatas"])
    return [{"name": name, "passages": n} for name, n in sorted(counts.items())]
