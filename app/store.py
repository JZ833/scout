"""The vector database layer (Chroma).

Ingest:   chunks -> embeddings (via Ollama) -> saved in Chroma
Search:   question -> embedding -> Chroma finds the closest chunks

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

_client = None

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
        return _ingest(folder, batch_size)


def _ingest(folder: Path, batch_size: int) -> dict:
    col = _collection()
    names = []
    current: set[str] = set()
    # Verdicts from last time, so only new sentences go to the model.
    version, known = guard.version(), {}
    old = col.get(where={"guard": version}, include=["documents", "metadatas"])
    for text, meta in zip(old["documents"], old["metadatas"]):
        known.update(guard.verdicts(text, json.loads(meta["orders"])))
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
                metadatas=[{"source": c.source, "index": c.index, "guard": version,
                            "orders": json.dumps(guard.check(c.text, known))} for c in batch],
            )
        current.update(c.id for c in chunks)

    stale = [cid for cid in col.get(include=[])["ids"] if cid not in current]
    for i in range(0, len(stale), 500):
        col.delete(ids=stale[i : i + 500])
    return {"files": names, "chunks": len(current), "removed": len(stale)}


def search(question: str, k: int | None = None) -> list[dict]:
    """Return the k chunks most similar to the question."""
    col = _collection()
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=llm.embed([question]),
        n_results=min(k or config.TOP_K, col.count()),
    )
    return [
        {"id": cid, "text": doc, "source": meta["source"], "distance": round(dist, 4),
         # An index made before the guard existed has no verdicts yet.
         "orders": json.loads(meta["orders"]) if "orders" in meta else guard.find_orders(doc)}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def count() -> int:
    return _collection().count()


def documents() -> list[dict]:
    """Return each indexed document with its number of passages."""
    counts = Counter(m["source"] for m in _collection().get(include=["metadatas"])["metadatas"])
    return [{"name": name, "passages": n} for name, n in sorted(counts.items())]
