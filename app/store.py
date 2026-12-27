"""The vector database layer (Chroma).

Ingest:   chunks -> embeddings (via Ollama) -> saved in Chroma
Search:   question -> embedding -> Chroma finds the closest chunks

"Closest" means smallest cosine distance between vectors: text with similar
meaning ends up with vectors pointing in similar directions.
"""
from pathlib import Path

import chromadb

from . import config, llm
from .chunking import chunk_file, find_documents

_client = None


def _collection():
    global _client
    if _client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def ingest_folder(folder: Path, batch_size: int = 32) -> dict:
    """Chunk, embed, and store every supported document in `folder`.

    Uses upsert with stable ids, so re-running ingest updates documents
    instead of creating duplicates.
    """
    col = _collection()
    files = find_documents(folder)
    total = 0
    for path in files:
        chunks = chunk_file(path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            col.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=llm.embed([c.text for c in batch]),
                metadatas=[{"source": c.source, "index": c.index} for c in batch],
            )
        total += len(chunks)
    return {"files": [p.name for p in files], "chunks": total}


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
        {"id": cid, "text": doc, "source": meta["source"], "distance": round(dist, 4)}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def count() -> int:
    return _collection().count()
