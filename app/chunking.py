"""Load documents and split them into overlapping chunks.

Why chunk? An embedding represents one piece of text as one vector. A whole
50-page PDF squashed into one vector loses detail, so we cut documents into
~1000-character pieces and search over those instead.

This module has no heavy dependencies (pypdf is imported only when a PDF is
read), so its tests run without Ollama or the vector database.
"""
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: str        # stable id, e.g. "notes.md::3"
    text: str
    source: str    # path of the file inside the documents folder
    index: int     # position of the chunk within that file


def read_text(path: Path) -> str:
    """Return the plain text of a .txt, .md, or .pdf file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported here so tests don't need it

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _last_sentence_end(text: str, start: int, end: int) -> int:
    """Position just after the last ". ", "? " or "! " in text[start:end], or -1."""
    last = max(text.rfind(mark, start, end) for mark in (". ", "? ", "! "))
    return -1 if last == -1 else last + 1


def _find_end(text: str, start: int, size: int, done: int) -> int:
    """Where a chunk should stop: after a sentence, else after a word.

    Always past `done`, so every chunk adds something new.
    """
    limit = start + size
    if limit >= len(text):
        return len(text)
    sentence = _last_sentence_end(text, start, limit)
    if sentence > max(done, start + size * 0.8):
        return sentence
    space = text.rfind(" ", start, limit + 1)
    # A word longer than half a chunk has to be cut somewhere.
    return space if space > max(done, start + size * 0.5) else limit


def _find_start(text: str, earliest: int, target: int) -> int:
    """Where the next chunk should begin: back up to a sentence, else a word.

    Going back, never forward, keeps the whole sentence or word in the overlap.
    """
    sentence = _last_sentence_end(text, earliest, target + 1)
    if sentence != -1:
        return sentence
    space = text.rfind(" ", earliest, target + 1)
    return space if space != -1 else target


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of about `size` characters.

    The end of each chunk repeats at the start of the next, so nothing that
    sits on a boundary is lost. The repeat is about `overlap` characters, and
    up to twice that when it takes more to reach the start of a sentence.
    Words are never cut, unless one is longer than half a chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = " ".join(text.split())  # collapse whitespace and newlines
    chunks: list[str] = []
    start = done = 0  # done: how much of the text is already in a chunk
    while start < len(text):
        end = _find_end(text, start, size, done)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        # Always move forward, and leave room for at least one new character.
        done = end + 1 if text[end] == " " else end
        earliest = max(done - 2 * overlap, done - size + 1, start + 1)
        start = _find_start(text, earliest, max(done - overlap, earliest))
    return chunks


def chunk_file(path: Path, size: int, overlap: int, name: str | None = None) -> list[Chunk]:
    """Split one file. `name` tells apart files called the same in different folders."""
    name = name or path.name
    pieces = split_text(read_text(path), size, overlap)
    return [Chunk(f"{name}::{i}", p, name, i) for i, p in enumerate(pieces)]


def find_documents(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
