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
    source: str    # file name the chunk came from
    index: int     # position of the chunk within that file


def read_text(path: Path) -> str:
    """Return the plain text of a .txt, .md, or .pdf file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported here so tests don't need it

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of about `size` characters.

    Each new chunk starts `size - overlap` characters after the previous one,
    so the last `overlap` characters of a chunk repeat at the start of the
    next. We prefer to cut at a paragraph or sentence break near the end of
    the window so chunks don't stop mid-sentence.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = " ".join(text.split())  # collapse whitespace and newlines
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Look for a natural break in the last 20% of the window.
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut > size * 0.8:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # always move forward
    return chunks


def chunk_file(path: Path, size: int, overlap: int) -> list[Chunk]:
    pieces = split_text(read_text(path), size, overlap)
    return [Chunk(f"{path.name}::{i}", p, path.name, i) for i, p in enumerate(pieces)]


def find_documents(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
