"""Scout API: ingest documents, ask questions, and run cited research reports.

Run:  uvicorn app.main:app --reload
Page: http://localhost:8000       (after `npm run build` in web/)
Docs: http://localhost:8000/docs  (FastAPI builds this page for you)
"""
import json
import shutil
from collections.abc import Iterator

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agents, config, llm, research, store
from .chunking import SUPPORTED

app = FastAPI(title="Scout", description="Local research assistant", version="0.3.0")

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.
Rules:
- Cite every claim with its source number in square brackets, e.g. [2].
- If the sources do not contain the answer, say "The sources don't cover this."
- Do not use outside knowledge.
- {agents.DATA_RULE}"""


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["What is retrieval-augmented generation?"])
    k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    n: int
    source: str
    id: str
    distance: float
    section: str           # the headings the passage starts under
    text: str
    orders: list[str]      # sentences kept from the model, see guard.py


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, examples=["How does RAG work, and how does it fail?"])


class ResearchSource(BaseModel):
    n: int
    id: str
    source: str
    text: str
    questions: list[str]
    orders: list[str]
    section: str


class ClaimVerdict(BaseModel):
    claim: str
    citations: list[int]
    status: str
    reason: str


class ResearchResponse(BaseModel):
    question: str
    sub_questions: list[str]
    report: str
    verdicts: list[ClaimVerdict]
    sources: list[ResearchSource]
    revised: bool
    supported_share: float | None        # null when the report makes no claims
    draft_supported_share: float | None


@app.exception_handler(httpx.HTTPError)
def ollama_error(request: Request, exc: httpx.HTTPError):
    """Say what is wrong instead of returning a bare 500."""
    return JSONResponse(status_code=503, content={"detail": _ollama_hint(exc)})


def _ollama_hint(exc: httpx.HTTPError) -> str:
    return f"Ollama call failed ({type(exc).__name__}). Is it running, with both models pulled?"


@app.get("/health")
def health():
    """Quick check that the API, Ollama, and the vector store are working."""
    return {"ollama": llm.is_up(), "chunks_indexed": store.count(),
            "chat_model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL}


@app.get("/documents")
def documents():
    """List the indexed documents."""
    return store.documents()


@app.post("/ingest")
def ingest():
    """Make the index match the .txt/.md/.pdf files in data/docs."""
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    return store.ingest_folder(config.DOCS_DIR)


@app.post("/upload")
def upload(file: UploadFile):
    """Save one document into data/docs and re-index."""
    name = file.filename or ""
    if not any(name.lower().endswith(ext) for ext in SUPPORTED):
        raise HTTPException(400, f"Supported types: {sorted(SUPPORTED)}")
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.DOCS_DIR / name.replace("/", "_").replace("\\", "_")
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return store.ingest_folder(config.DOCS_DIR)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Retrieve the most relevant chunks, then have the model answer from them."""
    hits = store.search(req.question, req.k)
    if not hits:
        raise HTTPException(404, "No documents indexed yet. POST /ingest first.")

    numbered = agents.format_sources(
        [agents.Source(i, h["id"], h["source"], h["text"], orders=h["orders"], section=h["section"]) for i, h in enumerate(hits, 1)])
    answer = llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n{numbered}\n\nQuestion: {req.question}"},
    ])
    return AskResponse(
        answer=answer,
        sources=[Source(n=i, **h) for i, h in enumerate(hits, 1)],
    )


def _rounded(share: float | None) -> float | None:
    return None if share is None else round(share, 3)


@app.post("/research", response_model=ResearchResponse)
def run_research(req: ResearchRequest):
    """Plan, research, write, and fact-check a report. Slow: many model calls."""
    try:
        return _response(research.run(req.question))
    except research.NoDocuments:
        raise HTTPException(404, "No documents indexed yet. POST /ingest first.")


def _response(result: research.Result) -> ResearchResponse:
    return ResearchResponse(
        question=result.question,
        sub_questions=result.sub_questions,
        report=result.report,
        verdicts=[ClaimVerdict(**vars(v)) for v in result.verdicts],
        sources=[ResearchSource(**vars(s)) for s in result.sources],
        revised=result.revised,
        supported_share=_rounded(research.supported_share(result.verdicts)),
        draft_supported_share=_rounded(research.supported_share(result.draft_verdicts)),
    )


@app.post("/research/stream")
def stream_research(req: ResearchRequest):
    """Like /research, but send one JSON line after every step.

    The last line is the full result, or {"type": "error"}. By the time a step
    fails the status code has already been sent, so errors travel in the stream.
    """
    return StreamingResponse(_event_lines(req.question), media_type="application/x-ndjson")


def _event_lines(question: str) -> Iterator[str]:
    try:
        for event in research.steps(question):
            yield json.dumps(event, default=_to_dict) + "\n"
    except research.NoDocuments:
        yield json.dumps({"type": "error", "detail": "No documents indexed yet."}) + "\n"
    except httpx.HTTPError as exc:
        yield json.dumps({"type": "error", "detail": _ollama_hint(exc)}) + "\n"


def _to_dict(value) -> dict:
    return _response(value).model_dump() if isinstance(value, research.Result) else vars(value)


# Last, because "/" would otherwise hide the routes above.
if config.WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=config.WEB_DIR, html=True), name="web")
