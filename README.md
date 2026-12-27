# Scout

A local research assistant: load documents, ask questions, get answers with citations. Everything runs on your own machine through [Ollama](https://ollama.com), and no data leaves the computer.

**Status:** Week 1 of 4. Retrieval-augmented question answering is working. Multi-agent research (planner, researcher, writer, checker), the evaluation suite, and the web UI come next.

## How it works

```
INGEST   data/docs/*.pdf|md|txt ──► split into chunks ──► embed (Ollama) ──► Chroma vector DB
ASK      question ──► embed ──► top-k similar chunks ──► chat model answers, citing [1] [2] ...
```

| File | Role |
|---|---|
| `app/config.py` | Settings from environment variables |
| `app/chunking.py` | Reads documents and splits them into overlapping chunks |
| `app/llm.py` | Minimal client for Ollama's `/api/embed` and `/api/chat` |
| `app/store.py` | Stores and searches embeddings in Chroma |
| `app/main.py` | FastAPI endpoints: `/health`, `/ingest`, `/upload`, `/ask` |

## Run it (Windows, no Docker)

Requires Python 3.12 and Ollama.

```powershell
ollama pull qwen3.5:9b-q4_K_M   # skip if already installed
ollama pull nomic-embed-text
py -3.12 -m venv .venv          # or: py -V:Astral/CPython3.12.16 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs, run `POST /ingest`, then `POST /ask` with a question such as `{"question": "What are the two stages of a RAG system?"}`.

## Run it with Docker

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M
docker compose exec ollama ollama pull nomic-embed-text
```

## Tests

```powershell
pytest -q
```

## Roadmap

- [x] Week 1: ingestion, vector search, cited answers, FastAPI, Docker
- [ ] Week 2: planner, researcher, writer, and checker agents
- [ ] Week 3: evaluation set and citation-accuracy metrics
- [ ] Week 4: TypeScript/React UI with live agent progress, demo video
