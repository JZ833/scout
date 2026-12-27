# Scout

A local research assistant: load documents, ask questions, get answers with citations. Everything runs on your own machine through [Ollama](https://ollama.com), and no data leaves the computer.

**Status:** Week 3 of 4. Question answering, the four-agent research pipeline, and an accuracy test are built. The first run got 18 of 20 questions fully right (see [Accuracy test](#accuracy-test)). The web UI comes next.

## How it works

```
INGEST   data/docs/*.pdf|md|txt ──► split into chunks ──► embed (Ollama) ──► Chroma vector DB
ASK      question ──► embed ──► top-k similar chunks ──► chat model answers, citing [1] [2] ...
```

```
RESEARCH question ──► Planner ──► Researcher ──► Writer ──► Checker ──► report + a verdict per claim
                                                   ▲           │
                                                   └─ fix once ┘
```

- **Planner** splits the question into sub-questions.
- **Researcher** searches the documents for each one and numbers the passages. It uses no chat model.
- **Writer** drafts a report that cites those numbers.
- **Checker** compares every claim with the sources it cites. Missing or made-up citations are caught by plain code; the model only judges whether a source supports a claim. A check that fails to run is reported as `unchecked`, never as a pass.

If the checker finds problems, the writer gets one chance to fix them, and the new version is kept only if it has fewer problems and a larger share of its claims hold up.

| File | Role |
|---|---|
| `app/agents.py` | The four agents |
| `app/research.py` | Runs the agents in order, with the single fix step |
| `app/claims.py` | Splits a report into claims and reads their citations |
| `app/config.py` | Settings from environment variables |
| `app/chunking.py` | Reads documents and splits them into overlapping chunks |
| `app/llm.py` | Minimal client for Ollama's `/api/embed` and `/api/chat` |
| `app/store.py` | Stores and searches embeddings in Chroma, and drops passages from deleted documents |
| `app/main.py` | FastAPI endpoints: `/health`, `/ingest`, `/upload`, `/ask`, `/research` |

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

The tests never call Ollama, so they need no graphics card.

## Accuracy test

```powershell
python -m evals.run --check   # check the answer key only, no graphics card needed
python -m evals.run           # the full test
```

20 questions with known answers: 12 single facts, 4 with several parts, 1 with a wrong premise, and 3 whose answer isn't in the documents. Scoring is plain text matching (`evals/scoring.py`), so the model never grades itself. Each report is scored twice, before and after the checker. Every expected fact has a word-for-word quote that must exist in the documents. The documents are private and not in the repository.

First run, 2026-12-27, `qwen3.5:9b-q4_K_M` on an RTX 5070 Ti, 196 passages:

| Measure | First draft | After the checker |
|---|---|---|
| questions fully right | 17/20 (85%) | 18/20 (90%) |
| facts found by search | 32/34 (94%) | 32/34 (94%) |
| facts stated in the report | 30/34 (88%) | 31/34 (91%) |
| stated facts with a correct source | 30/30 (100%) | 31/31 (100%) |
| missing answers admitted | 3/3 (100%) | 3/3 (100%) |

How to read this:

- It is one run of 20 questions, so a difference of one question (draft against checked) proves nothing yet.
- The automatic score was first 17/20. Reading every report showed one answer was right but worded differently from the key, so the key was corrected and the saved reports were scored again.
- Known weakness the score doesn't show: three correct reports also claimed the sources "don't cover" something they then answered.
- One miss was a search failure (the right passage was never found), and one was the writer skipping a fact it had.

## Roadmap

- [x] Week 1: ingestion, vector search, cited answers, FastAPI, Docker
- [x] Week 2: planner, researcher, writer, and checker agents
- [x] Week 3: evaluation set and citation-accuracy metrics
- [ ] Week 4: TypeScript/React UI with live agent progress, demo video
