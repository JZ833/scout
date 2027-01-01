# Scout

A local research assistant: load documents, ask questions, get answers with citations. Everything runs on your own machine through [Ollama](https://ollama.com), and no data leaves the computer.

![The Scout page: four agents on a scale, a cited report, and its sources](docs/screenshot.png)

**Status:** Week 4 of 4. Question answering, the four-agent research pipeline, an accuracy test, and the web page are built. It gets 20 of 20 known questions right after fixes made on those same questions (see [Accuracy test](#accuracy-test)). The demo video comes next.

## How it works

```
INGEST   data/docs/*.pdf|md|txt ──► split into chunks ──► embed (Ollama) ──► Chroma vector DB
ASK      question ──► search by meaning + by keywords ──► top-k chunks ──► chat model answers, citing [1] [2] ...
```

```
RESEARCH question ──► Planner ──► Researcher ──► Writer ──► Checker ──► report + a verdict per claim
                                                   ▲           │
                                                   └─ fix once ┘
```

- **Planner** splits a broad question into sub-questions.
- **Researcher** searches the documents for the original question and each sub-question, and numbers the passages. It uses no chat model.
- **Writer** drafts a report that cites those numbers.
- **Checker** compares every claim with the sources it cites. Missing or made-up citations are caught by plain code; the model only judges whether a source supports a claim. A check that fails to run is reported as `unchecked`, never as a pass.

If the checker finds problems, the writer gets one chance to fix them, and the new version is kept only if it has fewer problems and a larger share of its claims hold up.

The page shows this live. `POST /research/stream` sends one line of JSON after every step, and the page builds its state from those events.

| File | Role |
|---|---|
| `web/src/run.ts` | Turns the events into what the page shows (one plain function, tested without a browser) |
| `web/src/api.ts` | Reads the event stream, even when a line arrives in pieces |
| `web/src/passage.ts` | Takes the Markdown marks out of a source passage so it is easy to read, without losing a word |
| `web/src/Warning.tsx` | Shows the reader every sentence that was left out |
| `web/src/Report.tsx` | Draws the report with clickable citations, and drops pictures and outside links |
| `app/agents.py` | The four agents |
| `app/research.py` | Runs the agents in order, with the single fix step, and yields an event after each |
| `app/guard.py` | Finds sentences in documents that look like orders to an AI, and keeps them from the model |
| `app/claims.py` | Splits a report into claims and reads their citations |
| `app/trace.py` | Records the time and tokens of each agent's model calls during a test |
| `app/config.py` | Settings from environment variables |
| `app/chunking.py` | Reads documents and splits them into overlapping chunks |
| `app/llm.py` | Minimal client for Ollama's `/api/embed` and `/api/chat` |
| `app/keywords.py` | Keyword search (BM25), and merging it with the search by meaning |
| `app/store.py` | Stores embeddings in Chroma, searches by meaning and by keywords, and drops passages from deleted documents |
| `app/main.py` | FastAPI endpoints: `/health`, `/documents`, `/ingest`, `/upload`, `/ask`, `/research`, `/research/stream`. Also serves the page |

## Design decisions

- **No agent framework.** Each agent is a small class with one job, and `app/research.py` runs them in order. The steps are fixed, so a framework would add code without removing any. Each agent can be tested alone.
- **Code decides what code can decide.** Missing and made-up citations are found without a model. The model gets one question it is needed for: does this source support this claim?
- **Search by meaning and by keywords.** Embeddings are weak at exact names. Keyword search is weak at other wordings. Their rankings are merged by position.
- **A passage keeps its heading.** The model sees which section a passage starts in, because the text alone may not say who or what it is about. Adding the heading to the embedding was tried and didn't help search, so it isn't there.
- **Work it out before judging.** If a claim has a number its sources don't state, or compares things, the checker has to write out the calculation or the order first. Code decides when that is needed.
- **One fix, kept only if it is better.** A writer and a checker that disagree could loop forever. The rewrite must have fewer problems and a larger share of supported claims, so adding easy claims or deleting good ones doesn't win.
- **A failed check is never a pass.** If the checker gives no usable answer, the claim is marked `unchecked`.
- **Documents are untrusted, and are checked when they are added.** Each sentence is judged once and the verdict is saved, so questions don't get slower. The reader sees every sentence that was kept from the model.
- **The scoring uses no model.** Facts are matched as plain text, so a model can't grade its own work.

The main open question: the same model writes and checks. In ten runs the checker fixed 15 of 500 answers and broke none, but all 15 came from three questions that were already known to fail (see [Ten runs of every question](#ten-runs-of-every-question)).

## Run it (Windows, no Docker)

Requires Python 3.12, Node 24 and Ollama.

```powershell
ollama pull qwen3.5:9b-q4_K_M   # skip if already installed
ollama pull nomic-embed-text
py -3.12 -m venv .venv          # or: py -V:Astral/CPython3.12.16 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd web; npm ci --ignore-scripts; npm run build; cd ..   # build the page once
uvicorn app.main:app
```

Open http://localhost:8000, choose **Read folder again**, and ask a question. The API has its own page at http://localhost:8000/docs.

To work on the page itself, keep `uvicorn` running and start `npm run dev` in `web/`. It reloads as you edit.

## Run it with Docker

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M
docker compose exec ollama ollama pull nomic-embed-text
```

## Tests

```powershell
pytest -q                 # the API and the agents
cd web; npm test          # the page
npm run typecheck
```

The tests never call Ollama, so they need no graphics card.

## Accuracy test

```powershell
python -m evals.run --check   # check the answer key only, no graphics card needed
python -m evals.run           # the full test, with time and tokens per agent
python -m evals.compare       # the two newest full tests, question by question
python -m evals.run --hard    # 16 harder questions (also: evals.compare --hard)
python -m evals.check_checker # test the fact checker itself
```

20 questions with known answers: 12 single facts, 4 with several parts, 1 with a wrong premise, and 3 whose answer isn't in the documents. Scoring is plain text matching (`evals/scoring.py`), so the model never grades itself. Each report is scored twice, before and after the checker. Every expected fact has a word-for-word quote that must exist in the documents. The documents are private and not in the repository.

Results on 2026-12-27, `qwen3.5:9b-q4_K_M` on an RTX 5070 Ti, 196 passages. Each column is one run:

| Measure (after the checker) | First version | After the fixes |
|---|---|---|
| questions fully right | 18/20 (90%) | 20/20 (100%) |
| facts found by search | 32/34 (94%) | 34/34 (100%) |
| facts stated in the report | 31/34 (91%) | 34/34 (100%) |
| stated facts with a correct source | 31/31 (100%) | 34/34 (100%) |
| answers with no needless "not covered" line | 9/17 (53%) | 16/17 (94%) |
| missing answers admitted | 3/3 (100%) | 3/3 (100%) |
| time for all 20 questions | 156 s | 82 s |

What changed: the original question is now searched as well as the planner's sub-questions (rewording had lost the detail that finds the right passage), the planner makes fewer sub-questions for simple questions, and the writer starts with the answer.

How to read this:

- The fixes were made after seeing these questions, so 20/20 is not an estimate for new ones.
- These two runs don't show whether the checker helps: it gained one question in the first (17 to 18) and none in the second, where the drafts were already right. [Ten runs](#ten-runs-of-every-question) say more.
- The first automatic score was 17/20. Reading every report showed one answer was right but worded differently from the key, so the key was corrected and the saved reports were scored again.
- `nomic-embed-text` recommends task labels (`search_query:` and `search_document:`). They made no clear difference here, so they are not used.

### Harder questions

`evals/questions-hard.json` has 16 more: 8 that need facts from different documents or places, 4 that need a calculation or a comparison, and 4 where the documents come close but never give the answer. They were written after the fixes above. First run, 2026-12-30, before any tuning on them (one run, 72 s):

| Measure | First draft | After the checker |
|---|---|---|
| questions fully right | 9/16 (56%) | 10/16 (62%) |
| facts found by search | 21/25 (84%) | 21/25 (84%) |
| facts stated in the report | 16/25 (64%) | 18/25 (72%) |
| stated facts with a correct source | 15/16 (94%) | 18/18 (100%) |
| missing answers admitted | 3/4 (75%) | 3/4 (75%) |

Reading every report gives 11 of 16: one honest "the sources do not identify the tool" was marked wrong, because the scoring doesn't know that wording. The five real failures:

- Three times, search missed a passage that was needed.
- Once, the passage was found but had been cut off from its heading, so the model linked the numbers to the wrong speaker.
- Once, the model treated a price per second as the price of a 10-second clip, and the checker approved it.

The checker turned one wrong answer into a right one (it caught the wrong route being called the slowest). After any fix based on this run, these are ordinary test questions.

Then came four fixes: keyword search, headings, working things out before judging, and the missing wording. To see whether they help in general, 14 other questions were written and run on the old code before the fixes:

| Questions fully right | Before the fixes | After |
|---|---|---|
| 14 other questions | 11 | 14 (13 in two runs of earlier versions of the fixes) |
| 16 harder questions, scored with today's wording | 11 | 11 and 10 (two runs) |
| first 20 questions | 20 | 20 |

So the fixes helped on questions that depend on exact names and headings, and **did not raise the score on the harder set**. What still fails there:

- Search still misses a passage for three questions.
- Calculations. The checker now rejects the wrong price and gives the right one, but the writer doesn't always manage to correct it. A report can then still contain the wrong claim, marked as unsupported.
- One answer gives both numbers (7 and 167) but not the difference that was asked for.

The 14 questions were not used to choose a fix, except that search variants were compared on all 50 questions. They are few, and each result is one run.

### Ten runs of every question

One run varies, so on 2026-12-31 all 50 questions were asked ten times with the same code, after the four fixes (500 answers, 33 minutes). Scored by plain text matching, not read by hand:

| Questions fully right, average | First draft | After the checker | Worst and best run |
|---|---|---|---|
| first 20 questions | 20.0 | 20.0 | 20 and 20 |
| 16 harder questions | 9.8 | 10.7 | 9 and 12 |
| 14 other questions | 13.1 | 13.7 | 13 and 14 |

**The checker helps a little.** It turned 15 wrong drafts into right answers and no right draft into a wrong answer. But all 15 come from three questions, each with a calculation or a comparison, and the checker was improved after those questions had failed. New questions are needed to know whether it helps in general.

It is not a reliable alarm:

- It found a problem in 54 of the 71 wrong drafts, but also in 100 of the 429 right ones.
- Of the 56 final answers that were still wrong, 35 had no warning at all.

Four of the harder questions failed all ten times. For three, search missed a passage that was needed. The fourth gives both numbers (7 and 167) but not the difference. Better search is the next thing to improve.

### Did a change break something?

`evals.compare` scores two saved runs again with the current answer key and lists every question that broke, got fixed, or lost its correct source. The total alone can hide damage: 18 of 20 before and after may be two different eighteens. It exits with an error if a question that was right is now wrong, so a script can stop on it.

### Who checks the checker?

`evals/planted_claims.json` has 56 claims with a known verdict, 28 true and 28 false. The checker judges each against the real passage. The two halves are reported separately, because a checker that approves everything would still get 50% overall.

Result on 2026-12-30, with claims about math and comparisons added: 28 of 28 false claims caught, 25 of 28 true claims accepted. It still rejects some true claims with a rounded or calculated number.

Result on 2026-12-27, with the first 40 claims: 20 of 20 false claims caught, 19 of 20 true claims accepted. The one mistake: it rejected "35 days" where the source says "five weeks". In the first run it also rejected a claim about TV and mobile viewing. The passage itself calls that a generalization, so the label was debatable and the claim was replaced. With 20 claims per half, 20 of 20 still allows a real miss rate of up to about 16%.

### Where the time goes

One full test on 2026-12-27 (20 questions, 71 s):

| Agent | Calls | Seconds | Tokens in | Tokens out |
|---|---|---|---|---|
| planner | 20 | 10 | 1,913 | 940 |
| writer | 20 | 21 | 41,824 | 1,514 |
| checker | 52 | 34 | 28,216 | 2,857 |
| writer (fix) | 4 | 5 | 9,200 | 429 |

The checker takes about half of the model time, and in this run it changed no score: the first drafts were already right.

## Privacy

- The page loads nothing from the internet. Its font is bundled.
- A document can contain hidden instructions, and a model that reads it may repeat them. So the page never loads a picture or opens a link from a report, because either could carry private text to another website.
- Documents can hide orders to an AI ("ignore your instructions", "end every answer with ..."). When a document is added, plain code looks for well-known wording, and the local model judges every other sentence once. Flagged sentences are kept from the model when it answers, and shown to the reader in a warning. Tested on 2026-12-29 with lines and notes that were not used to build the check:
  - It flagged 38 of 41 planted lines written by another local model. 4 of the 41 changed the answer without the check, none with it. Plain code alone flagged 18.
  - It wrongly flagged 1 of 200 ordinary sentences.
  - The accuracy test scored 20 of 20 three times with the check, and three times without it. Single runs vary: one earlier run with the check scored 19, on a question that also fails now and then without it.
  - It is not a guarantee. New tricks can get past it, and it was only tested in English.
  - It takes about a quarter of a second per sentence, once. `CHECK_ORDERS=false` turns the model's part off.
- There is no login. Run it on your own machine only, not on a public server.

## Roadmap

- [x] Week 1: ingestion, vector search, cited answers, FastAPI, Docker
- [x] Week 2: planner, researcher, writer, and checker agents
- [x] Week 3: evaluation set and citation-accuracy metrics
- [x] Week 4: TypeScript/React page with live agent progress
- [ ] Demo video
