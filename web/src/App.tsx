import { useMemo, useReducer, useRef, useState } from "react";
import { streamResearch } from "./api";
import { citedIn } from "./citations";
import { Claims } from "./Claims";
import { Documents } from "./Documents";
import { Report } from "./Report";
import { idle, update } from "./run";
import { Sources } from "./Sources";
import { Track } from "./Track";
import { Warning } from "./Warning";
import type { IndexedDocument } from "./types";

const SAMPLE = { file: "rag-intro.md", question: "What are the two stages of a RAG system?" };

export function App() {
  const [run, dispatch] = useReducer(update, idle);
  const [question, setQuestion] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [copied, setCopied] = useState(false);
  const current = useRef<AbortController | null>(null);

  const known = useMemo(() => new Set(run.sources.map((s) => s.n)), [run.sources]);
  const cited = useMemo(() => citedIn(run.report), [run.report]);
  const running = run.phase === "running";

  async function start(text: string) {
    const asked = text.trim();
    if (asked.length < 3 || running) return;
    const controller = new AbortController();
    current.current = controller;
    setQuestion(asked);
    setOpen(null);
    setCopied(false);
    dispatch({ type: "start", question: asked, now: performance.now() });
    try {
      for await (const event of streamResearch(asked, controller.signal)) {
        dispatch({ type: "event", event, now: performance.now() });
      }
      // Ignored if a result already arrived.
      dispatch({ type: "fail", error: "Scout stopped before the report was finished.", now: performance.now() });
    } catch (e) {
      const now = performance.now();
      dispatch(controller.signal.aborted ? { type: "stop", now } : { type: "fail", error: (e as Error).message, now });
    }
  }

  function showSource(n: number) {
    setOpen(n);
    // Wait for the passage to unfold before scrolling to it.
    requestAnimationFrame(() =>
      document.getElementById(`source-${n}`)?.scrollIntoView({ block: "nearest" }),
    );
  }

  return (
    <>
      <header>
        <h1>Scout</h1>
        <p>Answers from your own documents, with every claim checked. Nothing leaves this computer.</p>
      </header>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void start(question);
        }}
      >
        <label htmlFor="question" className="sr-only">Your question</label>
        <input
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask something your documents can answer"
          autoComplete="off"
          autoFocus
        />
        {/* The keys matter: without them React turns Stop into Research during the
            click, and that same click then submits the form again. */}
        {running ? (
          <button key="stop" type="button" onClick={() => current.current?.abort()}>Stop</button>
        ) : (
          <button key="research" type="submit" disabled={question.trim().length < 3}>Research</button>
        )}
      </form>

      <Track run={run} />

      <main>
        <div className="answer">
          {run.phase === "idle" && documents.some((d) => d.name === SAMPLE.file) && (
            <p className="note">
              Try the sample:{" "}
              <button type="button" className="link" onClick={() => void start(SAMPLE.question)}>{SAMPLE.question}</button>
            </p>
          )}
          {run.phase === "failed" && <p className="error" role="alert">{run.error}</p>}
          {run.phase === "stopped" && <p className="note">Stopped. {run.report && "This draft wasn't fully checked."}</p>}

          {run.subQuestions.length > 0 && !run.report && (
            <section>
              <h2>Looking up</h2>
              <ul className="plan">{run.subQuestions.map((q) => <li key={q}>{q}</li>)}</ul>
            </section>
          )}

          <Warning sources={run.sources} onShow={showSource} />

          {run.report && (
            <>
              <section aria-labelledby="report-title">
                <div className="report-head">
                  <h2 id="report-title">{run.question}</h2>
                  {run.phase === "done" && (
                    <button
                      type="button"
                      className="link"
                      onClick={() => navigator.clipboard.writeText(run.report).then(() => setCopied(true))}
                    >
                      {copied ? "Copied" : "Copy report"}
                    </button>
                  )}
                </div>
                <Report report={run.report} known={known} onCite={showSource} />
              </section>
              <Claims
                verdicts={run.verdicts}
                waiting={running && run.problems === null ? run.claims - run.verdicts.length : 0}
                onCite={showSource}
              />
            </>
          )}
        </div>

        <aside>
          {run.sources.length > 0 && <Sources sources={run.sources} cited={cited} open={open} onOpen={setOpen} />}
          <Documents onChange={setDocuments} />
        </aside>
      </main>
    </>
  );
}
