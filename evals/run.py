"""Accuracy test: ask Scout questions with known answers and count what's right.

  python -m evals.run --check    check the answer key only (no model, no GPU)
  python -m evals.run            the full test, on the GPU
  python -m evals.run --only ctr run some questions only
  python -m evals.run --hard     the harder questions instead (works with the others)

Put the documents in evals/corpus first. They have their own search index, so
this never touches the documents in data/docs.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from app import config, research, store, trace
from app.chunking import find_documents, read_text

from . import scoring

HERE = Path(__file__).resolve().parent
CORPUS, INDEX, RESULTS = HERE / "corpus", HERE / "index", HERE / "results"
HARD = HERE / "questions-hard.json"


def load_questions(path: Path = HERE / "questions.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_key(questions: list[dict], corpus: Path) -> list[str]:
    """Return what is wrong with the answer key. Every fact needs a real quote."""
    texts = {p.relative_to(corpus).as_posix(): " ".join(read_text(p).split())
             for p in find_documents(corpus)}
    problems = []
    if len({q["id"] for q in questions}) != len(questions):
        problems.append("two questions share an id")
    for q in questions:
        for f in q["facts"]:
            text = texts.get(f["doc"])
            if text is None:
                problems.append(f"{q['id']}: {f['doc']} is not in the corpus")
            elif f["quote"] not in text:
                problems.append(f"{q['id']}: quote not found: {f['quote']}")
            elif not scoring.matches(f["match"], text):
                problems.append(f"{q['id']}: pattern doesn't match its own document: {f['fact']}")
    return problems


def run_question(q: dict) -> dict:
    """Run the pipeline once, and score the report before and after the fix step."""
    start = time.time()
    with trace.record() as calls:
        r = research.run(q["question"])
    sources = {s.n: s.text for s in r.sources}
    return {
        "id": q["id"], "kind": q["kind"], "question": q["question"],
        "seconds": round(time.time() - start, 1), "revised": r.revised,
        "draft_score": scoring.score_report(q, r.draft, sources),
        "score": scoring.score_report(q, r.report, sources),
        "draft": r.draft, "report": r.report,
        "draft_verdicts": [vars(v) for v in r.draft_verdicts],
        "verdicts": [vars(v) for v in r.verdicts],
        "sources": [vars(s) for s in r.sources],
        "calls": [vars(c) for c in calls],
    }


def report_table(results: list[dict]) -> str:
    before = scoring.summarize([r["draft_score"] for r in results])
    after = scoring.summarize([r["score"] for r in results])
    lines = ["| Measure | First draft | After the checker |", "|---|---|---|"]
    for name in after:
        cells = [f"{good}/{total} ({good / total:.0%})" if total else "n/a"
                 for good, total in (before[name], after[name])]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def main() -> None:
    args = argparse.ArgumentParser(description="Scout accuracy test")
    args.add_argument("--check", action="store_true", help="only check the answer key")
    args.add_argument("--only", nargs="+", metavar="ID", help="run only these questions")
    args.add_argument("--hard", action="store_true", help="use the harder questions")
    opts = args.parse_args()

    questions = load_questions(HARD) if opts.hard else load_questions()
    if problems := check_key(questions, CORPUS):
        raise SystemExit("The answer key has problems:\n- " + "\n- ".join(problems))
    print(f"Answer key OK: {len(questions)} questions, {sum(len(q['facts']) for q in questions)} facts")
    if opts.only:
        if unknown := set(opts.only) - {q["id"] for q in questions}:
            raise SystemExit(f"No such question: {sorted(unknown)}")
        questions = [q for q in questions if q["id"] in opts.only]
    if opts.check:
        return

    config.CHROMA_DIR = INDEX
    print("Index:", store.ingest_folder(CORPUS)["chunks"], "passages")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{datetime.now():%Y-%m-%d_%H%M%S}{'_hard' if opts.hard else ''}.jsonl"
    results = []
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            results.append(run_question(q))
            # Saved one by one, so stopping halfway loses nothing.
            f.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
            f.flush()
            mark = "right" if results[-1]["score"]["correct"] else "WRONG"
            print(f"{i:2}/{len(questions)} {mark:5} {q['id']} ({results[-1]['seconds']:.0f}s)", flush=True)
    from .compare import step_table  # compare imports this module
    print(f"\n{report_table(results)}\n\n{step_table(results)}\n\nDetails: {out}")


if __name__ == "__main__":
    main()
