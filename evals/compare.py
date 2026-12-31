"""Compare two saved accuracy tests, and fail if something that worked is now broken.

  python -m evals.compare                 the two newest full tests
  python -m evals.compare --hard          the same, for the harder questions
  python -m evals.compare old.jsonl new.jsonl

A total can hide damage: 18 of 20 before and after may be two different
eighteens. So this looks at each question, not only at the sum.
"""
import argparse
import json
from pathlib import Path

from app import trace

from . import scoring
from .run import HARD, RESULTS, load_questions


def load(path: Path) -> dict[str, dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}


def rescore(run: dict[str, dict], questions: list[dict]) -> dict[str, dict]:
    """Score saved reports again with today's answer key.

    The key and the scoring change over time. Comparing scores made with two
    different rulers would show changes that never happened.
    """
    out = dict(run)
    for q in questions:
        if q["id"] in run:
            r = run[q["id"]]
            sources = {s["n"]: s["text"] for s in r["sources"]}
            out[q["id"]] = {**r, "score": scoring.score_report(q, r["report"], sources)}
    return out


def newest_full(folder: Path, hard: bool = False) -> list[Path]:
    """The two newest results with the most questions, oldest first.

    A quick --only run of one question must not become the baseline.
    """
    counts = {p: len(load(p)) for p in sorted(folder.glob("*.jsonl"))
              if p.stem.endswith("_hard") == hard}
    full = [p for p, n in counts.items() if n == max(counts.values())]
    if len(full) < 2:
        raise SystemExit(f"Need two full tests in {folder}. Run: python -m evals.run{' --hard' if hard else ''}")
    return full[-2:]


def changes(old: dict[str, dict], new: dict[str, dict]) -> dict[str, list[str]]:
    """Which questions broke, got fixed, or lost a correct source."""
    shared = [i for i in old if i in new]

    def right(run, i):
        return run[i]["score"]["correct"]

    def cited(run, i):
        return sum(f["cited"] for f in run[i]["score"]["facts"])

    return {
        "broken": [i for i in shared if right(old, i) and not right(new, i)],
        "fixed": [i for i in shared if right(new, i) and not right(old, i)],
        "lost a correct source": [i for i in shared if cited(new, i) < cited(old, i)],
        "not in both": sorted(set(old) ^ set(new)),
    }


def _cost(run: list[dict]) -> dict[str, str]:
    calls = [c for r in run for c in r.get("calls", [])]
    tokens = (f"{sum(c['tokens_in'] for c in calls):,} in, {sum(c['tokens_out'] for c in calls):,} out"
              if calls else "not recorded")
    return {
        "model": ", ".join(sorted({c["model"] for c in calls})) or "not recorded",
        "time": f"{sum(r['seconds'] for r in run):.0f} s",
        "tokens": tokens,
    }


def table(old: dict[str, dict], new: dict[str, dict]) -> str:
    # Only questions in both: a different set of questions is not a comparison.
    shared = [i for i in old if i in new]
    a, b = [old[i] for i in shared], [new[i] for i in shared]
    lines = ["| Measure | Old | New |", "|---|---|---|"]
    before, after = (scoring.summarize([r["score"] for r in run]) for run in (a, b))
    for name in before:
        lines.append(f"| {name} | {before[name][0]}/{before[name][1]} | {after[name][0]}/{after[name][1]} |")
    cost_a, cost_b = _cost(a), _cost(b)
    lines += [f"| {name} | {cost_a[name]} | {cost_b[name]} |" for name in cost_a]
    return "\n".join(lines)


def step_table(results: list[dict]) -> str:
    """Where the time and tokens went, agent by agent."""
    lines = ["| Agent | Calls | Seconds | Tokens in | Tokens out |", "|---|---|---|---|---|"]
    for name, t in trace.totals([c for r in results for c in r.get("calls", [])]).items():
        lines.append(f"| {name} | {t['calls']} | {t['seconds']:.0f} "
                     f"| {t['tokens_in']:,} | {t['tokens_out']:,} |")
    return "\n".join(lines)


def main() -> None:
    args = argparse.ArgumentParser(description="Compare two accuracy tests")
    args.add_argument("files", nargs="*", type=Path, help="old and new result files")
    args.add_argument("--hard", action="store_true", help="the two newest tests of the harder questions")
    opts = args.parse_args()
    if len(opts.files) not in (0, 2):
        args.error("give two files, or none for the two newest")

    old_path, new_path = opts.files or newest_full(RESULTS, opts.hard)
    questions = load_questions() + load_questions(HARD)
    old, new = (rescore(load(p), questions) for p in (old_path, new_path))
    print(f"Old: {old_path.name}\nNew: {new_path.name}\n\n{table(old, new)}\n")
    found = changes(old, new)
    for name, ids in found.items():
        print(f"{name}: {', '.join(ids) or 'none'}")
    if found["broken"]:
        raise SystemExit("\nDon't keep this change yet: it broke questions that were right before.")


if __name__ == "__main__":
    main()
