"""Test the fact checker itself: who evaluates the evaluator?

  python -m evals.check_checker

planted_claims.json holds claims whose right verdict is already known. The
checker sees each one with the real passage. Two numbers matter, and one
average would hide them: a checker that says "supported" to everything still
gets half of a balanced set right.

  false claims caught   low means mistakes slip into reports
  true claims accepted  low means good sentences get "fixed" for nothing
"""
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app import config
from app.agents import Checker, Source
from app.chunking import Chunk, chunk_file
from app.claims import Claim

from .run import CORPUS, HERE, RESULTS

PLANTED = HERE / "planted_claims.json"


def load_claims(path: Path = PLANTED) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_passage(doc: str, quote: str, corpus: Path) -> Chunk:
    """The indexed passage that holds the quote, cut the same way as in real use."""
    for chunk in chunk_file(corpus / doc, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
        if quote in chunk.text:
            return chunk
    raise ValueError(f"No single passage of {doc} holds: {quote}")


def judge(item: dict, corpus: Path) -> dict:
    passage = find_passage(item["doc"], item["quote"], corpus)
    source = Source(1, passage.id, item["doc"], passage.text, section=passage.section)
    [verdict] = Checker().run([Claim(item["claim"], [1])], [source])
    # "unchecked" is wrong either way: the checker had one job.
    wanted = "supported" if item["supported"] else "unsupported"
    return {**item, "verdict": verdict.status, "reason": verdict.reason,
            "right": verdict.status == wanted}


def summarize(judged: list[dict]) -> dict[str, tuple[int, int]]:
    """(right, total) for false claims, true claims, and each kind of trap."""
    groups: dict[str, list[bool]] = defaultdict(list)
    for j in judged:
        groups["true claims accepted" if j["supported"] else "false claims caught"].append(j["right"])
        if not j["supported"]:
            groups[f"- {j['trap']}"].append(j["right"])
    order = sorted(groups, key=lambda name: (name.startswith("- "), name))
    return {name: (sum(groups[name]), len(groups[name])) for name in order}


def main() -> None:
    claims = load_claims()
    start = time.time()
    judged = [judge(c, CORPUS) for c in claims]
    print(f"{config.CHAT_MODEL}, {len(judged)} planted claims, {time.time() - start:.0f} s\n")
    print("| Measure | Right |\n|---|---|")
    for name, (good, total) in summarize(judged).items():
        print(f"| {name} | {good}/{total} ({good / total:.0%}) |")
    for j in judged:
        if not j["right"]:
            print(f"\nWRONG {j['id']} ({j['trap']}), said {j['verdict']}\n"
                  f"  claim:  {j['claim']}\n  reason: {j['reason']}")

    # Its own folder, so evals.compare never takes this for an accuracy test.
    out = RESULTS / "checker" / f"{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judged), encoding="utf-8")
    print(f"\nDetails: {out}")


if __name__ == "__main__":
    main()
