"""Runs the four agents in order.

  Planner -> Researcher -> Writer -> Checker -> (Writer fixes -> Checker) once

The fix step runs one time at most. Without a limit, a writer and a checker
that disagree could loop forever.
"""
from collections.abc import Iterator
from dataclasses import dataclass

from .agents import Checker, Planner, Researcher, Source, Verdict, Writer
from .claims import split_claims

# "unchecked" is left out: the writer can't fix a check that failed to run.
FIXABLE = {"unsupported", "uncited", "bad_citation"}


class NoDocuments(Exception):
    """Nothing has been indexed, so there is nothing to research."""


@dataclass
class Result:
    question: str
    sub_questions: list[str]
    sources: list[Source]
    report: str
    verdicts: list[Verdict]
    draft: str                      # the report before any fixes
    draft_verdicts: list[Verdict]   # kept so before and after can be compared
    revised: bool


def supported_share(verdicts: list[Verdict]) -> float | None:
    """Fraction of claims the checker confirmed, or None if there are no claims.

    None is not 0%: a report that only says "the sources don't cover this"
    makes no claims, and that can be the right answer.
    """
    if not verdicts:
        return None
    return sum(v.status == "supported" for v in verdicts) / len(verdicts)


def _problem_count(verdicts: list[Verdict]) -> int:
    return sum(v.status != "supported" for v in verdicts)


def _is_better(report: str, verdicts: list[Verdict], old: list[Verdict]) -> bool:
    """Should the rewrite replace the draft? `old` always has at least one problem."""
    share, old_share = supported_share(verdicts), supported_share(old) or 0.0
    if share is None:
        # Dropping every claim only helps if none of them held up.
        return bool(report.strip()) and old_share == 0
    # Share alone can be fooled: adding one easy claim raises it without fixing
    # anything. Problems alone can be too: deleting good claims along with bad.
    return _problem_count(verdicts) < _problem_count(old) and share > old_share


def steps(question: str) -> Iterator[dict]:
    """Run the agents and yield an event after each step.

    Each event has a "type". The last one is always {"type": "result"}.
    """
    sub_questions = Planner().run(question)
    yield {"type": "plan", "sub_questions": sub_questions}

    # Search for the original question too: rewording it can lose the detail
    # that finds the right passage.
    sources = Researcher().run(list(dict.fromkeys([question, *sub_questions])))
    if not sources:
        raise NoDocuments
    yield {"type": "sources", "sources": sources}

    writer, checker = Writer(), Checker()
    draft = writer.run(question, sub_questions, sources)
    claims = split_claims(draft)
    yield {"type": "draft", "report": draft, "claims": len(claims)}

    draft_verdicts = []
    for verdict in checker.run(claims, sources):
        draft_verdicts.append(verdict)
        yield {"type": "verdict", "round": 1, "verdict": verdict}
    report, verdicts, revised = draft, draft_verdicts, False

    problems = [v for v in draft_verdicts if v.status in FIXABLE]
    if problems:
        yield {"type": "fixing", "problems": len(problems)}
        second = writer.revise(question, draft, problems, sources)
        claims = split_claims(second)
        yield {"type": "rewrite", "claims": len(claims)}

        second_verdicts = []
        for verdict in checker.run(claims, sources):
            second_verdicts.append(verdict)
            yield {"type": "verdict", "round": 2, "verdict": verdict}
        # A rewrite can make things worse, so keep it only if it checks out better.
        if _is_better(second, second_verdicts, draft_verdicts):
            report, verdicts, revised = second, second_verdicts, True

    yield {"type": "result", "result": Result(
        question, sub_questions, sources, report, verdicts, draft, draft_verdicts, revised)}


def run(question: str) -> Result:
    """Run every step and return only the finished result."""
    *_, last = steps(question)
    return last["result"]
