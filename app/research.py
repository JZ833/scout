"""Runs the four agents in order.

  Planner -> Researcher -> Writer -> Checker -> (Writer fixes -> Checker) once

The fix step runs one time at most. Without a limit, a writer and a checker
that disagree could loop forever.
"""
from dataclasses import dataclass

from .agents import Checker, Planner, Researcher, Source, Verdict, Writer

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


def run(question: str) -> Result:
    sub_questions = Planner().run(question)
    # Search for the original question too: rewording it can lose the detail
    # that finds the right passage.
    sources = Researcher().run(list(dict.fromkeys([question, *sub_questions])))
    if not sources:
        raise NoDocuments

    writer, checker = Writer(), Checker()
    draft = writer.run(question, sub_questions, sources)
    draft_verdicts = checker.run(draft, sources)
    report, verdicts, revised = draft, draft_verdicts, False

    problems = [v for v in draft_verdicts if v.status in FIXABLE]
    if problems:
        second = writer.revise(question, draft, problems, sources)
        second_verdicts = checker.run(second, sources)
        # A rewrite can make things worse, so keep it only if it checks out better.
        if _is_better(second, second_verdicts, draft_verdicts):
            report, verdicts, revised = second, second_verdicts, True

    return Result(question, sub_questions, sources, report, verdicts, draft, draft_verdicts, revised)
