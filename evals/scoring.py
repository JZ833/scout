"""Score a report against a question with a known answer.

Everything here is plain text matching, not a model. The checker agent must not
grade its own work, and the same report must get the same score every time.
"""
import re

from app.claims import parse_citations, split_claims, strip_citations

# How a report admits that the documents don't have the answer.
_GAP = re.compile(
    r"(?:sources?|documents?|notes?|passages?)\b[^.\n]{0,40}\b(?:do|does|did)(?: not|n['’]t) "
    r"(?:\w+ )?(?:cover|mention|say|state|specify|provide|contain|include|give|answer)"
    r"|\bnot (?:covered|mentioned|stated|specified|provided)\b", re.I)


def matches(patterns: list[str], text: str) -> bool:
    """True if every pattern is somewhere in the text."""
    return all(re.search(p, text, re.I) for p in patterns)


def _statements(report: str) -> list[tuple[str, list[int]]]:
    """Each claim with its citations, then each whole line as a wider net.

    A fact can be spread over two sentences on one line, so lines are tried
    after single sentences.
    """
    found = [(strip_citations(c.text), c.citations) for c in split_claims(report)]
    for line in report.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            found.append((strip_citations(line), parse_citations(line)))
    return found


def score_fact(fact: dict, report: str, sources: dict[int, str]) -> dict:
    """Was the fact found by search, stated in the report, and cited correctly?"""
    supports = {n for n, text in sources.items() if matches(fact["match"], text)}
    wanted = fact.get("answer", fact["match"])
    cites = [c for text, c in _statements(report) if matches(wanted, text)]
    return {"fact": fact["fact"], "retrieved": bool(supports), "stated": bool(cites),
            "cited": any(supports & set(c) for c in cites)}


def score_report(question: dict, report: str, sources: dict[int, str]) -> dict:
    facts = [score_fact(f, report, sources) for f in question["facts"]]
    if facts:
        correct = all(f["stated"] for f in facts)
    else:
        # Nothing to find: the right answer is to say so and not make one up.
        made_up = any(re.search(p, strip_citations(report), re.I)
                      for p in question.get("forbidden", []))
        correct = bool(_GAP.search(report)) and not made_up
    # Saying "the sources don't cover" is wrong in a report whose answer is there.
    # A wrong premise is different: "the sources don't say that" is a good reply.
    needless_gap = (bool(facts) and question["kind"] != "wrong premise"
                    and bool(_GAP.search(report)))
    return {"correct": correct, "facts": facts, "needless_gap": needless_gap}


def summarize(scores: list[dict]) -> dict:
    """Add up many score_report results into counts of (good, total)."""
    facts = [f for s in scores for f in s["facts"]]
    stated = [f for f in facts if f["stated"]]
    gaps = [s for s in scores if not s["facts"]]
    return {
        "questions fully right": (sum(s["correct"] for s in scores), len(scores)),
        "facts found by search": (sum(f["retrieved"] for f in facts), len(facts)),
        "facts stated in the report": (len(stated), len(facts)),
        "stated facts with a correct source": (sum(f["cited"] for f in stated), len(stated)),
        "answers with no needless \"not covered\" line": (
            sum(not s["needless_gap"] for s in scores if s["facts"]), len(scores) - len(gaps)),
        "missing answers admitted": (sum(s["correct"] for s in gaps), len(gaps)),
    }
