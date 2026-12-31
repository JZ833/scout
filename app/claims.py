"""Split a report into claims and read their [n] citations.

This is plain text handling with no AI in it, so it gives the same result
every time and can be tested exactly.
"""
import re
from dataclasses import dataclass

# [1], [1, 2] and [1-3]
_NUMBERS = r"\d{1,3}(?:\s*[,–-]\s*\d{1,3})*"
_CITATION = re.compile(rf"\[({_NUMBERS})\]")

# "Claim. [1]" -> "Claim [1]." so the citation stays with its own sentence.
_TRAILING = re.compile(rf"([.!?])((?:\s*\[{_NUMBERS}\])+)")
# The same after a closing quote, bracket or bold mark: 'It "works." [1]' -> 'It "works" [1].'
# Only where a new sentence can start, because "(Acme Inc.) [1] charges" goes on.
_TRAILING_CLOSED = re.compile(rf"([.!?])([\"'”’)*_]+)((?:\s*\[{_NUMBERS}\])++)(?=$|\s+[^\sa-z])")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")

# "**Performance**" alone on a line is a heading. Kept narrow so that a bold
# claim is still checked: short, no closing punctuation, no citation.
_BOLD_LINE = re.compile(r"(\*\*|__)(?!\s)([^*_]+)\1:?")
_MAX_HEADING_WORDS = 8

_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "ms.", "mrs.", "fig.",
                  "al.", "u.s.", "u.k.")

# "The sources don't cover X" is an honest gap, not a claim to verify. But
# "The sources don't cover X, but Y is true" hides a claim, so it is not skipped.
# The test scoring reads gaps with the same verbs (evals/scoring.py).
GAP_VERBS = "cover|mention|say|state|specify|provide|contain|include|give|answer|identify|name"
_GAP = re.compile(r"\W*(?:the )?sources? (?:do|does|did)(?: not|n['’]t) "
                  rf"(?:(?:actually|clearly|directly|explicitly|specifically) )?(?:{GAP_VERBS})\b", re.I)
_HIDDEN_CLAIM = re.compile(r";|, only\b|\b(?:but|however|although|though|while|yet)\b", re.I)


@dataclass
class Claim:
    text: str
    citations: list[int]


def parse_citations(text: str) -> list[int]:
    """Return cited source numbers in order, without repeats."""
    numbers: list[int] = []
    for group in _CITATION.findall(text):
        for part in group.split(","):
            ends = [int(n) for n in re.findall(r"\d+", part)]
            numbers.extend(range(ends[0], ends[-1] + 1) if len(ends) > 1 else ends)
    return list(dict.fromkeys(numbers))


def numbers(text: str) -> set[float]:
    """Every number in the text. "1,200" and "1200.0" are the same number."""
    return {float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def strip_citations(text: str) -> str:
    """Return the text without its [n] marks: "Cats sleep [1]." -> "Cats sleep."."""
    return re.sub(rf"\s*{_CITATION.pattern}", "", text).strip()


def _is_heading(line: str) -> bool:
    if line.startswith("#"):
        return True
    bold = _BOLD_LINE.fullmatch(line)
    return (bool(bold) and not _CITATION.search(line)
            and not bold[2].rstrip().endswith((".", "!", "?"))
            and len(bold[2].split()) <= _MAX_HEADING_WORDS)


def _is_gap(sentence: str) -> bool:
    # With a citation it states something about a source, and that can be checked.
    return (bool(_GAP.match(sentence)) and not _HIDDEN_CLAIM.search(sentence)
            and not _CITATION.search(sentence))


def _sentences(line: str) -> list[str]:
    out: list[str] = []
    for piece in _SENTENCE_END.split(line):
        # Don't treat the dot in "e.g." as the end of a sentence.
        if out and out[-1].lower().endswith(_ABBREVIATIONS):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def split_claims(report: str) -> list[Claim]:
    """Return every factual sentence in a Markdown report.

    Headings, "the sources don't cover this" lines, and lead-ins that end
    in a colon are skipped, because they state nothing that needs a source.
    """
    claims = []
    for line in report.splitlines():
        if _is_heading(line.strip()):
            continue
        line = _BULLET.sub("", line).strip()
        if not line or line.startswith("#"):
            continue
        line = _TRAILING_CLOSED.sub(r"\2\3\1", _TRAILING.sub(r"\2\1", line))
        for sentence in _sentences(line):
            sentence = sentence.strip()
            words = _CITATION.sub("", sentence).strip(" ,.")
            if not re.search(r"[^\W\d_]", words) or words.endswith(":") or _is_gap(sentence):
                continue
            claims.append(Claim(sentence, parse_citations(sentence)))
    return claims
