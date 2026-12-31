"""Keyword search (BM25), to go with the search by meaning.

Embeddings are good at "same idea, other words" and weak at exact names: a
question about "Seedance" found passages about video tools in general. BM25 is
the opposite. It scores a passage by the question's words it contains: rare
words count more, repeats count less each time, and long passages get no
advantage for being long.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W_]+(?:\.\d+)?")  # "2.5" is one word, "blender-mcp" is two
_K1, _B = 1.2, 0.75                       # the usual BM25 settings
_RRF = 60                                 # the usual value for joining rankings


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class KeywordIndex:
    def __init__(self, passages: dict[str, str]):
        """`passages` maps each passage id to its text."""
        self._counts = {cid: Counter(words(text)) for cid, text in passages.items()}
        self._lengths = {cid: c.total() for cid, c in self._counts.items()}
        self._average = sum(self._lengths.values()) / max(len(passages), 1) or 1
        seen_in = Counter(w for c in self._counts.values() for w in c)
        self._rarity = {w: math.log(1 + (len(passages) - n + 0.5) / (n + 0.5)) for w, n in seen_in.items()}

    def rank(self, question: str, limit: int) -> list[str]:
        """Ids of the best passages, best first. Passages without any of the words are left out."""
        wanted = [w for w in dict.fromkeys(words(question)) if w in self._rarity]
        scores = {}
        for cid, counts in self._counts.items():
            size = _K1 * (1 - _B + _B * self._lengths[cid] / self._average)
            score = sum(self._rarity[w] * counts[w] * (_K1 + 1) / (counts[w] + size) for w in wanted)
            if score:
                scores[cid] = score
        return sorted(scores, key=scores.get, reverse=True)[:limit]


def merge(*rankings: list[str]) -> list[str]:
    """Join rankings by position (reciprocal rank fusion).

    The two kinds of score can't be compared, but positions can. A passage
    that is high in both lists beats one that is high in only one.
    """
    scores = Counter()
    for ranking in rankings:
        for place, cid in enumerate(ranking):
            scores[cid] += 1 / (_RRF + place)
    return [cid for cid, _ in scores.most_common()]
