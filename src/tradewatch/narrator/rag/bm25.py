"""BM25 keyword retrieval, implemented from scratch.

score(doc, query) = sum over query terms t of
    IDF(t) * tf(t, doc) * (k1 + 1) / (tf(t, doc) + k1 * (1 - b + b * len(doc) / avg_len))

- IDF rewards rare terms ("beneficial", "ownership") over common ones ("orders").
- tf saturates: the 10th mention of a word adds much less than the 1st (k1 controls this).
- b normalises for document length, so long chunks don't win just by being long.

For ~20 chunks of legal text, exact keyword matching works well and needs no
model download. Embeddings / hybrid search are a v2 upgrade.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = {"the", "of", "a", "an", "and", "or", "to", "in", "on", "by", "for", "is", "that",
             "which", "it", "be", "as", "with", "any", "are", "this", "its", "at", "from"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tfs = [Counter(d) for d in self.docs]
        self.avg_len = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        n = len(self.docs)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        # BM25 "plus one" IDF variant: never negative, even for very common terms
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str, i: int) -> float:
        tf, length = self.tfs[i], len(self.docs[i])
        total = 0.0
        for term in tokenize(query):
            if term not in tf:
                continue
            f = tf[term]
            norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
            total += self.idf[term] * f * (self.k1 + 1) / norm
        return total

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scored = [s for s in scored if s[1] > 0]
        return sorted(scored, key=lambda s: -s[1])[:k]
