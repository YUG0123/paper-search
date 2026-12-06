"""Retrievers. Each one has .search(query, k) -> list of (doc_index, score), best first."""
import re
import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    """Lowercase and split into words/numbers."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Classic keyword matching. Fast and a strong baseline, but cannot understand synonyms."""

    def __init__(self, texts):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query, k=100):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]
