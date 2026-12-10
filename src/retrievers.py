"""Retrievers. Each one returns a list of (doc_index, score), best first.

BM25      keyword matching (Day 2)
Dense     meaning-based matching with embeddings
rrf       merges several rankings into one
Reranker  re-sorts a short candidate list with a slower, more accurate model
"""
import os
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


class Dense:
    """Turns every paper into a vector; finds the papers whose vectors are closest to the query's.
    Understands meaning, so "heart rhythm" can match "arrhythmia".

    cache: path to a .npy file. If it exists the embeddings are loaded (fast); otherwise they are
           computed once and saved. This lets you embed on Colab and reuse the file on your laptop.
    encoder: optional pre-built model (used by the tests). Normally leave it as None.
    """

    def __init__(self, texts, model_name="BAAI/bge-small-en-v1.5", cache=None, device=None,
                 query_prefix="Represent this sentence for searching relevant passages: ",
                 batch_size=64, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name, device=device)
        self.encoder = encoder
        self.query_prefix = query_prefix
        if cache and os.path.exists(cache):
            self.emb = np.load(cache)
        else:
            self.emb = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                      show_progress_bar=True)
            if cache:
                os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
                np.save(cache, self.emb)
        assert len(self.emb) == len(texts), "cache does not match the corpus - delete the .npy file"

    def search(self, query, k=100):
        q = self.encoder.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        scores = self.emb @ q  # cosine similarity (vectors are normalized)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


def rrf(result_lists, k=100, c=60):
    """Reciprocal Rank Fusion. Each system votes 1/(c + rank) for every paper it returns;
    papers ranked high by several systems win. Needs no score tuning, which is why it is popular."""
    fused = {}
    for results in result_lists:
        for rank, (idx, _) in enumerate(results, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (c + rank)
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


class Reranker:
    """Cross-encoder: reads the query and a paper TOGETHER, so it is more accurate than comparing
    pre-computed vectors, but too slow to run on everything. Use it only on the top ~50 candidates."""

    def __init__(self, texts, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device=None, model=None):
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name, device=device)
        self.model = model
        self.texts = texts

    def rerank(self, query, candidates, k=10):
        scores = self.model.predict([(query, self.texts[i]) for i, _ in candidates])
        order = np.argsort(-np.asarray(scores))[:k]
        return [(candidates[o][0], float(scores[o])) for o in order]
