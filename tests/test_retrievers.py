import numpy as np
from src.retrievers import BM25, Dense, Reranker, rrf, tokenize

DOCS = [
    "neural machine translation with attention",
    "image classification with convolutional networks",
    "graph neural networks for fraud detection",
]


class FakeEncoder:
    """Stand-in for a real embedding model: hashes words into a vector. Lets us test the logic offline."""

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        out = np.zeros((len(texts), 64))
        for r, t in enumerate(texts):
            for w in tokenize(t):
                out[r, hash(w) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeCrossEncoder:
    """Scores a pair by how many words they share."""

    def predict(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(d))) for q, d in pairs]


def test_bm25_finds_matching_doc():
    assert BM25(DOCS).search("fraud detection graph", k=3)[0][0] == 2


def test_bm25_returns_k_results():
    assert len(BM25(DOCS).search("attention", k=2)) == 2


def test_dense_finds_matching_doc():
    d = Dense(DOCS, encoder=FakeEncoder(), query_prefix="")
    assert d.search("graph fraud", k=3)[0][0] == 2


def test_dense_cache_roundtrip(tmp_path):
    cache = str(tmp_path / "emb.npy")
    a = Dense(DOCS, encoder=FakeEncoder(), cache=cache)
    b = Dense(DOCS, encoder=FakeEncoder(), cache=cache)  # loaded from the file
    assert np.allclose(a.emb, b.emb)


def test_rrf_prefers_docs_both_systems_like():
    a = [(1, 0.9), (2, 0.8), (3, 0.7)]
    b = [(3, 0.9), (1, 0.8), (4, 0.7)]
    fused = [i for i, _ in rrf([a, b])]
    assert fused[0] == 1          # ranked 1st and 2nd -> best combined
    assert set(fused) == {1, 2, 3, 4}


def test_reranker_reorders_candidates():
    rr = Reranker(DOCS, model=FakeCrossEncoder())
    out = rr.rerank("graph fraud detection", [(0, 0), (1, 0), (2, 0)], k=3)
    assert out[0][0] == 2
