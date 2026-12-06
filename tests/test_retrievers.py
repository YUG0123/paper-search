from src.retrievers import BM25

DOCS = [
    "neural machine translation with attention",
    "image classification with convolutional networks",
    "graph neural networks for fraud detection",
]


def test_bm25_finds_matching_doc():
    bm = BM25(DOCS)
    top_idx, _ = bm.search("fraud detection graph", k=3)[0]
    assert top_idx == 2


def test_bm25_returns_k_results():
    assert len(BM25(DOCS).search("attention", k=2)) == 2
