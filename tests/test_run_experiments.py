import pandas as pd
from run_experiments import build_systems, run_experiment

DOCS = [
    ("1", "Attention machine translation", "neural machine translation with attention mechanism"),
    ("2", "Image recognition", "convolutional networks for image classification"),
    ("3", "Fraud graphs", "graph neural networks detect fraud in transaction networks"),
    ("4", "ECG arrhythmia", "deep learning detects arrhythmia in ecg heart signals"),
]


def test_bm25_end_to_end():
    df = pd.DataFrame(DOCS, columns=["id", "title", "abstract"])
    df["text"] = df.title + ". " + df.abstract
    queries = {"q1": "translation with attention", "q2": "fraud detection graphs", "q3": "ecg heart"}
    qrels = {"q1": {"1": 2}, "q2": {"3": 2}, "q3": {"4": 2}}
    meta = {"q1": "keyword", "q2": "keyword", "q3": "question"}
    systems = build_systems(df, ["bm25"], n=4)
    table, by_style, pq = run_experiment(df, queries, qrels, meta, systems)
    assert table.loc["BM25", "NDCG@10"] == 1.0
    assert list(pq["rank_BM25"]) == [1, 1, 1]
    assert set(by_style.columns) == {"keyword", "question"}
