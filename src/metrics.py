"""Evaluation metrics. Every retrieval system is scored with this same code.

run   = {query_id: [doc_id ranked best -> worst]}
qrels = {query_id: {doc_id: relevance}}   relevance: 0 = no, 1 = partly, 2 = yes
"""
import math
import numpy as np


def recall_at_k(run, qrels, k):
    """Of all relevant docs, what fraction appears in the top k?"""
    scores = []
    for q, rel in qrels.items():
        relevant = {d for d, r in rel.items() if r > 0}
        if not relevant:
            continue
        found = relevant & set(run.get(q, [])[:k])
        scores.append(len(found) / len(relevant))
    return float(np.mean(scores))


def mrr_at_k(run, qrels, k=10):
    """1 / rank of the first relevant doc (0 if none in top k). Rewards putting the answer first."""
    scores = []
    for q, rel in qrels.items():
        rr = 0.0
        for rank, d in enumerate(run.get(q, [])[:k], start=1):
            if rel.get(d, 0) > 0:
                rr = 1.0 / rank
                break
        scores.append(rr)
    return float(np.mean(scores))


def ndcg_at_k(run, qrels, k=10):
    """Ranking quality that rewards highly relevant docs placed near the top (1.0 = perfect)."""
    scores = []
    for q, rel in qrels.items():
        gains = [rel.get(d, 0) for d in run.get(q, [])[:k]]
        dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores))


def evaluate(run, qrels):
    """All headline metrics in one dict."""
    return {
        "Recall@100": recall_at_k(run, qrels, 100),
        "MRR@10": mrr_at_k(run, qrels, 10),
        "NDCG@10": ndcg_at_k(run, qrels, 10),
    }


def bootstrap_diff(run_a, run_b, qrels, metric=ndcg_at_k, n=1000, seed=0):
    """Is system B really better than A? Resample queries and return (mean diff, 95% interval).
    If the interval does not contain 0, the difference is statistically meaningful."""
    rng = np.random.default_rng(seed)
    qids = list(qrels)
    diffs = []
    for _ in range(n):
        sample = {q: qrels[q] for q in rng.choice(qids, len(qids))}
        diffs.append(metric(run_b, sample) - metric(run_a, sample))
    return float(np.mean(diffs)), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
