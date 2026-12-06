from src.metrics import recall_at_k, mrr_at_k, ndcg_at_k, bootstrap_diff

qrels = {"q1": {"a": 2, "b": 1}}


def test_perfect_ranking():
    run = {"q1": ["a", "b", "c"]}
    assert ndcg_at_k(run, qrels, 10) == 1.0
    assert mrr_at_k(run, qrels, 10) == 1.0
    assert recall_at_k(run, qrels, 10) == 1.0


def test_relevant_at_rank_2():
    run = {"q1": ["x", "a", "b"]}
    assert mrr_at_k(run, qrels, 10) == 0.5


def test_miss():
    run = {"q1": ["x", "y"]}
    assert recall_at_k(run, qrels, 10) == 0.0
    assert ndcg_at_k(run, qrels, 10) == 0.0


def test_bootstrap_detects_better_system():
    qr = {f"q{i}": {"a": 2} for i in range(20)}
    good = {q: ["a", "x"] for q in qr}
    bad = {q: ["x", "y"] for q in qr}
    mean, (lo, hi) = bootstrap_diff(bad, good, qr, n=200)
    assert mean > 0 and lo > 0
