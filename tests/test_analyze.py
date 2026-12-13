import numpy as np
import pandas as pd
from analyze import ndcg10, mrr10, paired_bootstrap, disagreements, never_found, build_report


def test_single_label_metrics():
    assert ndcg10(1) == 1.0
    assert mrr10(2) == 0.5
    assert ndcg10(11) == 0.0 and ndcg10(float("nan")) == 0.0


def test_bootstrap_detects_a_clear_gain():
    a = np.array([0.0] * 50)
    b = np.array([1.0] * 50)
    m, lo, hi = paired_bootstrap(a, b, n=500)
    assert m == 1.0 and lo > 0


def test_bootstrap_no_difference():
    x = np.random.default_rng(0).random(60)
    m, lo, hi = paired_bootstrap(x, x, n=500)
    assert m == 0 and lo == 0 and hi == 0


def make_df():
    return pd.DataFrame({
        "query": ["q1", "q2", "q3", "q4"],
        "rank_BM25": [1, np.nan, 3, np.nan],
        "rank_Dense (bge-small)": [np.nan, 2, 4, np.nan],
    })


def test_disagreements_and_never_found():
    df = make_df()
    b_only, a_only = disagreements(df, "BM25", "Dense (bge-small)")
    assert list(b_only["query"]) == ["q2"] and list(a_only["query"]) == ["q1"]
    assert list(never_found(df, ["BM25", "Dense (bge-small)"])["query"]) == ["q4"]


def test_report_builds():
    rep = build_report(make_df())
    assert "Dense (bge-small) vs BM25" in rep and "NO system finds" in rep


def test_report_includes_finetuned_comparison():
    df = make_df()
    df["rank_Dense (fine-tuned)"] = [1, 1, np.nan, np.nan]
    rep = build_report(df)
    assert "Dense (fine-tuned) vs Dense (bge-small)" in rep
