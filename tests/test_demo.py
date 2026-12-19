import json

import numpy as np
import pandas as pd
import pytest

from demo.engine import (MODES, SearchEngine, esc, format_rag_example, format_results, format_summary,
                         format_timings, load_rag_examples, load_summary, rag_choices)
from src.retrievers import BM25, Dense, Reranker, tokenize

DOCS = [
    ("1001.0001", "Attention for translation", "neural machine translation with attention mechanism"),
    ("1001.0002", "Image recognition", "convolutional networks for image classification on imagenet"),
    ("1001.0003", "Fraud graphs", "graph neural networks detect fraud in transaction networks"),
    ("1001.0004", "ECG arrhythmia", "deep learning detects arrhythmia in ecg heart signals"),
]


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True, **kw):
        out = np.zeros((len(texts), 64))
        for r, t in enumerate(texts):
            for w in tokenize(t):
                out[r, hash(w) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class FakeCrossEncoder:
    def predict(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(d))) for q, d in pairs]


def make_engine(with_reranker=True):
    df = pd.DataFrame(DOCS, columns=["id", "title", "abstract"])
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    return SearchEngine(df, BM25(texts), Dense(texts, encoder=FakeEncoder(), query_prefix=""),
                        Reranker(texts, model=FakeCrossEncoder()) if with_reranker else None)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_right_paper(mode):
    results, timings = make_engine().search("graph neural networks fraud detection", mode, k=3)
    assert results[0]["id"] == "1001.0003"
    assert len(results) == 3 and "Total" in timings


def test_timings_report_the_stages_that_ran():
    e = make_engine()
    assert set(e.search("fraud", "BM25")[1]) == {"BM25", "Total"}
    assert set(e.search("fraud", "Dense")[1]) == {"Dense", "Total"}
    assert set(e.search("fraud", "Hybrid + rerank")[1]) == {"BM25", "Dense", "Fusion", "Rerank", "Total"}


def test_hybrid_results_carry_both_ranks():
    r, _ = make_engine().search("fraud detection graph", "Hybrid (BM25 + dense)", k=2)
    assert r[0]["bm25_rank"] == 1 and r[0]["dense_rank"] is not None


def test_rerank_falls_back_to_hybrid_without_a_reranker():
    r, t = make_engine(with_reranker=False).search("fraud", "Hybrid + rerank", k=2)
    assert len(r) == 2 and "Rerank" not in t


def test_markdown_is_escaped_and_links_to_arxiv():
    r, t = make_engine().search("fraud", "BM25", k=1)
    md = format_results(r, "BM25")
    assert "https://arxiv.org/abs/1001.0003" in md and "Fraud graphs" in md
    assert esc("a_b*c|d[1]") == r"a\_b\*c\|d\[1\]"
    assert "ms total" in format_timings(t)
    assert format_results([], "BM25") == "No results."


def make_record(abstained=False):
    claim = lambda text, cited, sup: {"text": text, "cited": cited, "supported": sup, "evidence": "", "valid_marks": len(cited), "invalid_marks": 0}
    return {"qid": "q1", "question": "How does attention help?", "gold_id": "1001.0001",
            "retrieved": [{"id": "1001.0001", "title": "Attention for translation"}, {"id": "1001.0002", "title": "Image recognition"}],
            "gold_in_context": True, "answer": "Attention helps translation [1]. It is great | really.",
            "abstained": abstained, "cited_gold": True, "latency_s": 1.0,
            "claims": [] if abstained else [claim("Attention helps translation [1].", [1], True),
                                            claim("It is great | really.", [], None),
                                            claim("Wrong claim [2].", [2], False)]}


def test_rag_example_rendering():
    md = format_rag_example(make_record())
    assert "the paper this question was written from" in md
    assert "✅ supported" in md and "❌ not supported" in md and "no citation, not checked" in md
    assert "great \\| really" in md            # a pipe inside a table cell must not break the table
    assert "abstained" in format_rag_example(make_record(abstained=True))


def test_rag_loading_and_summary(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps(make_record()) + "\n")
    recs = load_rag_examples(str(p))
    assert rag_choices(recs) == ["q1: How does attention help?"]
    assert load_rag_examples(str(tmp_path / "missing.jsonl")) == []
    s = tmp_path / "s.csv"
    s.write_text("metric,value\nquestions,50.0\nabstain_rate,0.08\ncontext_recall,0.98\ncitation_rate,0.4777\n"
                 "valid_citation_rate,1.0\nfaithfulness_judge,0.6133\ncited_gold_rate,0.9556\n")
    text = format_summary(load_summary(str(s)))
    assert "50 evaluation questions" in text and "98%" in text and "96%" in text and "48%" in text
    assert format_summary({}) == ""


def test_ui_builds_and_search_runs():
    gr = pytest.importorskip("gradio")
    from demo.app import build_ui
    ui = build_ui(make_engine(), [make_record()], {})
    assert isinstance(ui, gr.Blocks)


def test_build_assets_alignment_check():
    from demo.build_assets import check_alignment
    # a corpus much larger than the 5 results the check looks at, so a mismatch can actually be detected
    df = pd.DataFrame({"id": [f"id{i}" for i in range(80)], "title": [f"topic{i} subject{i}" for i in range(80)],
                       "abstract": [f"words about item{i} and thing{i}" for i in range(80)]})
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    dense = Dense(texts, encoder=FakeEncoder(), query_prefix="")
    assert check_alignment(dense, df, sample=20) >= 0.9
    shuffled = df.iloc[::-1].reset_index(drop=True)          # rows no longer match the embeddings
    assert check_alignment(dense, shuffled, sample=20) < 0.5


def test_latency_helpers():
    from demo.measure_latency import parse_server_ms, summarize
    assert parse_server_ms("**458 ms total** (Dense 458 ms) on the allocated Space hardware") == 458.0
    assert parse_server_ms("**0 ms total** (BM25 0 ms)") == 0.0
    assert parse_server_ms("") is None and parse_server_ms(None) is None
    s = summarize([100, 200, 300, None])
    assert s["n"] == 3 and s["p50"] == 200.0
    assert summarize([])["n"] == 0


def test_measure_mode_stops_after_repeated_failures():
    from demo.measure_latency import measure_mode
    calls = {"n": 0}

    def flaky(q):
        calls["n"] += 1
        if calls["n"] > 2:
            raise RuntimeError("GPU quota exceeded")
        return "**120 ms total** (Dense 120 ms)"

    server, wall, failures, err = measure_mode(flaky, ["a", "b", "c", "d", "e", "f", "g"], max_consecutive_failures=3)
    assert server == [120.0, 120.0] and failures == 3 and "quota" in err
    assert calls["n"] == 5          # it gave up after 3 failures in a row instead of hammering the Space
