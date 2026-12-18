"""Search engine behind the demo: BM25, dense, hybrid (RRF) and hybrid + cross-encoder rerank, with per-stage timings.

The logic is separate from the user interface so it can be tested without downloading any model.
"""
import csv
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

try:  # on the Hugging Face Space, retrievers.py sits next to this file
    from retrievers import BM25, Dense, Reranker, rrf
except ImportError:  # in the repository, use src/retrievers.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.retrievers import BM25, Dense, Reranker, rrf

MODES = ["BM25", "Dense", "Hybrid (BM25 + dense)", "Hybrid + rerank"]
RERANK_DEPTH = 50     # candidates the cross-encoder re-sorts (same as in the evaluation)
CANDIDATES = 100


class SearchEngine:
    def __init__(self, df, bm25, dense, reranker=None):
        self.df, self.bm25, self.dense, self.reranker = df, bm25, dense, reranker

    def search(self, query, mode="Hybrid + rerank", k=10):
        """Returns (results, timings_ms). Each result: title, id, abstract, score, bm25_rank, dense_rank."""
        t_all = time.perf_counter()
        timings, b, d = {}, None, None
        if mode != "Dense":
            t = time.perf_counter()
            b = self.bm25.search(query, CANDIDATES)
            timings["BM25"] = (time.perf_counter() - t) * 1000
        if mode != "BM25":
            t = time.perf_counter()
            d = self.dense.search(query, CANDIDATES)
            timings["Dense"] = (time.perf_counter() - t) * 1000

        if mode == "BM25":
            ranked = b
        elif mode == "Dense":
            ranked = d
        else:
            t = time.perf_counter()
            ranked = rrf([b, d], k=CANDIDATES)
            timings["Fusion"] = (time.perf_counter() - t) * 1000
            if mode == "Hybrid + rerank" and self.reranker is not None:
                t = time.perf_counter()
                ranked = self.reranker.rerank(query, ranked[:RERANK_DEPTH], k=RERANK_DEPTH)
                timings["Rerank"] = (time.perf_counter() - t) * 1000
        timings["Total"] = (time.perf_counter() - t_all) * 1000

        b_rank = {i: r for r, (i, _) in enumerate(b, 1)} if b else {}
        d_rank = {i: r for r, (i, _) in enumerate(d, 1)} if d else {}
        results = []
        for i, score in ranked[:k]:
            row = self.df.iloc[i]
            results.append({"title": row["title"], "id": row["id"], "abstract": row["abstract"], "score": float(score),
                            "bm25_rank": b_rank.get(i), "dense_rank": d_rank.get(i)})
        return results, timings


# ---------- formatting ----------
_MD = re.compile(r"([\\`*_{}\[\]<>#|~])")


def esc(text):
    """Escape Markdown characters so abstracts and titles display literally."""
    return _MD.sub(r"\\\1", str(text))


def _rank(r):
    return f"#{r}" if r else "outside top 100"


def format_results(results, mode, snippet_chars=350):
    if not results:
        return "No results."
    lines = []
    for n, r in enumerate(results, 1):
        meta = []
        if mode in ("Hybrid (BM25 + dense)", "Hybrid + rerank"):
            meta.append(f"BM25 {_rank(r['bm25_rank'])} · dense {_rank(r['dense_rank'])}")
        if mode == "Hybrid + rerank":
            meta.append(f"reranker score {r['score']:.2f}")
        snippet = r["abstract"][:snippet_chars] + ("…" if len(r["abstract"]) > snippet_chars else "")
        lines.append(f"**{n}. {esc(r['title'])}**  \n[arXiv:{r['id']}](https://arxiv.org/abs/{r['id']})"
                     + (f" · {' · '.join(meta)}" if meta else "") + f"\n\n> {esc(snippet)}\n")
    return "\n".join(lines)


def format_timings(timings):
    parts = [f"{k} {v:.0f} ms" for k, v in timings.items() if k != "Total"]
    return f"**{timings['Total']:.0f} ms total** ({', '.join(parts)}) on a free shared CPU"


# ---------- precomputed RAG examples ----------
def load_rag_examples(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rag_choices(records):
    return [f"{r['qid']}: {r['question']}" for r in records]


def _cell(text):
    return esc(re.sub(r"\s+", " ", str(text)))


def format_rag_example(rec):
    out = [f"### Question\n{esc(rec['question'])}\n"]
    if rec["abstained"]:
        out.append("### Answer\nThe model abstained: it said the retrieved papers do not answer this question.\n")
    out.append(f"### Answer (Qwen2.5-3B-Instruct, precomputed)\n{esc(rec['answer'])}\n")
    out.append("### Retrieved papers (hybrid + rerank, top 5)")
    for n, p in enumerate(rec["retrieved"], 1):
        flag = "  ← **the paper this question was written from**" if p["id"] == rec["gold_id"] else ""
        out.append(f"{n}. {esc(p['title'])} ([arXiv:{p['id']}](https://arxiv.org/abs/{p['id']})){flag}")
    if rec["claims"]:
        out.append("\n### Claim check\nEach sentence that cites a paper was checked against that paper's abstract by a judge model.\n")
        out.append("| Sentence | Cited | Judge verdict |\n|---|---|---|")
        for c in rec["claims"]:
            verdict = {True: "✅ supported", False: "❌ not supported", None: "— no citation, not checked"}[c["supported"]]
            cited = ", ".join(f"[{i}]" for i in c["cited"]) or "—"
            out.append(f"| {_cell(c['text'])} | {esc(cited)} | {verdict} |")
    return "\n".join(out)


def load_summary(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["metric"]: float(row["value"]) for row in csv.DictReader(f)}


def format_summary(s):
    if not s:
        return ""
    pct = lambda k: f"{100 * s[k]:.0f}%"
    return (f"**Over {int(s['questions'])} evaluation questions:** the source paper was in the retrieved top 5 for {pct('context_recall')}; "
            f"the answer cited it in {pct('cited_gold_rate')} of the answers where it was retrieved; "
            f"{pct('citation_rate')} of answer sentences cite a paper; {pct('valid_citation_rate')} of citations point to a real retrieved paper; "
            f"{pct('abstain_rate')} of questions were abstained. The judge calls {pct('faithfulness_judge')} of cited claims supported "
            f"(a human audit of 40 claims found about 80%, because the judge is too strict).")


# ---------- real engine (downloads models; not used in tests) ----------
def load_engine(folder):
    df = pd.read_csv(os.path.join(folder, "corpus.csv.gz"))
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    bm25 = BM25(texts)
    dense = Dense(texts, cache=os.path.join(folder, "embeddings.npy"))
    dense.emb = dense.emb.astype(np.float32)
    return SearchEngine(df, bm25, dense, Reranker(texts))
