"""Score every search system on the evaluation set.

    python run_experiments.py --data D:\\arxiv-metadata-oai-snapshot.json --n 20000 --systems bm25
    python run_experiments.py --data D:\\arxiv-metadata-oai-snapshot.json --n 20000      (all systems)

Writes results/results.csv (headline table), results/by_style.csv and results/per_query.csv.
"""
import argparse
import os
import time

import pandas as pd

from src.data import load_arxiv
from src.make_queries import load_queries
from src.metrics import evaluate, ndcg_at_k
from src.retrievers import BM25, Dense, Reranker, rrf

RERANK_DEPTH = 50  # how many hybrid candidates the cross-encoder re-sorts


def model_tag(path):
    """Cache-name tag for a model. For a local folder it includes the newest file's timestamp, so a
    re-trained model never silently reuses the old model's saved embeddings."""
    if os.path.isdir(path):
        newest = max(os.path.getmtime(os.path.join(path, f)) for f in os.listdir(path))
        name = os.path.basename(os.path.normpath(path))
        return f"{name}-{int(newest)}"
    return os.path.basename(path)


def build_systems(df, which, n, device=None, finetuned=None):
    """Returns {name: search_function}. Each function maps a query to [(doc_index, score)] (top 100)."""
    texts = df["text"].tolist()
    which = set(which)
    bm = BM25(texts)
    systems = {}
    if "bm25" in which:
        systems["BM25"] = lambda q: bm.search(q, 100)
    needs_dense = which & {"dense", "hybrid", "rerank"}
    if needs_dense:
        dense = Dense(texts, cache=f"data/emb_bge-small_n{n}.npy", device=device)
        if "dense" in which:
            systems["Dense (bge-small)"] = lambda q: dense.search(q, 100)
        hybrid = lambda q: rrf([bm.search(q, 100), dense.search(q, 100)], k=100)
        if "hybrid" in which:
            systems["Hybrid (RRF)"] = hybrid
        if "rerank" in which:
            reranker = Reranker(texts, device=device)

            def hybrid_rerank(q):
                cands = hybrid(q)
                top = reranker.rerank(q, cands[:RERANK_DEPTH], k=RERANK_DEPTH)
                return top + cands[RERANK_DEPTH:]  # keep the rest so Recall@100 stays comparable
            systems["Hybrid + rerank"] = hybrid_rerank
        if finetuned:  # same systems again, with the fine-tuned embedding model
            ft = Dense(texts, model_name=finetuned, cache=f"data/emb_{model_tag(finetuned)}_n{n}.npy", device=device)
            if "dense" in which:
                systems["Dense (fine-tuned)"] = lambda q: ft.search(q, 100)
            hybrid_ft = lambda q: rrf([bm.search(q, 100), ft.search(q, 100)], k=100)
            if "hybrid" in which:
                systems["Hybrid (RRF, fine-tuned)"] = hybrid_ft
            if "rerank" in which:
                def hybrid_ft_rerank(q):
                    cands = hybrid_ft(q)
                    top = reranker.rerank(q, cands[:RERANK_DEPTH], k=RERANK_DEPTH)
                    return top + cands[RERANK_DEPTH:]
                systems["Hybrid (fine-tuned) + rerank"] = hybrid_ft_rerank
    return systems


def run_experiment(df, queries, qrels, meta, systems):
    ids = df["id"].tolist()
    rows, runs, latency = [], {}, {}
    for name, search in systems.items():
        t = time.time()
        runs[name] = {qid: [ids[i] for i, _ in search(q)] for qid, q in queries.items()}
        latency[name] = (time.time() - t) / len(queries) * 1000
        m = evaluate(runs[name], qrels)
        rows.append({"System": name, **m, "ms/query": latency[name]})
        print(f"finished {name}")
    table = pd.DataFrame(rows).set_index("System").round(3)

    styles = sorted(set(meta.values()))
    by_style = pd.DataFrame({
        s: {name: ndcg_at_k(run, {q: qrels[q] for q in qrels if meta[q] == s}, 10)
            for name, run in runs.items()}
        for s in styles}).round(3)
    by_style.index.name = "NDCG@10 by style"

    pq = pd.DataFrame({"qid": list(queries), "style": [meta[q] for q in queries],
                       "query": list(queries.values()),
                       "doc_id": [next(iter(qrels[q])) for q in queries]})
    for name, run in runs.items():  # rank of the correct paper (empty = not in top 100)
        pq[f"rank_{name}"] = [run[q].index(d) + 1 if d in run[q] else None
                              for q, d in zip(pq.qid, pq.doc_id)]
    return table, by_style, pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--queries", default=None)
    p.add_argument("--systems", default="bm25,dense,hybrid,rerank")
    p.add_argument("--device", default=None)
    p.add_argument("--finetuned", default=None, help="path to a fine-tuned model folder (adds 3 more systems)")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    df = load_arxiv(a.data, max_docs=a.n)
    queries, qrels, meta = load_queries(a.queries or f"data/queries_n{a.n}.jsonl", corpus_ids=df["id"], relabel=True)
    print(f"{len(df)} papers, {len(queries)} queries")
    systems = build_systems(df, a.systems.split(","), a.n, a.device, a.finetuned)
    table, by_style, pq = run_experiment(df, queries, qrels, meta, systems)

    os.makedirs(a.out, exist_ok=True)
    table.to_csv(f"{a.out}/results.csv")
    by_style.to_csv(f"{a.out}/by_style.csv")
    pq.to_csv(f"{a.out}/per_query.csv", index=False)
    print("\n" + table.to_string())
    print("\n" + by_style.to_string())


if __name__ == "__main__":
    main()
