"""Evaluate the RAG layer: cited answers over the retrieved papers, plus faithfulness checks.

    python run_rag.py --data /content/arxiv.json --n 20000 --queries data/queries_paraphrase_n20000.jsonl --num 50
    python run_rag.py --score-audit results/rag/audit.csv        (after you fill in human_label with S or U)

Uses the question-style queries of the evaluation set: each one has a known source paper, so we can also check that
the answer cites it.
"""
import argparse
import json
import os
import random

import pandas as pd

from src.rag import build_audit, run_rag_eval, score_audit, summarize


def make_client(backend, model):
    if backend == "hf":
        from src.hf_client import HFClient
        return HFClient(model)
    from anthropic import Anthropic
    return Anthropic()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--queries", default=None)
    p.add_argument("--num", type=int, default=50, help="number of questions")
    p.add_argument("--k", type=int, default=5, help="papers given to the model")
    p.add_argument("--backend", choices=["hf", "anthropic"], default="hf")
    p.add_argument("--gen-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--judge-model", default=None, help="default: same model as --gen-model")
    p.add_argument("--audit-size", type=int, default=40)
    p.add_argument("--out", default="results/rag")
    p.add_argument("--keep-audit", default=None, help="earlier audit.csv with your S/U labels to carry over")
    p.add_argument("--score-audit", default=None, help="path to a human-labeled audit.csv")
    a = p.parse_args()

    if a.score_audit:
        for k, v in score_audit(a.score_audit).items():
            print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
        return
    if not a.data:
        p.error("--data is required")

    from run_experiments import build_systems
    from src.data import load_arxiv
    from src.make_queries import load_queries

    df = load_arxiv(a.data, max_docs=a.n)
    queries, qrels, meta = load_queries(a.queries or f"data/queries_n{a.n}.jsonl", corpus_ids=df["id"], relabel=True)
    qids = sorted(q for q in queries if meta[q] == "question")
    random.Random(0).shuffle(qids)
    questions = [{"qid": q, "question": queries[q], "gold_id": next(iter(qrels[q]))} for q in qids[:a.num]]
    print(f"{len(df)} papers; {len(questions)} questions (of {len(qids)} question-style queries)")

    search = build_systems(df, ["rerank"], a.n)["Hybrid + rerank"]
    rows = df[["id", "title", "abstract"]].to_dict("records")
    retrieve = lambda q: [rows[i] for i, _ in search(q)]

    gen = make_client(a.backend, a.gen_model)
    judge = gen if a.judge_model in (None, a.gen_model) else make_client(a.backend, a.judge_model)
    records = run_rag_eval(questions, retrieve, gen, judge, k=a.k, gen_model=a.gen_model,
                           judge_model=a.judge_model or a.gen_model)

    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/answers.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(records)
    pd.DataFrame({"metric": list(summary), "value": list(summary.values())}).to_csv(f"{a.out}/summary.csv", index=False)
    build_audit(records, a.audit_size, keep=a.keep_audit).to_csv(f"{a.out}/audit.csv", index=False)
    for k, v in summary.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    print(f"\nSaved to {a.out}/. Next: open {a.out}/audit.csv, fill human_label (S or U) for each EMPTY row, then run:")
    print(f"  python run_rag.py --score-audit {a.out}/audit.csv")


if __name__ == "__main__":
    main()
