# Results

Output of `run_experiments.py`, `analyze.py`, `run_rag.py` and `demo/measure_latency.py` on a 20,000-paper corpus (Colab T4 GPU unless noted).

- `paraphrase/` - **main retrieval result.** 600 queries written to use different wording than the abstract. Seven systems
  (BM25, dense, hybrid, hybrid + rerank, and the three fine-tuned variants).
  - `results.csv` headline metrics, `by_style.csv` NDCG@10 per query style (inferred from the query text),
    `per_query.csv` the rank of the correct paper for every query and system,
    `analysis.md` significance tests (paired bootstrap) and error analysis.
- `lexical/` - auxiliary 200-query set whose queries reuse the abstract's wording (an easier test). Four systems, no
  fine-tuned variants and no significance analysis. Kept to show how much query wording matters.
- `rag/` - RAG evaluation on 50 questions: `answers.jsonl` (retrieved papers, cited answer, per-claim judge verdicts),
  `summary.csv` (headline metrics), `audit.csv` (40 claims with the judge's verdict and a human S/U label).
- `demo_latency_zerogpu.csv` - latency of the live demo on a free Hugging Face ZeroGPU Space: 20 queries per method,
  server-reported search time and client-measured end-to-end time.

Each query has one labeled relevant paper, so absolute retrieval scores are lower bounds. BM25 timings use the pure-Python
`rank_bm25` library on CPU; dense and reranking timings are on a GPU. RAG faithfulness is measured against the cited abstracts,
not against reference answers.
