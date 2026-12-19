# Results

Output of `run_experiments.py` and `analyze.py` on a 20,000-paper corpus (Colab T4 GPU).

- `paraphrase/` - **main result.** 600 queries written to use different wording than the abstract. Seven systems
  (BM25, dense, hybrid, hybrid + rerank, and the three fine-tuned variants).
  - `results.csv` headline metrics, `by_style.csv` NDCG@10 per query style (inferred from the query text),
    `per_query.csv` the rank of the correct paper for every query and system,
    `analysis.md` significance tests (paired bootstrap) and error analysis.
- `lexical/` - auxiliary 200-query set whose queries reuse the abstract's wording (an easier test). Four systems, no
  fine-tuned variants and no significance analysis. Kept to show how much query wording matters.

Each query has one labeled relevant paper, so absolute scores are lower bounds. BM25 timings use the pure-Python
`rank_bm25` library on CPU; dense and reranking timings are on a GPU.
