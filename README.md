# Research Paper Search Engine

Retrieval over arXiv ML papers that compares **BM25, dense embeddings, hybrid fusion (RRF) and cross-encoder reranking**,
plus an embedding model fine-tuned with mined hard negatives. Every comparison is scored on the same evaluation set and
tested for statistical significance with a paired bootstrap, so the claims below are ones the data supports.

> **Status:** retrieval, evaluation and fine-tuning are complete. A RAG answer layer, a live demo and a hand-labeled gold set are planned.

## Results

Corpus: 20,000 arXiv papers (cs.CL / cs.LG / cs.IR / cs.CV / cs.AI, 2015-2025). Evaluation: **600 queries** whose wording differs
from the paper's abstract (see "Evaluation set"). Each query has one labeled paper.

| System | NDCG@10 | MRR@10 | Recall@100 | ms/query* |
|---|---|---|---|---|
| BM25 | 0.857 | 0.839 | 0.965 | 108 |
| Dense (bge-small-en-v1.5) | 0.878 | 0.853 | 0.988 | 25 |
| Hybrid (BM25 + dense, RRF) | 0.900 | 0.884 | 0.993 | 163 |
| **Hybrid + cross-encoder rerank** | **0.936** | **0.921** | 0.993 | 415 |
| Dense (fine-tuned) | 0.895 | 0.874 | 0.993 | 27 |
| Hybrid (fine-tuned) | 0.900 | 0.884 | 0.995 | 171 |
| Hybrid (fine-tuned) + rerank | 0.933 | 0.918 | 0.995 | 427 |

\*Colab T4 GPU for dense and reranking; BM25 is the pure-Python `rank_bm25` library on CPU, so its latency reflects that implementation, not BM25 itself.

### What the data supports (paired bootstrap, 95% confidence intervals, 600 queries)

| Claim | NDCG@10 difference | 95% interval | Supported? |
|---|---|---|---|
| Hybrid beats BM25 | +0.044 | [+0.029, +0.058] | Yes |
| Hybrid beats dense alone | +0.023 | [+0.004, +0.041] | Yes, modestly |
| Reranking improves hybrid | +0.036 | [+0.019, +0.053] | Yes |
| Hybrid + rerank beats BM25 | +0.079 | [+0.058, +0.101] | Yes |
| Dense alone beats BM25 | +0.021 | [-0.004, +0.046] | **No** (not significant) |
| Fine-tuning improves dense alone | +0.017 | [+0.004, +0.031] | Yes, small |
| Fine-tuning improves hybrid | -0.001 | [-0.009, +0.008] | **No effect** |
| Fine-tuning improves hybrid + rerank | -0.003 | [-0.007, +0.001] | **No effect** |

Intervals whose lower bound is just above zero (+0.004) should be read as "small", since 16 comparisons were run.

## Findings

1. **Combining lexical and semantic retrieval pays off.** BM25 and dense fail on different queries. Dense finds the right paper in the top 10 on 38 queries that BM25 misses; BM25 does so on 12. Hybrid fusion recovers most of both.
2. **Dense wins on abstract, generically worded queries; BM25 wins on literal technical terms.** For "What standards should be established for creating effective dialogue systems?" BM25 ranks the paper outside the top 100 and dense ranks it 2nd. For "hybrid lstm resnet dynamics simulation" BM25 ranks it 1st and base dense 28th.
3. **Query wording changes which retriever is better.** On a 200-query set whose queries reuse the abstract's own wording, BM25 beat dense (NDCG@10 0.937 vs 0.901, no significance test). On paraphrased queries the order flipped. Evaluating only on queries that echo the document flatters keyword search.
4. **Fine-tuning helped the standalone retriever but not the pipeline.** Training on title-to-abstract pairs with mined hard negatives (training papers disjoint from every evaluation paper, enforced by a leakage check) improved dense retrieval by 0.017 NDCG@10. Once BM25 fusion and a reranker are present, the gain disappears.
5. **Equal-weight RRF can dilute a confident retriever.** On queries where dense ranks the paper 1st or 2nd and BM25 has nothing, hybrid sometimes pushes it down (for example 2nd to 36th). Weighted fusion tuned on a separate dev split is a natural next experiment.

## Evaluation set

- 600 queries generated with Qwen2.5-3B-Instruct (a free open model) from sampled abstracts, in three styles: keyword, question, description.
- Prompted to **use different words than the abstract**, then filtered to drop queries that copy the title, refer to "the paper" or "your method", or contain garbled tokens.
- An earlier set that reused abstract wording gave BM25 an NDCG@10 of 0.937, which was too easy to separate systems, so it is kept only as a contrast (`results/lexical`).
- Style labels in the results are inferred from the query text, not taken from the generator.

## Limitations

- **One labeled paper per query.** Vague queries match many papers but only one counts, so absolute scores are lower bounds. Six of 600 queries are found by no system in the top 10, all of them vague.
- **Queries are LLM-generated from abstracts, not real user searches.** A small hand-labeled gold set with all relevant papers marked is planned.
- **Small corpus (20K).** Scores would fall on a larger corpus; a scaling experiment is planned.
- **Near the ceiling.** The best system scores 0.936, so future improvements will be hard to detect.
- Single run with deterministic embeddings. No variance across training seeds for the fine-tuning result.

## Repository

```
src/data.py            load and filter the arXiv metadata dump (sampled uniformly across years)
src/retrievers.py      BM25, dense retriever, RRF fusion, cross-encoder reranker
src/metrics.py         Recall@K, MRR, NDCG, bootstrap helper
src/make_queries.py    evaluation-set generation and filtering
src/hf_client.py       free open-model backend for query generation
train/finetune.py      fine-tuning with hard negatives and train/eval leakage guard
run_experiments.py     run every system on an evaluation set
analyze.py             significance tests and error analysis
notebooks/             Colab notebooks for GPU steps
data/queries_*.jsonl   evaluation sets
results/               tables, per-query ranks and analysis for each evaluation set
tests/                 unit tests
```

## Reproduce

Requires the arXiv metadata dump (`arxiv-metadata-oai-snapshot.json`). GPU steps are easiest on Colab.

```bash
pip install -r requirements.txt
python -m pytest -q

# 1. evaluation queries (GPU; free open model)
python -m src.make_queries --data arxiv-metadata-oai-snapshot.json --n 20000 --num-queries 600 --backend hf --mode paraphrase

# 2. fine-tune the embedding model
python -m train.finetune --data arxiv-metadata-oai-snapshot.json --out models/bge-arxiv

# 3. run all systems
python run_experiments.py --data arxiv-metadata-oai-snapshot.json --n 20000 \
    --queries data/queries_paraphrase_n20000.jsonl --finetuned models/bge-arxiv --out results/paraphrase

# 4. significance tests and error analysis
python analyze.py --results results/paraphrase
```

Models: `BAAI/bge-small-en-v1.5` (embeddings), `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker), `Qwen/Qwen2.5-3B-Instruct` (query generation).
