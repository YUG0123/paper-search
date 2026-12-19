# Research Paper Search Engine

Search over arXiv ML papers that compares **BM25, dense embeddings, hybrid fusion (RRF) and cross-encoder reranking**, tests an embedding model
fine-tuned with mined hard negatives, and adds a **RAG layer** that answers questions with cited papers and measures how faithful those answers are.
Every comparison is scored on the same evaluation set and tested for statistical significance, so the claims below are ones the data supports.

**Live demo:** https://huggingface.co/spaces/Yug-k/paper-search

## Highlights

- On a 600-query benchmark over 20,000 arXiv papers, **hybrid retrieval with cross-encoder reranking reached NDCG@10 0.936 versus 0.857 for BM25** (+0.079, 95% bootstrap interval [0.058, 0.101]).
- Dense retrieval alone was **not** significantly better than BM25. The hybrid is what helps, because the two retrievers fail on different queries.
- Fine-tuning the embedding model (with a train/eval leakage check) improved dense retrieval by 0.017 NDCG@10 but **gave no gain once fusion and reranking were added**.
- The RAG layer cites a real retrieved paper every time, but only 48% of answer sentences carry a citation. A 40-claim human audit found **80% of cited claims supported** (95% interval 65-90%), and showed the automatic judge is too strict.

## Live demo

A Gradio app on a free Hugging Face ZeroGPU Space.

- **Search:** run a query with BM25, dense, hybrid or hybrid + rerank. In the hybrid modes each result shows where BM25 and the dense model ranked it, so you can watch the retrievers disagree. Per-stage timings are shown.
- **RAG examples:** the 50 real answers from the evaluation, each with the retrieved papers, the source paper flagged, and a claim-by-claim faithfulness verdict. These are **precomputed**: the language model is not run live.
- Because the Space uses ZeroGPU, each visitor has a limited daily GPU allowance, so heavy use can hit a quota.

Latency of the live search (20 queries per method after one warm-up call, 0 failures):

| Method | Search compute, median (p95) | Visitor-perceived, median (p95) |
|---|---|---|
| BM25 | 88 ms (174) | 2.5 s (4.3) |
| Dense | 14 ms (399) | 2.6 s (4.1) |
| Hybrid | 85 ms (134) | 2.5 s (3.0) |
| Hybrid + rerank | 146 ms (200) | 2.7 s (3.0) |

The "visitor-perceived" column was measured by a client script and includes the network round trip and platform overhead. Every method takes about 2.5 s end to end, including BM25, which does not use the GPU,
so most of that time appears to be platform overhead (GPU allocation, queueing) rather than retrieval. Use the first column to compare methods. Sample size is small (n = 20 per method).

## Retrieval results

Corpus: 20,000 arXiv papers (cs.CL / cs.LG / cs.IR / cs.CV / cs.AI, 2015-2025). Evaluation: **600 queries** whose wording differs from the paper's abstract (see "Evaluation set"). Each query has one labeled paper.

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

### Retrieval findings

1. **Combining lexical and semantic retrieval pays off.** BM25 and dense fail on different queries. Dense finds the right paper in the top 10 on 38 queries that BM25 misses; BM25 does so on 12. Hybrid fusion recovers most of both.
2. **Dense wins on abstract, generically worded queries; BM25 wins on literal technical terms.** For "What standards should be established for creating effective dialogue systems?" BM25 ranks the paper outside the top 100 and dense ranks it 2nd. For "hybrid lstm resnet dynamics simulation" BM25 ranks it 1st and base dense 28th.
3. **Query wording changes which retriever is better.** On a 200-query set whose queries reuse the abstract's own wording, BM25 beat dense (NDCG@10 0.937 vs 0.901, no significance test). On paraphrased queries the order flipped. Evaluating only on queries that echo the document flatters keyword search.
4. **Fine-tuning helped the standalone retriever but not the pipeline.** Training on title-to-abstract pairs with mined hard negatives (training papers disjoint from every evaluation paper, enforced by a leakage check) improved dense retrieval by 0.017 NDCG@10. Once BM25 fusion and a reranker are present, the gain disappears.
5. **Equal-weight RRF can dilute a confident retriever.** On queries where dense ranks the paper 1st or 2nd and BM25 has nothing, hybrid sometimes pushes it down (for example 2nd to 36th). Weighted fusion tuned on a separate dev split is a natural next experiment.

## RAG: cited answers and faithfulness

Pipeline: question -> hybrid + rerank retrieval (top 5 papers) -> Qwen2.5-3B-Instruct writes a 2-4 sentence answer citing `[1]`..`[5]`
-> each cited sentence is checked against the abstract(s) it cites by a judge model -> a **human audit** measures how far the judge can be trusted.
Evaluated on 50 of the question-style queries from the evaluation set, each of which has a known source paper.

| Metric | Result |
|---|---|
| Source paper in the 5 retrieved papers | 98% (49 of 50) |
| Answer cites the source paper (answered questions where it was retrieved) | 96% (43 of 45) |
| Citation marks that point to a real retrieved paper | 100% |
| Answer sentences that carry a citation | 48% (75 of 157) |
| Abstained ("the papers do not answer this") | 8% (4 of 50) |
| Judge: cited claims supported | 61% (46 of 75), a **lower bound** (see below) |
| **Human audit: cited claims supported** | **80% (32 of 40; 95% interval 65-90%)** |
| Mean time per answer (retrieval + generation, T4 GPU) | 5.7 s |

### Judge reliability (40 claims labeled by hand)

| | Human: supported | Human: not supported |
|---|---|---|
| **Judge: supported** | 23 | 2 |
| **Judge: not supported** | 9 | 6 |

Agreement 72.5%, Cohen's kappa 0.35 (fair). The judge (the same 3B model) is **too strict**: it rejected 9 of the 32 claims a human accepted,
including near-verbatim restatements of the abstract. When it says "supported" it is right 23 of 25 times. The 61% judge figure
therefore understates faithfulness, and the 80% human-verified figure is the one to trust.

### RAG findings and limitations

- **Retrieval is not the bottleneck.** The source paper is in the top 5 for 49 of 50 questions, and no citation is hallucinated.
- **Citing is sparse.** Only 48% of answer sentences cite a paper, and **uncited sentences are never checked**, so the faithfulness numbers cover cited claims only.
  Typical uncited sentences are elaborations or "Therefore..." conclusions that go beyond the abstract.
- **Occasional wrong-paper citation.** In one inspected answer the model described a different retrieved paper than the one the question came from.
- **Faithfulness is not correctness.** There are no reference answers, so the audit shows whether a claim is supported by the cited abstract, not whether the answer is complete or best.
- **One annotator** (the author) and a small sample (40 claims), so the 80% has a wide interval.
- Natural next steps: a prompt that requires a citation on every sentence, a stronger judge model, and a second annotator.

## Evaluation set

- 600 queries generated with Qwen2.5-3B-Instruct (a free open model) from sampled abstracts, in three styles: keyword, question, description.
- Prompted to **use different words than the abstract**, then filtered to drop queries that copy the title, refer to "the paper" or "your method", or contain garbled tokens.
- An earlier set that reused abstract wording gave BM25 an NDCG@10 of 0.937, which was too easy to separate systems, so it is kept only as a contrast (`results/lexical`).
- Style labels in the results are inferred from the query text, not taken from the generator.

## Limitations

- **One labeled paper per query.** Vague queries match many papers but only one counts, so absolute scores are lower bounds. Six of 600 queries are found by no system in the top 10, all of them vague.
- **Queries are LLM-generated from abstracts, not real user searches.** A small hand-labeled gold set with all relevant papers marked would address this.
- **Small corpus (20K papers).** Scores would fall on a larger corpus.
- **Near the ceiling.** The best system scores 0.936, so future improvements will be hard to detect.
- Single run with deterministic embeddings. No variance across training seeds for the fine-tuning result.
- The demo's timings come from a shared ZeroGPU Space and a small sample, so they describe that deployment, not the retrieval code.

## Repository

```
src/data.py            load and filter the arXiv metadata dump (sampled uniformly across years)
src/retrievers.py      BM25, dense retriever, RRF fusion, cross-encoder reranker
src/metrics.py         Recall@K, MRR, NDCG, bootstrap helper
src/make_queries.py    evaluation-set generation and filtering
src/rag.py             cited-answer prompt, claim splitting, faithfulness judge, human-audit scoring
src/hf_client.py       free open-model backend (query generation, RAG answers, judging)
train/finetune.py      fine-tuning with hard negatives and train/eval leakage guard
run_experiments.py     run every retrieval system on an evaluation set
analyze.py             significance tests and error analysis
run_rag.py             RAG evaluation (answers, summary, audit file) and audit scoring
check_rag.py           verifies the audit file matches the answers file
demo/                  Gradio app (app.py, engine.py), asset builder, latency measurement script
notebooks/             Colab notebooks for the GPU steps
data/queries_*.jsonl   evaluation sets
results/               tables, per-query ranks, analysis, RAG outputs and demo latency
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

# 3. run all retrieval systems
python run_experiments.py --data arxiv-metadata-oai-snapshot.json --n 20000 \
    --queries data/queries_paraphrase_n20000.jsonl --finetuned models/bge-arxiv --out results/paraphrase

# 4. significance tests and error analysis
python analyze.py --results results/paraphrase

# 5. RAG: cited answers + faithfulness, then label results/rag/audit.csv (S or U per row) and score it
python run_rag.py --data arxiv-metadata-oai-snapshot.json --n 20000 \
    --queries data/queries_paraphrase_n20000.jsonl --num 50 --k 5 --out results/rag
python run_rag.py --score-audit results/rag/audit.csv
python check_rag.py results/rag

# 6. demo: build the Space's data files, upload demo/ to a Gradio Space, then measure it
python demo/build_assets.py --data arxiv-metadata-oai-snapshot.json --n 20000 --out demo_assets
python demo/measure_latency.py --space USER/SPACE --queries data/queries_paraphrase_n20000.jsonl --num 20 --hardware "ZeroGPU"
```

Models: `BAAI/bge-small-en-v1.5` (embeddings), `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker), `Qwen/Qwen2.5-3B-Instruct` (query generation, answers, judge).
