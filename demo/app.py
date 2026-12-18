"""Research paper search demo (Gradio). Runs on a free Hugging Face Space (CPU)."""
import os
import sys

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from engine import (MODES, format_rag_example, format_results, format_summary, format_timings, load_engine,
                        load_rag_examples, load_summary, rag_choices)
except ImportError:
    from demo.engine import (MODES, format_rag_example, format_results, format_summary, format_timings, load_engine,
                             load_rag_examples, load_summary, rag_choices)

REPO = "https://github.com/YUG0123/paper-search"
EXAMPLES = ["how can large language models be made cheaper to run",
            "detecting fraud in financial transaction networks",
            "classifying heart rhythm from ECG signals",
            "reducing hallucination in language models",
            "self-supervised learning for medical images"]

INTRO = f"""# Research Paper Search
Search **20,000 arXiv ML papers** (cs.CL, cs.LG, cs.IR, cs.CV, cs.AI; 2015-2025) with four retrieval methods and compare them.
Hybrid retrieval with cross-encoder reranking scored NDCG@10 0.936 against 0.857 for BM25 on a 600-query benchmark. Code, results and
significance tests: [GitHub]({REPO})."""

ABOUT = f"""## What this is
A retrieval project with a measured evaluation, not just a demo. On a 600-query paraphrased benchmark over the same 20,000 papers:

| Method | NDCG@10 | MRR@10 |
|---|---|---|
| BM25 | 0.857 | 0.839 |
| Dense (bge-small-en-v1.5) | 0.878 | 0.853 |
| Hybrid (BM25 + dense, RRF) | 0.900 | 0.884 |
| Hybrid + cross-encoder rerank | **0.936** | **0.921** |

Hybrid beat BM25 and reranking beat hybrid, both with 95% bootstrap intervals clear of zero. Dense alone was **not** significantly better than BM25.

## What you can try here
- **Search:** switch methods on the same query. In the hybrid modes each result shows where BM25 and the dense model ranked it, so you can see
  the two retrievers disagree. BM25 wins on literal technical terms, dense on loosely worded queries.
- **RAG examples:** 50 real answers from the evaluation, written by an open 3B-parameter model with citations, plus a claim-by-claim faithfulness check.
  They are **precomputed**: this free CPU Space is too small to run the language model live.

## Honest limits
- The corpus is 20,000 papers, not all of arXiv.
- The benchmark queries are LLM-generated and each has one labeled paper, so absolute scores are lower bounds.
- The faithfulness judge is a small model that is too strict. A 40-claim human audit found 80% of cited claims supported (95% interval 65-90%).
- Timings above depend on the shared CPU this Space runs on.

Source and full write-up: [{REPO}]({REPO})"""


def build_ui(engine, rag_records, summary):
    def do_search(query, mode, k):
        query = (query or "").strip()[:300]
        if not query:
            return "Type a query above.", ""
        results, timings = engine.search(query, mode, int(k))
        return format_results(results, mode), format_timings(timings)

    by_label = {c: r for c, r in zip(rag_choices(rag_records), rag_records)}

    def show_rag(choice):
        return format_rag_example(by_label[choice]) if choice in by_label else "Pick a question."

    with gr.Blocks(title="Research Paper Search") as demo:
        gr.Markdown(INTRO)
        with gr.Tab("Search"):
            with gr.Row():
                query = gr.Textbox(label="Research query", placeholder="e.g. how can large language models be made cheaper to run", scale=3)
                mode = gr.Radio(MODES, value="Hybrid + rerank", label="Retrieval method", scale=2)
            k = gr.Slider(3, 20, value=8, step=1, label="Number of results")
            go = gr.Button("Search", variant="primary")
            timing = gr.Markdown()
            results = gr.Markdown()
            gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[query])
            go.click(do_search, [query, mode, k], [results, timing])
            query.submit(do_search, [query, mode, k], [results, timing])
        with gr.Tab("RAG examples (precomputed)"):
            gr.Markdown("Answers written by Qwen2.5-3B-Instruct from the top 5 retrieved papers, with a faithfulness check. "
                        "**Precomputed on a GPU during the evaluation, not generated live.**")
            if summary:
                gr.Markdown(format_summary(summary))
            if by_label:
                choice = gr.Dropdown(list(by_label), value=list(by_label)[0], label="Question")
                shown = gr.Markdown(show_rag(list(by_label)[0]))
                choice.change(show_rag, choice, shown)
            else:
                gr.Markdown("No RAG examples found.")
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    ui = build_ui(load_engine(HERE), load_rag_examples(os.path.join(HERE, "rag_answers.jsonl")),
                  load_summary(os.path.join(HERE, "rag_summary.csv")))
    ui.launch()
