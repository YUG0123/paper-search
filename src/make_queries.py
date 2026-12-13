"""Build the evaluation set.

We sample papers from the corpus and ask an LLM to write a realistic search query for each one.
The paper the query was written from is the "correct answer". A good search system should rank it high.
Queries come in 3 styles (keyword / question / description) so we can later see which style each
method handles best.

Run:  python -m src.make_queries --mode paraphrase --data D:\\arxiv-metadata-oai-snapshot.json --n 20000 --num-queries 200
Two backends:
  --backend hf         FREE. Runs an open model (Qwen2.5-3B-Instruct) on a GPU, e.g. Colab.   (default)
  --backend anthropic  Paid. Needs the ANTHROPIC_API_KEY environment variable.
"""
import argparse
import json
import os
import re

from src.data import load_arxiv

STYLES = {
    "keyword": "a short keyword-style search query of 3 to 6 words, like someone typing into a search box",
    "question": "a natural-language question of 8 to 15 words that this paper helps answer",
    "description": "a one-sentence description (10 to 18 words) of the problem or method, "
                   "as if asking for papers like this one",
}

PROMPT_PARAPHRASE = """You are a researcher who has NOT read the paper below but needs to find it.
Its abstract is given only so you know what it is about. Write {style}.
Rules: describe the need in DIFFERENT words than the abstract. Avoid the paper's specific technical terms and method names; use general descriptions, synonyms or broader concepts instead.
Do not copy the paper's title. The query must make sense on its own, so never write "the paper", "this work", "your method" or "the proposed method". Output ONLY the query.

Abstract: {abstract}
Query:"""

PROMPTS = {"lexical": None, "paraphrase": PROMPT_PARAPHRASE}  # "lexical" uses PROMPT below

PROMPT = """You are a researcher searching a database of papers. Below is the abstract of one paper.
Write {style}.
Rules: do not copy the paper's title. The query must make sense on its own to someone who has never seen the paper, so never write "the paper", "this work", "your method" or "the proposed method". Output ONLY the query.

Abstract: {abstract}
Query:"""


PROMPTS["lexical"] = PROMPT


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


_SELF_REFERENCE = re.compile(r"\b(the|this) (paper|work|study|proposed|authors?)\b|\b(your|our)\b", re.I)


_WH = {"how", "what", "why", "which", "when", "where", "who", "can", "does", "do", "is", "are", "should"}


def infer_style(query):
    """Label a query by what it LOOKS like, because the LLM's own style labels are unreliable.
    question: ends with '?' or starts with a question word
    keyword:  short (<=6 words), or lowercase and <=9 words, like text typed into a search box
    description: everything else"""
    q = query.strip()
    words = q.split()
    if not words:
        return "keyword"
    if q.endswith("?") or words[0].lower() in _WH:
        return "question"
    if len(words) <= 6 or (len(words) <= 9 and q[0].islower()):
        return "keyword"
    return "description"


def is_bad_query(query):
    """Queries that cannot work as real searches: they refer to 'the paper' / 'your method',
    or contain garbled snake_case tokens."""
    return bool(_SELF_REFERENCE.search(query)) or "_" in query


def copies_title(query, title, threshold=0.8):
    """True if almost all query words come straight from the title (too easy for keyword search)."""
    q = _words(query)
    t = set(_words(title))
    return bool(q) and sum(w in t for w in q) / len(q) >= threshold


def generate_queries(df, num_queries, client, model, out_path, seed=0, max_failures=5, prompt_template=None):
    """Write queries to out_path (one JSON per line). Safe to re-run: it resumes where it stopped."""
    prompt_template = prompt_template or PROMPT
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["doc_id"]] = rec
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_done, failures, skipped = len(done), 0, 0
    style_names = list(STYLES)
    shuffled = df.sample(len(df), random_state=seed)
    with open(out_path, "a", encoding="utf-8") as f:
        for _, row in shuffled.iterrows():
            if n_done >= num_queries:
                break
            if row["id"] in done:
                continue
            style = style_names[n_done % len(style_names)]
            prompt = prompt_template.format(style=STYLES[style], abstract=row["abstract"][:1500])
            try:
                resp = client.messages.create(model=model, max_tokens=80,
                                              messages=[{"role": "user", "content": prompt}])
                text = resp.content[0].text.strip().strip('"').strip()
                failures = 0
            except Exception as e:  # network / key / rate-limit problems
                failures += 1
                print(f"API error ({failures}/{max_failures}): {e}")
                if failures >= max_failures:
                    raise
                continue
            if not text or is_bad_query(text) or copies_title(text, row["title"]):
                skipped += 1
                continue
            rec = {"qid": f"q{n_done + 1:04d}", "query": text, "doc_id": row["id"], "style": style}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[row["id"]] = rec
            n_done += 1
            if n_done % 25 == 0:
                print(f"{n_done}/{num_queries} queries written")
    print(f"Done: {n_done} queries in {out_path} ({skipped} skipped as unusable or title copies)")
    return n_done


def load_queries(path, corpus_ids=None, relabel=False):
    """Read the query file. Returns (queries, qrels, meta):
         queries = {qid: text},  qrels = {qid: {doc_id: 2}},  meta = {qid: style}
    Queries whose paper is not in the corpus are dropped (they could never be found).
    relabel=True replaces the LLM's style label with infer_style(query)."""
    queries, qrels, meta, dropped = {}, {}, {}, 0
    ids = set(corpus_ids) if corpus_ids is not None else None
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if ids is not None and r["doc_id"] not in ids:
                dropped += 1
                continue
            queries[r["qid"]] = r["query"]
            qrels[r["qid"]] = {r["doc_id"]: 2}
            meta[r["qid"]] = infer_style(r["query"]) if relabel else r["style"]
    if dropped:
        print(f"Warning: dropped {dropped} queries whose paper is not in this corpus "
              f"(use the same --n as when you generated them)")
    return queries, qrels, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=20000, help="corpus size (must match run_experiments.py)")
    p.add_argument("--num-queries", type=int, default=200)
    p.add_argument("--mode", choices=["lexical", "paraphrase"], default="paraphrase",
                   help="paraphrase = queries use different words than the abstract (harder, more realistic)")
    p.add_argument("--backend", choices=["hf", "anthropic"], default="hf")
    p.add_argument("--model", default="claude-haiku-5-5", help="Anthropic model name (anthropic backend)")
    p.add_argument("--hf-model", default="Qwen/Qwen2.5-3B-Instruct", help="Hugging Face model (hf backend)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.backend == "hf":
        from src.hf_client import HFClient
        client, model = HFClient(args.hf_model), args.hf_model
    else:
        from anthropic import Anthropic  # reads ANTHROPIC_API_KEY from the environment
        client, model = Anthropic(), args.model
    df = load_arxiv(args.data, max_docs=args.n)
    default_name = f"queries_n{args.n}.jsonl" if args.mode == "lexical" else f"queries_paraphrase_n{args.n}.jsonl"
    out = args.out or f"data/{default_name}"
    generate_queries(df, args.num_queries, client, model, out, prompt_template=PROMPTS[args.mode])


if __name__ == "__main__":
    main()
