"""Build the data files the Hugging Face Space needs (run once, on Colab or your laptop).

    python demo/build_assets.py --data /content/arxiv.json --n 20000 --out demo_assets

Creates in --out:  corpus.csv.gz, embeddings.npy (float16), retrievers.py, rag_answers.jsonl, rag_summary.csv
The corpus is the SAME 20,000 papers, in the same order, that the evaluation used.
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_arxiv  # noqa: E402


def check_alignment(dense, df, sample=25, seed=0):
    """Searching with a paper's own title must find that paper: proves embeddings and corpus rows line up."""
    idx = np.random.default_rng(seed).choice(len(df), size=min(sample, len(df)), replace=False)
    hits = sum(any(i == j for j, _ in dense.search(df["title"].iloc[i], 5)) for i in idx)
    return hits / len(idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--out", default="demo_assets")
    p.add_argument("--rag-dir", default="results/rag")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from src.retrievers import Dense
    df = load_arxiv(a.data, max_docs=a.n)
    df[["id", "title", "abstract"]].to_csv(f"{a.out}/corpus.csv.gz", index=False)

    texts = (df["title"] + ". " + df["abstract"]).tolist()
    dense = Dense(texts, cache=f"{a.out}/_emb_float32.npy")
    rate = check_alignment(dense, df)
    print(f"alignment check: {rate:.0%} of sampled papers found by their own title (should be ~100%)")
    assert rate >= 0.9, "embeddings do not line up with the corpus rows"
    np.save(f"{a.out}/embeddings.npy", dense.emb.astype(np.float16))
    os.remove(f"{a.out}/_emb_float32.npy")

    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "src", "retrievers.py"), f"{a.out}/retrievers.py")
    for src, dst in (("answers.jsonl", "rag_answers.jsonl"), ("summary.csv", "rag_summary.csv")):
        path = os.path.join(a.rag_dir, src)
        if os.path.exists(path):
            shutil.copy(path, f"{a.out}/{dst}")
        else:
            print("warning: missing", path)
    for f in sorted(os.listdir(a.out)):
        print(f"{f}: {os.path.getsize(os.path.join(a.out, f)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
