"""Statistical comparison and error analysis from results/<set>/per_query.csv.

    python analyze.py --results results/paraphrase

Answers two questions the results table cannot:
  1. Is system B really better than system A, or is it luck with only 200 queries?  (paired bootstrap)
  2. WHICH queries does each system win or lose?                                    (error analysis)
Writes analysis.md next to per_query.csv.
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

PAIRS = [  # (better-hopefully, baseline)
    ("Dense (bge-small)", "BM25"),
    ("Hybrid (RRF)", "BM25"),
    ("Hybrid (RRF)", "Dense (bge-small)"),
    ("Hybrid + rerank", "Hybrid (RRF)"),
    ("Hybrid + rerank", "BM25"),
    ("Dense (fine-tuned)", "Dense (bge-small)"),
    ("Hybrid (RRF, fine-tuned)", "Hybrid (RRF)"),
    ("Hybrid (fine-tuned) + rerank", "Hybrid + rerank"),
]
DISAGREE_PAIRS = [
    ("Dense (bge-small)", "BM25"),
    ("Hybrid (RRF)", "BM25"),
    ("Hybrid (RRF)", "Dense (bge-small)"),
    ("Dense (fine-tuned)", "Dense (bge-small)"),
]


def ndcg10(rank):
    """NDCG@10 when each query has exactly one correct paper: 1/log2(rank+1) if in the top 10, else 0."""
    return 0.0 if pd.isna(rank) or rank > 10 else 1.0 / math.log2(rank + 1)


def mrr10(rank):
    return 0.0 if pd.isna(rank) or rank > 10 else 1.0 / rank


def per_query_scores(df, system, metric=ndcg10):
    return np.array([metric(r) for r in df[f"rank_{system}"]])


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean of (b - a) over queries and its 95% interval, resampling queries with replacement.
    If the interval does not contain 0, the difference is unlikely to be luck."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def disagreements(df, a, b, k=10):
    """Queries where system b has the paper in its top k but a does not (b_only), and the reverse (a_only)."""
    in_a = df[f"rank_{a}"].le(k)  # NaN -> False
    in_b = df[f"rank_{b}"].le(k)
    return df[in_b & ~in_a], df[in_a & ~in_b]


def never_found(df, systems, k=10):
    mask = pd.Series(True, index=df.index)
    for s in systems:
        mask &= ~df[f"rank_{s}"].le(k)
    return df[mask]


def _fmt_rank(r):
    return ">100" if pd.isna(r) else str(int(r))


def build_report(df, max_examples=8):
    systems = [c[len("rank_"):] for c in df.columns if c.startswith("rank_")]
    lines = [f"# Analysis ({len(df)} queries)\n"]

    lines += ["## Is the difference real? (paired bootstrap, 95% interval)\n",
              "| Comparison | Metric | Mean difference | 95% interval | Significant? |", "|---|---|---|---|---|"]
    for better, base in PAIRS:
        if better in systems and base in systems:
            for name, metric in (("NDCG@10", ndcg10), ("MRR@10", mrr10)):
                m, lo, hi = paired_bootstrap(per_query_scores(df, base, metric), per_query_scores(df, better, metric))
                sig = "yes" if lo > 0 or hi < 0 else "no"
                lines.append(f"| {better} vs {base} | {name} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {sig} |")

    lines += ["\n## Where do the systems disagree? (correct paper in top 10)\n"]
    for better, base in DISAGREE_PAIRS:
        if better in systems and base in systems:
            b_only, a_only = disagreements(df, base, better)
            lines.append(f"### {better} vs {base}: {better} wins {len(b_only)} queries, {base} wins {len(a_only)}\n")
            for title, sub in ((f"Only {better} finds it", b_only), (f"Only {base} finds it", a_only)):
                lines.append(f"**{title}:**\n")
                for _, r in sub.head(max_examples).iterrows():
                    lines.append(f"- \"{r['query']}\" (rank {base}: {_fmt_rank(r[f'rank_{base}'])}, "
                                 f"rank {better}: {_fmt_rank(r[f'rank_{better}'])})")
                lines.append("")

    nf = never_found(df, systems)
    lines += [f"## Queries NO system finds in the top 10: {len(nf)}\n",
              "Read these. They are usually vague queries (many papers fit) or label noise, not model failures.\n"]
    for _, r in nf.head(15).iterrows():
        lines.append(f"- \"{r['query']}\"")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/paraphrase")
    a = p.parse_args()
    df = pd.read_csv(os.path.join(a.results, "per_query.csv"))
    report = build_report(df)
    out = os.path.join(a.results, "analysis.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
