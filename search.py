"""Try the search systems side by side.

    python search.py --data D:\\arxiv-metadata-oai-snapshot.json --n 20000
Type a query and see BM25, Dense, Hybrid (RRF) and Hybrid + rerank results next to each other.
"""
import argparse
import time
from src.data import load_arxiv
from src.retrievers import BM25, Dense, Reranker, rrf

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="path to arxiv-metadata-oai-snapshot.json")
p.add_argument("--n", type=int, default=20000, help="number of papers (use 20000 on a laptop)")
p.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
p.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder")
args = p.parse_args()

df = load_arxiv(args.data, max_docs=args.n)
texts = df["text"].tolist()
print(f"{len(df)} papers loaded. Building indexes (the dense step is slow the first time)...")
bm25 = BM25(texts)
dense = Dense(texts, cache=f"data/emb_bge-small_n{args.n}.npy", device=args.device)
reranker = None if args.no_rerank else Reranker(texts, device=args.device)


def show(name, results, k=5):
    print(f"\n--- {name} ---")
    for rank, (i, _) in enumerate(results[:k], start=1):
        print(f"{rank}. {df.title[i]}  [{df.id[i]}]")


while True:
    q = input("\nQuery (empty to quit): ").strip()
    if not q:
        break
    t = time.time()
    b, d = bm25.search(q, 100), dense.search(q, 100)
    h = rrf([b, d])
    show("BM25", b)
    show("Dense", d)
    show("Hybrid (RRF)", h)
    if reranker:
        show("Hybrid + rerank", reranker.rerank(q, h[:50], k=5))
    print(f"\n({time.time() - t:.1f}s)")
