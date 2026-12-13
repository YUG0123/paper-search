"""Fine-tune the embedding model on arXiv papers (title -> abstract) with mined hard negatives.

    python -m train.finetune --data /content/arxiv.json --out models/bge-arxiv

What it does
  1. Picks a TRAINING pool of papers that is kept completely separate from the evaluation corpus:
     every evaluation paper, and every paper any evaluation query was written from, is excluded.
  2. Training pair = (title, abstract of the same paper). The model learns to put a short topical text
     close to the abstract it belongs to - the same job a search query has.
  3. Hard negatives: for each title we pick an abstract that the base model finds similar but that
     belongs to a DIFFERENT paper. Easy negatives teach little; near-misses teach a lot.
  4. Loss: MultipleNegativesRankingLoss (the other papers in the batch are extra negatives), in its 'cached'
     form: the batch of 64 is processed in small chunks, so it fits on a free 15 GB GPU without shrinking the batch.
"""
import argparse
import glob
import inspect
import json

import numpy as np

from src.data import load_arxiv
from src.retrievers import Dense

# the same instruction prefix Dense puts in front of queries, so training matches how the model is used
QUERY_PREFIX = inspect.signature(Dense.__init__).parameters["query_prefix"].default


def collect_eval_ids(eval_df, query_glob="data/*.jsonl"):
    """Every paper that must NOT be used for training: the whole evaluation corpus plus any paper
    an evaluation query was written from."""
    ids = set(eval_df["id"])
    for path in glob.glob(query_glob):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if "doc_id" in rec:
                        ids.add(rec["doc_id"])
    return ids


def assert_no_leakage(train_ids, eval_ids):
    overlap = set(train_ids) & set(eval_ids)
    if overlap:
        raise ValueError(f"{len(overlap)} training papers are also evaluation papers")


def build_training_pairs(pool_df, exclude_ids, max_pairs, seed=1):
    df = pool_df[~pool_df["id"].isin(exclude_ids)]
    if len(df) > max_pairs:
        df = df.sample(max_pairs, random_state=seed)
    df = df.reset_index(drop=True)
    assert_no_leakage(df["id"], exclude_ids)
    return df


def mine_hard_negatives(anchor_emb, doc_emb, rank_lo=10, rank_hi=50, chunk=1024, seed=0):
    """anchor i belongs to doc i. Return, for every anchor, the index of a hard negative: a random doc among
    those ranked rank_lo..rank_hi by similarity. We skip the closest few because those can be near-duplicate
    papers that are actually correct answers (false negatives)."""
    rng = np.random.default_rng(seed)
    n = len(doc_emb)
    hi = min(rank_hi, n - 1)
    lo = min(rank_lo, hi - 1)
    negs = np.empty(n, dtype=int)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sims = anchor_emb[s:e] @ doc_emb.T
        sims[np.arange(e - s), np.arange(s, e)] = -np.inf  # a paper is not its own negative
        top = np.argpartition(-sims, hi - 1, axis=1)[:, :hi]
        order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)  # best-first
        negs[s:e] = top[np.arange(e - s), rng.integers(lo, hi, size=e - s)]
    return negs


def warmup_steps(n_examples, batch_size, epochs, ratio=0.1):
    """10% of training as warmup, as a whole number of steps (works in every library version)."""
    steps_per_epoch = -(-n_examples // batch_size)  # ceiling division
    return max(1, int(steps_per_epoch * epochs * ratio))


def _st_imports():
    """The library moved these classes in newer versions; try the new location first."""
    try:
        from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    except ImportError:
        from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    try:
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:
        from sentence_transformers.training_args import BatchSamplers
    return CachedMultipleNegativesRankingLoss, BatchSamplers


def train(base_model, df, out, epochs=1, batch_size=64, lr=2e-5, mini_batch_size=16):
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    CachedMNRL, BatchSamplers = _st_imports()

    model = SentenceTransformer(base_model)
    anchors = [QUERY_PREFIX + t for t in df["title"]]
    abstracts = df["abstract"].tolist()

    print("Mining hard negatives with the base model...")
    a_emb = model.encode(anchors, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    d_emb = model.encode(abstracts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    negs = mine_hard_negatives(a_emb, d_emb)

    data = Dataset.from_dict({"anchor": anchors, "positive": abstracts,
                              "negative": [abstracts[i] for i in negs]})
    args = SentenceTransformerTrainingArguments(
        output_dir=out + "_checkpoints", num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        learning_rate=lr, warmup_steps=warmup_steps(len(df), batch_size, epochs), fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # no repeated texts in a batch (they would be false negatives)
        logging_steps=25, save_strategy="no", report_to="none")
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                                         loss=CachedMNRL(model, mini_batch_size=mini_batch_size))
    trainer.train()
    model.save(out)
    print("Saved fine-tuned model to", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--eval-n", type=int, default=20000, help="size of the evaluation corpus (same as run_experiments --n)")
    p.add_argument("--pool", type=int, default=60000, help="papers sampled for the training pool")
    p.add_argument("--pairs", type=int, default=20000, help="max training pairs")
    p.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--out", default="models/bge-arxiv")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64, help="training batch (= number of in-batch negatives)")
    p.add_argument("--mini-batch-size", type=int, default=16, help="chunk size that actually sits on the GPU; lower it if you still run out of memory")
    p.add_argument("--lr", type=float, default=2e-5)
    a = p.parse_args()

    eval_df = load_arxiv(a.data, max_docs=a.eval_n, seed=0)        # exactly the corpus run_experiments uses
    exclude = collect_eval_ids(eval_df)
    pool = load_arxiv(a.data, max_docs=a.pool, seed=1)             # a different random sample
    df = build_training_pairs(pool, exclude, a.pairs)
    print(f"{len(df)} training pairs; {len(exclude)} evaluation papers excluded; leakage check passed")
    train(a.base, df, a.out, a.epochs, a.batch_size, a.lr, a.mini_batch_size)


if __name__ == "__main__":
    main()
