import numpy as np
import pandas as pd
import pytest
from train.finetune import (QUERY_PREFIX, warmup_steps, assert_no_leakage, build_training_pairs, collect_eval_ids,
                            mine_hard_negatives)
from run_experiments import model_tag


def test_prefix_matches_dense_default():
    assert QUERY_PREFIX.startswith("Represent this sentence")


def make_pool(n=100):
    return pd.DataFrame({"id": [f"id{i}" for i in range(n)], "title": [f"t{i}" for i in range(n)],
                         "abstract": [f"a{i}" for i in range(n)]})


def test_training_pairs_exclude_eval_papers():
    pool = make_pool()
    exclude = {f"id{i}" for i in range(0, 100, 2)}
    df = build_training_pairs(pool, exclude, max_pairs=30)
    assert len(df) == 30 and not set(df["id"]) & exclude


def test_leakage_guard_raises():
    with pytest.raises(ValueError):
        assert_no_leakage(["a", "b"], {"b", "c"})


def test_collect_eval_ids_reads_query_targets(tmp_path):
    q = tmp_path / "queries_x.jsonl"
    q.write_text('{"qid":"q1","query":"x","doc_id":"id77","style":"keyword"}\n')
    ids = collect_eval_ids(make_pool(5), query_glob=str(tmp_path / "*.jsonl"))
    assert "id77" in ids and "id0" in ids


def test_hard_negatives_are_valid():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(300, 16)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    anchors = emb + 0.05 * rng.normal(size=emb.shape)
    negs = mine_hard_negatives(anchors, emb, rank_lo=5, rank_hi=20, chunk=100)
    assert len(negs) == 300
    assert (negs != np.arange(300)).all()                      # never the paper itself
    # each negative is genuinely close (within the 20 nearest), not a random doc
    sims = anchors @ emb.T
    ranks = (sims > sims[np.arange(300), negs][:, None]).sum(axis=1)
    assert ranks.max() <= 20 and ranks.min() >= 4


def test_model_tag_changes_when_model_is_retrained(tmp_path):
    import os, time
    m = tmp_path / "bge-arxiv"; m.mkdir()
    (m / "model.safetensors").write_text("v1")
    t1 = model_tag(str(m))
    os.utime(m / "model.safetensors", (time.time() + 100, time.time() + 100))
    assert model_tag(str(m)) != t1
    assert model_tag("BAAI/bge-small-en-v1.5") == "bge-small-en-v1.5"


def test_warmup_steps():
    assert warmup_steps(20000, 64, 1) == 31       # 313 steps -> 10%
    assert warmup_steps(10, 64, 1) == 1           # never zero
    assert warmup_steps(20000, 64, 2) == 62
