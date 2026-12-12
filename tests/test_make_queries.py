import json
import pandas as pd
from src.make_queries import generate_queries, load_queries, copies_title


class Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"text": text})()]


class StubClient:
    """Pretends to be the Anthropic client."""
    def __init__(self, texts):
        self.texts, self.calls = texts, 0
        self.messages = self

    def create(self, **kwargs):
        t = self.texts[self.calls % len(self.texts)]
        self.calls += 1
        return Resp(t)


def make_df(n=20):
    return pd.DataFrame({"id": [f"2001.{i:05d}" for i in range(n)],
                         "title": ["Neural retrieval for scientific papers"] * n,
                         "abstract": ["abstract text"] * n})


def test_generates_and_loads(tmp_path):
    out = str(tmp_path / "q.jsonl")
    df = make_df()
    generate_queries(df, 5, StubClient(["how to train big models"]), "m", out)
    queries, qrels, meta = load_queries(out, corpus_ids=df["id"])
    assert len(queries) == 5
    assert all(list(v.values()) == [2] for v in qrels.values())
    assert set(meta.values()) == {"keyword", "question", "description"}


def test_resumes_without_duplicates(tmp_path):
    out = str(tmp_path / "q.jsonl")
    df = make_df()
    generate_queries(df, 3, StubClient(["a query"]), "m", out)
    generate_queries(df, 5, StubClient(["another query"]), "m", out)
    lines = [json.loads(l) for l in open(out)]
    assert len(lines) == 5
    assert len({r["doc_id"] for r in lines}) == 5


def test_title_copies_are_skipped(tmp_path):
    out = str(tmp_path / "q.jsonl")
    df = make_df()
    # every other answer copies the title word-for-word
    client = StubClient(["Neural retrieval for scientific papers", "completely different wording here"])
    generate_queries(df, 4, client, "m", out)
    for line in open(out):
        assert json.loads(line)["query"] == "completely different wording here"


def test_copies_title_helper():
    assert copies_title("attention is all you need", "Attention Is All You Need")
    assert not copies_title("self attention for translation", "Attention Is All You Need")


def test_load_drops_papers_not_in_corpus(tmp_path):
    out = str(tmp_path / "q.jsonl")
    df = make_df()
    generate_queries(df, 5, StubClient(["some query"]), "m", out)
    queries, _, _ = load_queries(out, corpus_ids=df["id"][:2])
    assert len(queries) <= 2
