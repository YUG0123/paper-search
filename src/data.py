import json
import pandas as pd

CATS = ("cs.CL", "cs.LG", "cs.IR", "cs.CV", "cs.AI")


def load_arxiv(path, max_docs=100_000, since_year=2015, seed=0):
    """Load ML papers from the arXiv metadata dump.

    We read ALL matching papers first and then sample randomly, so the corpus covers
    every year. (Stopping at the first N papers would only give the oldest years.)
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not any(c in CATS for c in d["categories"].split()):
                continue
            # new-style ids look like "1706.03762" (YYMM.number)
            if "." not in d["id"] or not d["id"][:2].isdigit():
                continue
            if 2000 + int(d["id"][:2]) < since_year or not d.get("abstract"):
                continue
            rows.append({
                "id": d["id"],
                "title": " ".join(d["title"].split()),
                "abstract": " ".join(d["abstract"].split()),
                "categories": d["categories"],
            })
    df = pd.DataFrame(rows).drop_duplicates("title").reset_index(drop=True)
    if max_docs and len(df) > max_docs:
        df = df.sample(max_docs, random_state=seed).reset_index(drop=True)
    df["text"] = df["title"] + ". " + df["abstract"]
    return df
