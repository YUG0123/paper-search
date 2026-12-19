"""Measure the live demo's latency (median and 95th percentile per retrieval method).

    python demo/measure_latency.py --space Yug-k/paper-search --queries data/queries_paraphrase_n20000.jsonl --num 30

Server time is the number the app itself reports (search only). Client time also includes the network round trip.
Run it when the Space is awake: the first call after a long idle is slow, so every method gets one unmeasured warm-up call.
"""
import argparse
import json
import re
import time

import numpy as np

MODES = ["BM25", "Dense", "Hybrid (BM25 + dense)", "Hybrid + rerank"]


def parse_server_ms(timing_markdown):
    m = re.search(r"\*\*(\d+(?:\.\d+)?) ms total\*\*", timing_markdown or "")
    return float(m.group(1)) if m else None


def summarize(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"n": 0, "p50": float("nan"), "p95": float("nan")}
    return {"n": len(v), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space", required=True, help="Space id like user/name, or a URL")
    p.add_argument("--queries", required=True, help="a .jsonl file with a 'query' field per line")
    p.add_argument("--num", type=int, default=30)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--out", default="results/demo_latency.csv")
    a = p.parse_args()

    from gradio_client import Client
    queries = [json.loads(l)["query"] for l in open(a.queries, encoding="utf-8") if l.strip()][:a.num]
    client = Client(a.space, verbose=False)
    rows = []
    for mode in MODES:
        client.predict(queries[0], mode, a.k, api_name="/do_search")  # warm-up, not measured
        server, wall, failures = [], [], 0
        for q in queries:
            t = time.perf_counter()
            try:
                _, timing = client.predict(q, mode, a.k, api_name="/do_search")
            except Exception as e:
                failures += 1
                print("failed:", str(e)[:100])
                continue
            wall.append((time.perf_counter() - t) * 1000)
            server.append(parse_server_ms(timing))
        s, c = summarize(server), summarize(wall)
        rows.append({"method": mode, "n": s["n"], "failures": failures, "server_p50_ms": round(s["p50"]),
                     "server_p95_ms": round(s["p95"]), "client_p50_ms": round(c["p50"]), "client_p95_ms": round(c["p95"])})
        print(rows[-1])
    import os
    import pandas as pd
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("\n" + pd.DataFrame(rows).to_string(index=False) + f"\n\nsaved to {a.out}")


if __name__ == "__main__":
    main()
