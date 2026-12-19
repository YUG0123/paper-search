"""Measure the live demo's latency (median and 95th percentile per retrieval method).

    python demo/measure_latency.py --space Yug-k/paper-search --queries data/queries_paraphrase_n20000.jsonl \
        --num 30 --hardware "CPU basic"

Server time is the number the app itself reports. Client time also includes the network round trip, GPU allocation
and queueing, so on a ZeroGPU Space the CLIENT numbers are the ones a visitor actually experiences.
Each method gets one unmeasured warm-up call. If a method fails 3 times in a row (for example the GPU quota is used up),
it stops and says so. Use --token (or the HF_TOKEN environment variable) to run under your own account's quota.
"""
import argparse
import json
import os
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


def measure_mode(call, queries, sleep=0.0, max_consecutive_failures=3):
    """call(query) -> the app's timing markdown. Returns (server_ms, client_ms, failures, last_error)."""
    server, wall, failures, consecutive, last_error = [], [], 0, 0, ""
    for q in queries:
        t = time.perf_counter()
        try:
            timing = call(q)
        except Exception as e:  # network error, GPU quota exhausted, app error...
            failures += 1
            consecutive += 1
            last_error = str(e)[:200]
            if consecutive >= max_consecutive_failures:
                break
            continue
        consecutive = 0
        wall.append((time.perf_counter() - t) * 1000)
        server.append(parse_server_ms(timing))
        if sleep:
            time.sleep(sleep)
    return server, wall, failures, last_error


def make_client(space, token):
    from gradio_client import Client
    if not token:
        return Client(space, verbose=False)
    try:
        return Client(space, token=token, verbose=False)
    except TypeError:  # older gradio_client versions call it hf_token
        return Client(space, hf_token=token, verbose=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space", required=True, help="Space id like user/name, or a URL")
    p.add_argument("--queries", required=True, help="a .jsonl file with a 'query' field per line")
    p.add_argument("--num", type=int, default=30)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--hardware", default="unspecified", help="label stored with the results, e.g. 'CPU basic' or 'ZeroGPU'")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token (default: HF_TOKEN env var)")
    p.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between calls")
    p.add_argument("--api-name", default="/do_search")
    p.add_argument("--out", default="results/demo_latency.csv")
    a = p.parse_args()

    queries = [json.loads(l)["query"] for l in open(a.queries, encoding="utf-8") if l.strip()][:a.num]
    client = make_client(a.space, a.token)
    rows = []
    for mode in MODES:
        try:
            client.predict(queries[0], mode, a.k, api_name=a.api_name)  # warm-up, not measured
        except Exception as e:
            print(f"warm-up failed for {mode}: {str(e)[:150]}")
        call = lambda q, m=mode: client.predict(q, m, a.k, api_name=a.api_name)[1]
        server, wall, failures, last_error = measure_mode(call, queries, a.sleep)
        s, c = summarize(server), summarize(wall)
        rows.append({"hardware": a.hardware, "method": mode, "n": c["n"], "failures": failures,
                     "server_p50_ms": round(s["p50"]) if s["n"] else None, "server_p95_ms": round(s["p95"]) if s["n"] else None,
                     "client_p50_ms": round(c["p50"]) if c["n"] else None, "client_p95_ms": round(c["p95"]) if c["n"] else None})
        print(rows[-1])
        if failures:
            print(f"  {failures} failed calls for {mode}. Last error: {last_error}")
    import pandas as pd
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("\n" + pd.DataFrame(rows).to_string(index=False) + f"\n\nsaved to {a.out}")


if __name__ == "__main__":
    main()
