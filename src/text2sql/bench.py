"""Send dev questions to a running server and measure latency, throughput, accuracy and cost.

Usage: python -m text2sql.bench --url http://127.0.0.1:8000 --limit 200 --concurrency 1 --gpu-dollars-per-hour 0.60
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from text2sql.data import database_path, load_split
from text2sql.execution import execution_match


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def cost_per_thousand(dollars_per_hour: float, per_second: float) -> float:
    return dollars_per_hour / (per_second * 3600) * 1000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--data", type=Path, default=Path("data/spider"))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--gpu-dollars-per-hour", type=float, required=True)
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    examples = load_split(args.data, "dev")[: args.limit]
    client = httpx.Client(base_url=args.url, timeout=120)

    def ask(e):
        start = time.monotonic()
        answer = client.post("/sql", json={"question": e.question, "database": e.db_id}).json()
        latency = time.monotonic() - start
        match = execution_match(database_path(args.data, e.db_id, "dev"), answer["sql"], e.query, timeout=30).match
        return latency, match

    started = time.monotonic()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(ask, examples))
    wall = time.monotonic() - started
    latencies = [r[0] for r in results]
    per_second = len(results) / wall
    summary = {
        "label": args.label,
        "requests": len(results),
        "concurrency": args.concurrency,
        "accuracy": round(sum(r[1] for r in results) / len(results), 4),
        "latency_p50": round(statistics.median(latencies), 3),
        "latency_p95": round(percentile(latencies, 95), 3),
        "per_second": round(per_second, 2),
        "dollars_per_1000": round(cost_per_thousand(args.gpu_dollars_per_hour, per_second), 4),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
