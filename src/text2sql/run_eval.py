"""Evaluate a model on a Spider split.

Usage: python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split dev --out outputs/base-dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from text2sql.data import load_split
from text2sql.evaluate import evaluate, summarise, write_results
from text2sql.model import QUANTIZE, load, make_generate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", help="LoRA adapter to put on top of the model")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--data", type=Path, default=Path("data/spider"))
    p.add_argument("--limit", type=int, help="score only the first N examples")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--retries", type=int, default=0, help="retry a query that fails, showing the error")
    p.add_argument("--hints", action="store_true", help="add to the error the tables that hold the missing column")
    p.add_argument("--sample-rows", type=int, default=0, help="show the first N rows of each table in the prompt")
    p.add_argument("--quantize", default="none", choices=QUANTIZE, help="load the weights in 8 or 4 bits (GPU only)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    examples = load_split(args.data, args.split)[: args.limit]
    model, tokenizer = load(args.model, args.adapter, args.quantize)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    generate = make_generate(model, tokenizer)
    results = evaluate(
        examples,
        args.data,
        args.split,
        generate,
        args.batch_size,
        retries=args.retries,
        hints=args.hints,
        sample_rows=args.sample_rows,
    )
    summary = summarise(results) | {
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "retries": args.retries,
        "hints": args.hints,
        "sample_rows": args.sample_rows,
        "quantize": args.quantize,
        "model_gb": round(model.get_memory_footprint() / 1e9, 2),
        "seconds": round(time.monotonic() - started, 1),
    }
    if torch.cuda.is_available():
        summary["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    write_results(results, args.out)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
