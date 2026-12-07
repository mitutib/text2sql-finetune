"""Fold a LoRA adapter into its base model and save the result as a standalone model.

Usage: python -m text2sql.merge --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b-rows \
  --out outputs/merged-rows
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print(f"saved {args.out}, {merged.get_memory_footprint() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
