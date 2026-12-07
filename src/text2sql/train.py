"""Fine-tune a causal language model with LoRA, with the training loop written out in PyTorch.

Usage: python -m text2sql.train --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out outputs/lora-1.5b
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

IGNORE = -100  # label value that the loss skips


def mask_prompt(prompt_ids: list[int], answer_ids: list[int]) -> tuple[list[int], list[int]]:
    """Join prompt and answer; the loss is computed on the answer only."""
    return prompt_ids + answer_ids, [IGNORE] * len(prompt_ids) + answer_ids


def pad_batch(items: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    width = max(len(ids) for ids, _ in items)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in items:
        gap = width - len(ids)
        batch["input_ids"].append(ids + [pad_id] * gap)
        batch["attention_mask"].append([1] * len(ids) + [0] * gap)
        batch["labels"].append(labels + [IGNORE] * gap)
    return batch


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    """Linear warm-up to the peak, then a cosine decay to zero at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup + 1) / max(1, total - warmup)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def batches(n: int, batch_size: int, seed: int) -> list[list[int]]:
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return [order[i : i + batch_size] for i in range(0, n, batch_size)]


def token_budget_batches(lengths: list[int], max_tokens: int, seed: int) -> list[list[int]]:
    """Group examples of similar length so that no padded batch holds more than `max_tokens` tokens.

    Memory during training grows with batch size times the longest example in the batch. A fixed batch
    size has to be small enough for the longest examples, which wastes the GPU on all the short ones.
    """
    rnd = random.Random(seed)
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], rnd.random()))
    result: list[list[int]] = []
    current: list[int] = []
    for i in order:
        # the list is sorted, so the example being added is the longest one in the batch
        if current and (len(current) + 1) * lengths[i] > max_tokens:
            result.append(current)
            current = []
        current.append(i)
    if current:
        result.append(current)
    rnd.shuffle(result)
    return result


def answer_loss(model, batch):
    """Cross-entropy on the answer tokens only, and how many of them there are.

    The vocabulary projection is the expensive part: one score per vocabulary entry for every position.
    Running it only where a label exists gives the same loss without building that tensor for the prompt.
    """
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, base.base_model_prefix)
    hidden = backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    targets = batch["labels"][:, 1:]
    wanted = targets != IGNORE
    logits = base.get_output_embeddings()(hidden[:, :-1][wanted])
    return torch.nn.functional.cross_entropy(logits.float(), targets[wanted]), int(wanted.sum())


def train_loop(
    model,
    train_items: list[tuple[list[int], list[int]]],
    val_items: list[tuple[list[int], list[int]]],
    pad_id: int,
    epochs: int,
    batch_size: int,
    peak_lr: float,
    warmup: int,
    eval_every: int,
    on_best=None,
    max_tokens: int | None = None,
) -> list[dict]:
    import torch

    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=peak_lr, weight_decay=0.0)
    train_lengths = [len(ids) for ids, _ in train_items]
    val_lengths = [len(ids) for ids, _ in val_items]

    def epoch_batches(lengths: list[int], seed: int) -> list[list[int]]:
        if max_tokens is None:
            return batches(len(lengths), batch_size, seed)
        return token_budget_batches(lengths, max_tokens, seed)

    total = sum(len(epoch_batches(train_lengths, epoch)) for epoch in range(epochs))

    def to_tensors(items):
        return {k: torch.tensor(v, device=device) for k, v in pad_batch(items, pad_id).items()}

    @torch.no_grad()
    def validation_loss() -> float:
        model.eval()
        loss_sum, token_count = 0.0, 0
        for indices in epoch_batches(val_lengths, seed=0):
            batch = to_tensors([val_items[i] for i in indices])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, tokens = answer_loss(model, batch)
            loss_sum += loss.item() * tokens
            token_count += tokens
        model.train()
        return loss_sum / max(1, token_count)

    log, best, step = [], float("inf"), 0
    model.train()
    for epoch in range(epochs):
        for indices in epoch_batches(train_lengths, epoch):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total, warmup, peak_lr)
            batch = to_tensors([train_items[i] for i in indices])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, _ = answer_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            row = {"step": step, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": loss.item()}
            if step % eval_every == 0 or step == total:
                row["val_loss"] = validation_loss()
                if row["val_loss"] < best:
                    best = row["val_loss"]
                    if on_best:
                        on_best(model)
                print(f"step {step}/{total}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}", flush=True)
            log.append(row)
    return log


def encode(
    tokenizer, examples, root: Path, max_length: int, sample_rows: int = 0
) -> list[tuple[list[int], list[int]]]:
    from text2sql.data import database_path, schema_text
    from text2sql.prompt import build_messages

    schemas: dict[str, str] = {}
    items = []
    for e in examples:
        if e.db_id not in schemas:
            schemas[e.db_id] = schema_text(database_path(root, e.db_id), sample_rows)
        messages = build_messages(schemas[e.db_id], e.question)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(e.query, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        if len(prompt_ids) + len(answer_ids) <= max_length:
            items.append(mask_prompt(prompt_ids, answer_ids))
    return items


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/spider"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192, help="padded tokens per batch")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--sample-rows", type=int, default=0, help="show the first N rows of each table in the prompt")
    p.add_argument("--limit", type=int, help="train on the first N examples only")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from text2sql.data import drop_broken_references, load_split, split_by_database

    torch.manual_seed(args.seed)
    examples = load_split(args.data, "train_spider") + load_split(args.data, "train_others")
    examples, dropped = drop_broken_references(args.data, examples, "train")
    train, val = split_by_database(examples, held_out_fraction=0.1, seed=args.seed)
    train = train[: args.limit]
    val = val[: args.limit // 4] if args.limit else val

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_items = encode(tokenizer, train, args.data, args.max_length, args.sample_rows)
    val_items = encode(tokenizer, val, args.data, args.max_length, args.sample_rows)
    print(
        f"train {len(train_items)} of {len(train)}, validation {len(val_items)} of {len(val)}, "
        f"broken references dropped {len(dropped)}"
    )

    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if cuda else torch.float32)
    model.to("cuda" if cuda else "cpu")
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable:,} of {sum(p.numel() for p in model.parameters()):,}")

    args.out.mkdir(parents=True, exist_ok=True)
    lengths = [len(ids) for ids, _ in train_items]
    steps = sum(len(token_budget_batches(lengths, args.max_tokens, epoch)) for epoch in range(args.epochs))
    print(f"{steps} steps of at most {args.max_tokens} padded tokens")
    started = time.monotonic()
    log = train_loop(
        model,
        train_items,
        val_items,
        pad_id=tokenizer.pad_token_id,
        epochs=args.epochs,
        batch_size=0,
        max_tokens=args.max_tokens,
        peak_lr=args.lr,
        warmup=max(1, steps // 20),
        eval_every=args.eval_every,
        on_best=lambda m: m.save_pretrained(args.out),
    )
    (args.out / "train_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in log))
    summary = {
        "model": args.model,
        "rank": args.rank,
        "lr": args.lr,
        "epochs": args.epochs,
        "sample_rows": args.sample_rows,
        "max_tokens": args.max_tokens,
        "steps": steps,
        "train_examples": len(train_items),
        "validation_examples": len(val_items),
        "trainable_parameters": trainable,
        "best_val_loss": min(row["val_loss"] for row in log if "val_loss" in row),
        "seconds": round(time.monotonic() - started, 1),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
