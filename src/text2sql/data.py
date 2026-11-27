"""Spider examples, the databases they run on, and splits that never share a database."""
from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    db_id: str
    question: str
    query: str


def load_split(root: Path, name: str) -> list[Example]:
    rows = json.loads((Path(root) / f"{name}.json").read_text())
    return [Example(r["db_id"], r["question"], r["query"]) for r in rows]


def database_path(root: Path, db_id: str, split: str = "train") -> Path:
    folder = "test_database" if split == "test" else "database"
    return Path(root) / folder / db_id / f"{db_id}.sqlite"


def schema_text(db_path: Path) -> str:
    """The CREATE TABLE statements of a database, which is what the model is shown."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL ORDER BY name")
        return "\n\n".join(sql.strip() for (sql,) in rows)
    finally:
        con.close()


def split_by_database(
    examples: list[Example], held_out_fraction: float, seed: int
) -> tuple[list[Example], list[Example]]:
    """Hold out whole databases, so the held-out questions are about schemas never trained on."""
    db_ids = sorted({e.db_id for e in examples})
    random.Random(seed).shuffle(db_ids)
    held_out_ids = set(db_ids[: round(len(db_ids) * held_out_fraction)])
    train = [e for e in examples if e.db_id not in held_out_ids]
    held_out = [e for e in examples if e.db_id in held_out_ids]
    return train, held_out


def drop_broken_references(root: Path, examples: list[Example], split: str) -> tuple[list[Example], list[Example]]:
    """Separate out the examples whose reference query does not run; a few in Spider do not."""
    from text2sql.execution import run_query

    kept, dropped = [], []
    for e in examples:
        broken = run_query(database_path(root, e.db_id, split), e.query, timeout=30).error is not None
        (dropped if broken else kept).append(e)
    return kept, dropped


def main() -> None:
    """Print what the dataset looks like and check the things the evaluation relies on."""
    import sys

    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/spider")
    splits = {
        "train": load_split(root, "train_spider") + load_split(root, "train_others"),
        "dev": load_split(root, "dev"),
        "test": load_split(root, "test"),
    }
    for name, examples in splits.items():
        kept, dropped = drop_broken_references(root, examples, name)
        databases = len({e.db_id for e in examples})
        print(f"{name:<6}{len(examples):>6} examples{databases:>5} databases{len(dropped):>4} broken references")
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = {e.db_id for e in splits[a]} & {e.db_id for e in splits[b]}
            print(f"databases shared by {a} and {b}: {len(shared)}")


if __name__ == "__main__":
    main()
