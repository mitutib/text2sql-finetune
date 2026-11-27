"""Score a model on a set of examples by running the queries it writes."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from text2sql.data import Example, database_path, schema_text
from text2sql.execution import execution_match
from text2sql.prompt import build_messages, extract_sql

Generate = Callable[[list[list[dict]]], list[str]]


@dataclass
class Result:
    db_id: str
    question: str
    gold: str
    predicted: str
    match: bool
    error: str | None


def evaluate(examples: list[Example], root: Path, split: str, generate: Generate, batch_size: int = 16) -> list[Result]:
    schemas: dict[str, str] = {}
    results = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        for e in batch:
            if e.db_id not in schemas:
                schemas[e.db_id] = schema_text(database_path(root, e.db_id, split))
        replies = generate([build_messages(schemas[e.db_id], e.question) for e in batch])
        for e, reply in zip(batch, replies, strict=True):
            predicted = extract_sql(reply)
            outcome = execution_match(database_path(root, e.db_id, split), predicted, e.query, timeout=30)
            results.append(Result(e.db_id, e.question, e.query, predicted, outcome.match, outcome.error))
    return results


def summarise(results: list[Result]) -> dict:
    return {
        "examples": len(results),
        "accuracy": sum(r.match for r in results) / len(results) if results else 0.0,
        "wrong_result": sum(not r.match and r.error is None for r in results),
        "did_not_run": sum(r.error is not None for r in results),
    }


def write_results(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in results))


def read_results(path: Path) -> list[Result]:
    return [Result(**json.loads(line)) for line in path.read_text().splitlines()]
