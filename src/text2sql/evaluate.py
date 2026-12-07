"""Score a model on a set of examples by running the queries it writes."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from text2sql.data import Example, database_path, schema_text
from text2sql.execution import execution_match, run_query
from text2sql.hints import column_hint
from text2sql.prompt import build_messages, extract_sql, with_feedback

Generate = Callable[[list[list[dict]]], list[str]]


@dataclass
class Result:
    db_id: str
    question: str
    gold: str
    predicted: str
    match: bool
    error: str | None
    attempts: int = 1


def evaluate(
    examples: list[Example],
    root: Path,
    split: str,
    generate: Generate,
    batch_size: int = 16,
    retries: int = 0,
    hints: bool = False,
    sample_rows: int = 0,
) -> list[Result]:
    """Score each example; a query that does not run may be retried with the database error, never the answer."""
    schemas: dict[str, str] = {}
    results = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        paths = [database_path(root, e.db_id, split) for e in batch]
        for e, path in zip(batch, paths, strict=True):
            if e.db_id not in schemas:
                schemas[e.db_id] = schema_text(path, sample_rows)
        conversations = [build_messages(schemas[e.db_id], e.question) for e in batch]
        predicted = [""] * len(batch)
        attempts = [0] * len(batch)
        todo = list(range(len(batch)))
        for attempt in range(retries + 1):
            replies = generate([conversations[i] for i in todo])
            failed = []
            for i, reply in zip(todo, replies, strict=True):
                predicted[i] = extract_sql(reply)
                attempts[i] = attempt + 1
                if attempt < retries:
                    error = run_query(paths[i], predicted[i], timeout=30).error
                    if error:
                        hint = column_hint(paths[i], error) if hints else None
                        conversations[i] = with_feedback(conversations[i], predicted[i], error, hint)
                        failed.append(i)
            todo = failed
            if not todo:
                break
        for e, path, sql, n in zip(batch, paths, predicted, attempts, strict=True):
            outcome = execution_match(path, sql, e.query, timeout=30)
            results.append(Result(e.db_id, e.question, e.query, sql, outcome.match, outcome.error, n))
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
