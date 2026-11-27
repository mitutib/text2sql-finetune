"""Execution accuracy: a predicted query is right if it returns what the reference query returns."""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class QueryResult:
    rows: list[tuple] | None
    error: str | None = None


@dataclass
class Outcome:
    match: bool
    error: str | None = None


def run_query(db_path: Path | str, sql: str, timeout: float = 5.0) -> QueryResult:
    # opened read-only: a generated query must never be able to change the database it is judged on
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    # some Spider databases hold bytes that are not valid UTF-8
    con.text_factory = lambda value: value.decode(errors="replace")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    try:
        return QueryResult(con.execute(sql).fetchall())
    except sqlite3.OperationalError as error:
        message = "timed out" if "interrupted" in str(error) else str(error)
        return QueryResult(None, message)
    except sqlite3.Error as error:
        return QueryResult(None, str(error))
    finally:
        con.close()


def _normalise(row: tuple) -> tuple:
    return tuple(round(v, 6) if isinstance(v, float) else v for v in row)


def same_rows(predicted: list[tuple], gold: list[tuple], ordered: bool) -> bool:
    a, b = [_normalise(r) for r in predicted], [_normalise(r) for r in gold]
    if ordered:
        return a == b
    return Counter(map(repr, a)) == Counter(map(repr, b))


def execution_match(db_path: Path | str, predicted: str, gold: str, timeout: float = 5.0) -> Outcome:
    reference = run_query(db_path, gold, timeout)
    if reference.error:
        raise ValueError(f"reference query failed: {reference.error}")
    result = run_query(db_path, predicted, timeout)
    if result.error:
        return Outcome(False, result.error)
    # row order only matters when the reference asks for one
    ordered = re.search(r"\border\s+by\b", gold, re.IGNORECASE) is not None
    return Outcome(same_rows(result.rows, reference.rows, ordered))


def accuracy(outcomes: list[Outcome]) -> float:
    return sum(o.match for o in outcomes) / len(outcomes) if outcomes else 0.0
