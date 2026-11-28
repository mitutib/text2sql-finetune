"""Sort the predictions of an evaluation run by the way they went wrong.

Usage: python -m text2sql.analyse outputs/lora-1.5b-dev.jsonl [--data data/spider] [--split dev]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

from text2sql.data import database_path
from text2sql.evaluate import read_results
from text2sql.execution import run_query, same_rows

KINDS = [
    "correct",
    "did not run",
    "column order",
    "row order",
    "duplicates",
    "extra columns",
    "missing columns",
    "row count",
    "values",
]


def _project(rows: list[tuple], columns: tuple[int, ...]) -> list[tuple]:
    return [tuple(row[c] for c in columns) for row in rows]


def _is_projection(wide: list[tuple], narrow: list[tuple]) -> bool:
    """True if some choice of columns from `wide` gives exactly the rows of `narrow`."""
    if not wide or not narrow or len(wide[0]) <= len(narrow[0]) or len(wide[0]) > 8:
        return False
    return any(
        same_rows(_project(wide, columns), narrow, ordered=False)
        for chosen in combinations(range(len(wide[0])), len(narrow[0]))
        for columns in permutations(chosen)
    )


def classify(db_path: Path, predicted: str, gold: str) -> str:
    reference = run_query(db_path, gold, timeout=30).rows
    result = run_query(db_path, predicted, timeout=30)
    if result.error:
        return "did not run"
    rows = result.rows
    ordered = re.search(r"\border\s+by\b", gold, re.IGNORECASE) is not None
    if same_rows(rows, reference, ordered):
        return "correct"
    if ordered and same_rows(rows, reference, ordered=False):
        return "row order"
    width = len(rows[0]) if rows else 0
    if rows and reference and width == len(reference[0]) and 1 < width <= 6:
        if any(same_rows(_project(rows, p), reference, ordered=False) for p in permutations(range(width))):
            return "column order"
    if set(map(repr, rows)) == set(map(repr, reference)):
        return "duplicates"
    if _is_projection(rows, reference):
        return "extra columns"
    if _is_projection(reference, rows):
        return "missing columns"
    if len(rows) != len(reference):
        return "row count"
    return "values"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/spider"))
    p.add_argument("--split", default="dev")
    args = p.parse_args()

    results = read_results(args.results)
    kinds = Counter(classify(database_path(args.data, r.db_id, args.split), r.predicted, r.gold) for r in results)
    for kind in KINDS:
        print(f"{kind:<16}{kinds[kind]:>5}{kinds[kind] / len(results):>8.1%}")


if __name__ == "__main__":
    main()
