"""A hint drawn from the schema alone, to go with a database error when the model retries."""
from __future__ import annotations

import difflib
import re
import sqlite3
from pathlib import Path


def _columns(db_path: Path) -> dict[str, list[str]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {t: [row[1] for row in con.execute(f'PRAGMA table_info("{t}")')] for t in tables}
    finally:
        con.close()


def column_hint(db_path: Path, error: str) -> str | None:
    found = re.match(r"no such column: (?:\w+\.)?(\w+)$", error)
    if not found:
        return None
    wanted = found.group(1)
    columns = _columns(db_path)
    owners = [t for t, cols in columns.items() if wanted.lower() in (c.lower() for c in cols)]
    if owners:
        return f"Column {wanted} is in: {', '.join(owners)}."
    by_lower = {c.lower(): (c, t) for t, cols in columns.items() for c in cols}
    close = difflib.get_close_matches(wanted.lower(), by_lower, n=3, cutoff=0.7)
    if not close:
        return None
    similar = ", ".join(f"{by_lower[c][0]} ({by_lower[c][1]})" for c in close)
    return f"There is no column {wanted}. Similar columns: {similar}."
