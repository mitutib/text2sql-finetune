"""Serve the model over HTTP: a question and a database in, a SQL query and its rows out.

Usage: python -m text2sql.serve --model outputs/merged-rows --quantize 4bit --databases data/spider/test_database
"""
from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from text2sql.data import schema_text
from text2sql.execution import run_query
from text2sql.hints import column_hint
from text2sql.prompt import build_messages, extract_sql, with_feedback

Generate = Callable[[list[list[dict]]], list[str]]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    database: str = Field(pattern=r"^[A-Za-z0-9_]+$")


class Answer(BaseModel):
    sql: str
    rows: list[list] | None
    error: str | None
    attempts: int
    seconds: float


def create_app(
    load_generate: Callable[[], Generate],
    databases: Path,
    sample_rows: int = 3,
    retries: int = 1,
    max_rows: int = 50,
) -> FastAPI:
    state: dict = {}
    schemas: dict[str, str] = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["generate"] = load_generate()
        yield
        state.clear()

    app = FastAPI(title="text2sql", lifespan=lifespan)

    def database_file(name: str) -> Path:
        path = databases / name / f"{name}.sqlite"
        if not path.is_file():
            raise HTTPException(404, f"no database named {name}")
        return path

    @app.get("/health")
    def health() -> dict:
        return {"ready": "generate" in state}

    @app.get("/databases")
    def list_databases() -> list[str]:
        return sorted(p.parent.name for p in databases.glob("*/*.sqlite") if p.stem == p.parent.name)

    @app.post("/sql")
    def sql(q: Question) -> Answer:
        started = time.monotonic()
        path = database_file(q.database)
        if q.database not in schemas:
            schemas[q.database] = schema_text(path, sample_rows)
        messages = build_messages(schemas[q.database], q.question)
        for attempt in range(1, retries + 2):
            # one request at a time on the model; the database work runs outside the lock
            with lock:
                reply = state["generate"]([messages])[0]
            query = extract_sql(reply)
            result = run_query(path, query, timeout=10)
            if result.error is None or attempt > retries:
                break
            messages = with_feedback(messages, query, result.error, column_hint(path, result.error))
        rows = [list(r) for r in result.rows[:max_rows]] if result.rows is not None else None
        return Answer(
            sql=query, rows=rows, error=result.error, attempts=attempt, seconds=round(time.monotonic() - started, 3)
        )

    return app


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--quantize", default="none", choices=("none", "8bit", "4bit"))
    p.add_argument("--databases", type=Path, required=True)
    p.add_argument("--sample-rows", type=int, default=3)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    def load_generate() -> Generate:
        from text2sql.model import load, make_generate

        model, tokenizer = load(args.model, quantize=args.quantize)
        return make_generate(model, tokenizer)

    app = create_app(load_generate, args.databases, args.sample_rows, args.retries)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
