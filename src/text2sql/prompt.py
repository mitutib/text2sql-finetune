"""What the model is shown, and how its reply is turned back into one SQL statement."""
from __future__ import annotations

import re

SYSTEM = (
    "You write SQLite queries. Given a database schema and a question, "
    "answer with one SQL query and nothing else."
)


def build_messages(schema: str, question: str, answer: str | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def with_feedback(messages: list[dict], query: str, error: str, hint: str | None = None) -> list[dict]:
    """Continue the conversation with the query that failed and the error the database gave."""
    note = f"Running that query failed with: {error}\n" + (f"{hint}\n" if hint else "")
    return messages + [
        {"role": "assistant", "content": query},
        {"role": "user", "content": note + "Write a corrected query."},
    ]


def _first_statement(sql: str) -> str:
    quote = None
    for i, ch in enumerate(sql):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == ";":
            return sql[:i]
    return sql


def extract_sql(reply: str) -> str:
    """Pull one statement out of a reply that may wrap it in a code fence or in prose."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    text = fenced.group(1) if fenced else reply
    start = re.search(r"\b(select|with)\b", text, re.IGNORECASE)
    if start:
        text = text[start.start() :]
    return " ".join(_first_statement(text).split())
