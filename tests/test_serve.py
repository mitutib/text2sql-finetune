import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from text2sql.serve import create_app, remote_generate  # noqa: E402


@pytest.fixture
def databases(tmp_path):
    folder = tmp_path / "shop"
    folder.mkdir()
    con = sqlite3.connect(folder / "shop.sqlite")
    con.executescript(
        "CREATE TABLE customer (id INTEGER, name TEXT); INSERT INTO customer VALUES (1, 'Ana'), (2, 'Dan');"
    )
    con.commit()
    con.close()
    return tmp_path


def client_for(databases, replies):
    prompts = []

    def generate(batch):
        prompts.extend(batch)
        return [replies.pop(0) for _ in batch]

    return TestClient(create_app(lambda: generate, databases)), prompts


def test_a_question_gets_a_query_and_its_rows(databases):
    client, prompts = client_for(databases, ["SELECT name FROM customer ORDER BY id"])
    with client:
        answer = client.post("/sql", json={"question": "Who are the customers?", "database": "shop"}).json()
    assert answer["sql"] == "SELECT name FROM customer ORDER BY id"
    assert answer["rows"] == [["Ana"], ["Dan"]]
    assert answer["error"] is None and answer["attempts"] == 1
    assert "Ana" in str(prompts[0])  # the prompt shows sample rows


def test_a_query_that_fails_is_retried_with_the_error(databases):
    client, prompts = client_for(databases, ["SELECT nme FROM customer", "SELECT name FROM customer"])
    with client:
        answer = client.post("/sql", json={"question": "Names?", "database": "shop"}).json()
    assert answer["attempts"] == 2 and answer["error"] is None
    assert "no such column: nme" in prompts[1][-1]["content"]


def test_the_error_is_returned_when_the_retry_fails_too(databases):
    client, _ = client_for(databases, ["SELECT x FROM customer", "SELECT y FROM customer"])
    with client:
        answer = client.post("/sql", json={"question": "?", "database": "shop"}).json()
    assert answer["rows"] is None and "no such column" in answer["error"]


def test_the_model_cannot_change_the_database(databases):
    client, _ = client_for(databases, ["DELETE FROM customer", "DELETE FROM customer"])
    with client:
        answer = client.post("/sql", json={"question": "Delete all", "database": "shop"}).json()
    assert "readonly" in answer["error"]
    con = sqlite3.connect(databases / "shop" / "shop.sqlite")
    assert con.execute("SELECT COUNT(*) FROM customer").fetchone() == (2,)


def test_unknown_or_unsafe_database_names_are_refused(databases):
    client, _ = client_for(databases, [])
    with client:
        assert client.post("/sql", json={"question": "?", "database": "nope"}).status_code == 404
        assert client.post("/sql", json={"question": "?", "database": "../shop"}).status_code == 422
        assert client.get("/databases").json() == ["shop"]
        assert client.get("/health").json() == {"ready": True}


def test_requests_reach_a_batching_backend_together(databases):
    together = threading.Barrier(2, timeout=5)

    def generate(batch):
        together.wait()
        return ["SELECT 1" for _ in batch]

    question = {"question": "?", "database": "shop"}
    with TestClient(create_app(lambda: generate, databases, serialize=False)) as client:
        with ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(lambda _: client.post("/sql", json=question).json(), range(2)))
    assert [a["rows"] for a in answers] == [[[1]], [[1]]]


def test_remote_generate_asks_a_chat_completions_server():
    import httpx

    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "SELECT 1"}}]})

    client = httpx.Client(base_url="http://backend", transport=httpx.MockTransport(handler))
    generate = remote_generate(client, "merged-rows", max_tokens=64)
    messages = [{"role": "user", "content": "How many?"}]
    assert generate([messages, messages]) == ["SELECT 1", "SELECT 1"]
    path, body = seen[0]
    assert path == "/v1/chat/completions"
    assert body == {"model": "merged-rows", "messages": messages, "max_tokens": 64, "temperature": 0}


def test_remote_generate_fails_loudly_when_the_backend_does():
    import httpx

    client = httpx.Client(base_url="http://backend", transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        remote_generate(client, "merged-rows")([[{"role": "user", "content": "?"}]])


def test_cost_per_thousand_requests():
    from text2sql.bench import cost_per_thousand, percentile

    assert cost_per_thousand(0.60, per_second=1.0) == pytest.approx(0.1667, abs=1e-4)
    assert percentile([0.1, 0.2, 0.3, 0.4, 5.0], 95) == 5.0
