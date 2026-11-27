import json
import sqlite3

import pytest

from text2sql.data import Example
from text2sql.evaluate import evaluate, read_results, summarise, write_results


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "database" / "shop"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "shop.sqlite")
    con.executescript(
        "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO item VALUES (1, 'a'), (2, 'b');"
    )
    con.commit()
    con.close()
    return tmp_path


EXAMPLES = [
    Example("shop", "How many items?", "SELECT count(*) FROM item"),
    Example("shop", "List the names.", "SELECT name FROM item"),
    Example("shop", "Which ids exist?", "SELECT id FROM item"),
]


def fake_generate(batch):
    replies = {
        "How many items?": "```sql\nSELECT COUNT(id) FROM item;\n```",
        "List the names.": "SELECT name FROM item WHERE id = 1",
        "Which ids exist?": "SELECT idd FROM item",
    }
    return [replies[next(q for q in replies if q in messages[-1]["content"])] for messages in batch]


def test_each_example_is_scored_by_running_the_predicted_query(root):
    results = evaluate(EXAMPLES, root, "dev", fake_generate, batch_size=2)
    assert [r.match for r in results] == [True, False, False]
    assert results[0].predicted == "SELECT COUNT(id) FROM item"
    assert results[2].error is not None and results[1].error is None


def test_the_model_is_shown_the_schema_of_the_right_database(root):
    seen = []

    def spy(batch):
        seen.extend(batch)
        return ["SELECT 1"] * len(batch)

    evaluate(EXAMPLES[:1], root, "dev", spy, batch_size=8)
    assert "CREATE TABLE item" in seen[0][-1]["content"]
    assert seen[0][-1]["role"] == "user"


def test_batches_cover_every_example_once(root):
    sizes = []

    def spy(batch):
        sizes.append(len(batch))
        return ["SELECT 1"] * len(batch)

    evaluate(EXAMPLES, root, "dev", spy, batch_size=2)
    assert sizes == [2, 1]


def test_summary_counts_matches_and_kinds_of_failure(root):
    summary = summarise(evaluate(EXAMPLES, root, "dev", fake_generate, batch_size=2))
    assert summary == {"examples": 3, "accuracy": pytest.approx(1 / 3), "wrong_result": 1, "did_not_run": 1}


def test_results_survive_a_round_trip_to_disk(root, tmp_path):
    results = evaluate(EXAMPLES, root, "dev", fake_generate, batch_size=2)
    path = tmp_path / "out" / "results.jsonl"
    write_results(results, path)
    assert read_results(path) == results
    assert json.loads(path.read_text().splitlines()[0])["question"] == "How many items?"
