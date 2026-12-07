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


def test_sample_rows_reach_the_prompt_only_when_asked(root):
    seen = []

    def spy(batch):
        seen.extend(batch)
        return ["SELECT 1"] * len(batch)

    evaluate(EXAMPLES[:1], root, "dev", spy)
    evaluate(EXAMPLES[:1], root, "dev", spy, sample_rows=2)
    assert "rows from item" not in seen[0][-1]["content"]
    assert "/* 2 rows from item:\nid | name\n1 | a\n2 | b\n*/" in seen[1][-1]["content"]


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


def correcting_generate(batch):
    replies = []
    for messages in batch:
        if "no such column: idd" in messages[-1]["content"]:
            replies.append("SELECT id FROM item")
        else:
            replies.extend(fake_generate([messages]))
    return replies


def test_a_query_that_fails_gets_another_attempt_with_the_error(root):
    results = evaluate(EXAMPLES, root, "dev", correcting_generate, batch_size=2, retries=1)
    assert [r.match for r in results] == [True, False, True]
    assert [r.attempts for r in results] == [1, 1, 2]
    assert results[2].predicted == "SELECT id FROM item"


def test_only_queries_that_do_not_run_are_retried(root):
    seen = []

    def spy(batch):
        seen.append([m[-1]["content"] for m in batch])
        return correcting_generate(batch)

    evaluate(EXAMPLES, root, "dev", spy, batch_size=3, retries=1)
    assert len(seen) == 2
    assert len(seen[1]) == 1
    assert "SELECT idd FROM item" not in seen[1][0]
    assert "no such column: idd" in seen[1][0]


def test_retries_stop_after_the_limit(root):
    calls = []

    def stubborn(batch):
        calls.append(len(batch))
        return ["SELECT idd FROM item"] * len(batch)

    results = evaluate(EXAMPLES[2:], root, "dev", stubborn, batch_size=2, retries=2)
    assert calls == [1, 1, 1]
    assert results[0].attempts == 3 and results[0].error is not None


def test_without_retries_the_model_is_asked_once(root):
    calls = []

    def spy(batch):
        calls.append(len(batch))
        return fake_generate(batch)

    results = evaluate(EXAMPLES, root, "dev", spy, batch_size=3)
    assert calls == [3]
    assert all(r.attempts == 1 for r in results)


def test_results_written_before_retries_existed_can_still_be_read(tmp_path):
    path = tmp_path / "old.jsonl"
    row = {"db_id": "shop", "question": "q", "gold": "g", "predicted": "p", "match": False, "error": None}
    path.write_text(json.dumps(row) + "\n")
    assert read_results(path)[0].attempts == 1


def test_hints_are_added_only_when_asked_for(root):
    seen = {}

    def spy(hints):
        def generate(batch):
            seen.setdefault(hints, []).extend(m[-1]["content"] for m in batch)
            return ["SELECT nam FROM item"] * len(batch)

        return generate

    for hints in (False, True):
        evaluate(EXAMPLES[:1], root, "dev", spy(hints), retries=1, hints=hints)
    assert "item" not in seen[False][1]
    assert "item" in seen[True][1]
