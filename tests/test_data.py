import json
import sqlite3

import pytest

from text2sql.data import (
    Example,
    database_path,
    drop_broken_references,
    load_split,
    schema_text,
    split_by_database,
)


@pytest.fixture
def root(tmp_path):
    for db_id in ("shop", "school"):
        folder = tmp_path / "database" / db_id
        folder.mkdir(parents=True)
        con = sqlite3.connect(folder / f"{db_id}.sqlite")
        con.executescript("CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT); CREATE TABLE tag (item_id INTEGER);")
        con.close()
    examples = [
        {"db_id": "shop", "question": "How many items?", "query": "SELECT count(*) FROM item", "query_toks": []},
        {"db_id": "school", "question": "List the names.", "query": "SELECT name FROM item", "query_toks": []},
    ]
    (tmp_path / "dev.json").write_text(json.dumps(examples))
    return tmp_path


def test_load_split_keeps_question_query_and_database(root):
    examples = load_split(root, "dev")
    assert examples[0] == Example("shop", "How many items?", "SELECT count(*) FROM item")
    assert len(examples) == 2


def test_database_path_points_at_the_sqlite_file(root):
    assert database_path(root, "shop") == root / "database" / "shop" / "shop.sqlite"


def test_test_split_databases_live_in_their_own_folder(root):
    assert database_path(root, "shop", split="test") == root / "test_database" / "shop" / "shop.sqlite"


def test_schema_text_lists_every_table_as_it_was_created(root):
    text = schema_text(database_path(root, "shop"))
    assert "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT)" in text
    assert "CREATE TABLE tag (item_id INTEGER)" in text


def test_schema_text_shows_no_rows_unless_asked(root):
    assert "rows from" not in schema_text(database_path(root, "shop"))


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE person (id INTEGER, name TEXT, country TEXT);"
        "INSERT INTO person VALUES (1, 'Ana', 'France'), (2, 'Ion', 'Romania'),"
        " (3, 'Eva', 'Spain'), (4, 'Dan', 'Italy');"
        "CREATE TABLE empty (id INTEGER);"
    )
    con.execute("INSERT INTO person VALUES (5, ?, NULL)", ("x" * 200,))
    con.commit()
    con.close()
    return path


def test_schema_text_adds_the_first_rows_under_each_table(people):
    text = schema_text(people, sample_rows=2)
    assert "/* 2 rows from person:\nid | name | country\n1 | Ana | France\n2 | Ion | Romania\n*/" in text
    assert "Spain" not in text


def test_schema_text_skips_the_block_for_an_empty_table(people):
    text = schema_text(people, sample_rows=3)
    assert "CREATE TABLE empty (id INTEGER)" in text
    assert "rows from empty" not in text


def test_schema_text_shortens_long_values_and_shows_null(people):
    text = schema_text(people, sample_rows=5)
    assert "x" * 200 not in text
    assert "5 | " + "x" * 30 + "... | NULL" in text


def test_schema_text_reads_text_that_is_not_valid_utf8(tmp_path):
    path = tmp_path / "bytes.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (name TEXT)")
    con.execute("INSERT INTO t VALUES (CAST(X'4361666ee9' AS TEXT))")
    con.commit()
    con.close()
    assert "Caf" in schema_text(path, sample_rows=1)


def test_split_by_database_never_shares_a_database():
    examples = [Example(f"db{i % 10}", "q", "SELECT 1") for i in range(100)]
    train, held_out = split_by_database(examples, held_out_fraction=0.2, seed=0)
    assert {e.db_id for e in train}.isdisjoint({e.db_id for e in held_out})
    assert len({e.db_id for e in held_out}) == 2
    assert len(train) + len(held_out) == 100


def test_split_by_database_is_reproducible():
    examples = [Example(f"db{i % 10}", "q", "SELECT 1") for i in range(100)]
    assert split_by_database(examples, 0.2, seed=3) == split_by_database(examples, 0.2, seed=3)
    assert split_by_database(examples, 0.2, seed=3) != split_by_database(examples, 0.2, seed=4)


def test_examples_with_a_broken_reference_query_are_dropped(root):
    examples = [
        Example("shop", "How many items?", "SELECT count(*) FROM item"),
        Example("shop", "Broken reference.", "SELECT missing FROM item"),
    ]
    kept, dropped = drop_broken_references(root, examples, split="train")
    assert kept == examples[:1]
    assert dropped == examples[1:]
