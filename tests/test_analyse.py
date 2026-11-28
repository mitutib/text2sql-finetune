import sqlite3

import pytest

from text2sql.analyse import classify


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        INSERT INTO customer VALUES (1, 'Ana', 'Cluj'), (2, 'Dan', 'Sibiu'), (3, 'Ema', 'Cluj');
        """
    )
    con.commit()
    con.close()
    return path


def test_correct(db):
    assert classify(db, "SELECT name FROM customer", "SELECT name FROM customer") == "correct"


def test_did_not_run(db):
    assert classify(db, "SELECT nam FROM customer", "SELECT name FROM customer") == "did not run"


def test_columns_in_another_order(db):
    assert classify(db, "SELECT city, name FROM customer", "SELECT name, city FROM customer") == "column order"


def test_rows_in_another_order(db):
    gold = "SELECT name FROM customer ORDER BY name"
    assert classify(db, "SELECT name FROM customer ORDER BY name DESC", gold) == "row order"


def test_duplicates_kept_or_dropped(db):
    assert classify(db, "SELECT DISTINCT city FROM customer", "SELECT city FROM customer") == "duplicates"


def test_extra_columns(db):
    assert classify(db, "SELECT name, city FROM customer", "SELECT name FROM customer") == "extra columns"


def test_missing_columns(db):
    assert classify(db, "SELECT name FROM customer", "SELECT name, city FROM customer") == "missing columns"


def test_different_number_of_rows(db):
    gold = "SELECT name FROM customer"
    assert classify(db, "SELECT name FROM customer WHERE city = 'Cluj'", gold) == "row count"


def test_same_shape_different_values(db):
    assert classify(db, "SELECT city FROM customer", "SELECT name FROM customer") == "values"
