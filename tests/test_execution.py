import sqlite3

import pytest

from text2sql.execution import accuracy, execution_match, run_query


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total REAL);
        INSERT INTO customer VALUES (1, 'Ana', 'Cluj'), (2, 'Dan', 'Sibiu'), (3, 'Ema', 'Cluj');
        INSERT INTO orders VALUES (1, 1, 10.0), (2, 1, 20.0), (3, 2, 5.5);
        """
    )
    con.commit()
    con.close()
    return path


def test_run_query_returns_rows(db):
    result = run_query(db, "SELECT name FROM customer WHERE city = 'Cluj' ORDER BY name")
    assert result.rows == [("Ana",), ("Ema",)]
    assert result.error is None


def test_run_query_reports_a_broken_query(db):
    result = run_query(db, "SELEC name FROM customer")
    assert result.rows is None
    assert "syntax" in result.error


def test_database_cannot_be_modified(db):
    assert run_query(db, "DELETE FROM customer").error is not None
    assert run_query(db, "SELECT COUNT(*) FROM customer").rows == [(3,)]


def test_runaway_query_is_stopped(db):
    slow = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    assert "timed out" in run_query(db, slow, timeout=0.2).error


def test_differently_written_queries_with_the_same_result_match(db):
    gold = "SELECT COUNT(*) FROM orders WHERE customer_id = 1"
    predicted = "SELECT COUNT(o.id) FROM orders AS o JOIN customer AS c ON c.id = o.customer_id WHERE c.name = 'Ana'"
    assert execution_match(db, predicted, gold).match


def test_a_wrong_answer_does_not_match(db):
    wrong = "SELECT COUNT(*) FROM customer WHERE city = 'Cluj'"
    outcome = execution_match(db, wrong, "SELECT COUNT(*) FROM customer")
    assert not outcome.match
    assert outcome.error is None


def test_a_broken_prediction_does_not_match_and_keeps_the_error(db):
    outcome = execution_match(db, "SELECT nam FROM customer", "SELECT name FROM customer")
    assert not outcome.match
    assert "nam" in outcome.error


def test_row_order_is_ignored_unless_the_gold_query_orders(db):
    assert execution_match(db, "SELECT name FROM customer ORDER BY name DESC", "SELECT name FROM customer").match
    ordered_gold = "SELECT name FROM customer ORDER BY name"
    assert not execution_match(db, "SELECT name FROM customer ORDER BY name DESC", ordered_gold).match


def test_duplicate_rows_count(db):
    assert not execution_match(db, "SELECT DISTINCT city FROM customer", "SELECT city FROM customer").match


def test_small_float_differences_are_ignored(db):
    assert execution_match(db, "SELECT SUM(total) / 3 FROM orders", "SELECT AVG(total) FROM orders").match


def test_accuracy_is_the_share_of_matches(db):
    outcomes = [
        execution_match(db, "SELECT COUNT(*) FROM customer", "SELECT COUNT(*) FROM customer"),
        execution_match(db, "SELECT 1", "SELECT COUNT(*) FROM customer"),
    ]
    assert accuracy(outcomes) == 0.5
    assert accuracy([]) == 0.0


def test_text_that_is_not_valid_utf8_can_still_be_read(tmp_path):
    path = tmp_path / "names.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE player (name TEXT)")
    con.execute("INSERT INTO player VALUES (CAST(? AS TEXT))", (b"Trey\xe9",))
    con.commit()
    con.close()
    result = run_query(path, "SELECT name FROM player")
    assert result.error is None
    assert result.rows[0][0].startswith("Trey")
