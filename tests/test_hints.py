import sqlite3

import pytest

from text2sql.hints import column_hint


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "pets.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE student (StuID INTEGER, Fname TEXT, LName TEXT);"
        "CREATE TABLE pets (PetID INTEGER, PetType TEXT, pet_age INTEGER);"
        "CREATE TABLE has_pet (StuID INTEGER, PetID INTEGER);"
    )
    con.close()
    return path


def test_names_the_tables_that_have_the_column(db):
    hint = column_hint(db, "no such column: T2.Fname")
    assert "Fname" in hint and "student" in hint
    assert "pets" not in hint


def test_every_table_with_the_column_is_named(db):
    hint = column_hint(db, "no such column: T1.stuid")
    assert "student" in hint and "has_pet" in hint


def test_an_unknown_column_gets_the_closest_names(db):
    hint = column_hint(db, "no such column: petage")
    assert "pet_age" in hint


def test_a_column_unlike_anything_gets_no_hint(db):
    assert column_hint(db, "no such column: zzz") is None


def test_other_errors_get_no_hint(db):
    assert column_hint(db, "no such table: owners") is None
    assert column_hint(db, "incomplete input") is None
