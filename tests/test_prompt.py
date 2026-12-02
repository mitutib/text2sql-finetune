from text2sql.prompt import build_messages, extract_sql, with_feedback

SCHEMA = "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT)"


def test_messages_carry_the_schema_and_the_question():
    messages = build_messages(SCHEMA, "How many items are there?")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert SCHEMA in messages[1]["content"]
    assert "How many items are there?" in messages[1]["content"]


def test_training_messages_end_with_the_reference_query():
    messages = build_messages(SCHEMA, "How many items are there?", answer="SELECT count(*) FROM item")
    assert messages[-1] == {"role": "assistant", "content": "SELECT count(*) FROM item"}


def test_plain_sql_is_returned_as_it_is():
    assert extract_sql("SELECT name FROM item") == "SELECT name FROM item"


def test_code_fence_is_removed():
    assert extract_sql("```sql\nSELECT name FROM item\n```") == "SELECT name FROM item"


def test_text_around_the_query_is_dropped():
    reply = "Here is the query:\n```sql\nSELECT name FROM item;\n```\nIt lists every name."
    assert extract_sql(reply) == "SELECT name FROM item"


def test_only_the_first_statement_is_kept():
    assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1"


def test_semicolon_inside_a_string_does_not_cut_the_query():
    assert extract_sql("SELECT name FROM item WHERE name = 'a;b';") == "SELECT name FROM item WHERE name = 'a;b'"


def test_query_spread_over_lines_is_joined():
    assert extract_sql("SELECT name\nFROM item\nWHERE id = 1") == "SELECT name FROM item WHERE id = 1"


def test_leading_explanation_without_a_fence_is_skipped():
    assert extract_sql("The answer is: SELECT count(*) FROM item") == "SELECT count(*) FROM item"


def test_reply_without_a_query_is_returned_stripped():
    assert extract_sql("  I cannot answer that.  ") == "I cannot answer that."


def test_feedback_shows_the_failed_query_and_the_error():
    first = build_messages(SCHEMA, "How many items are there?")
    messages = with_feedback(first, "SELECT count(*) FROM items", "no such table: items")
    assert messages[: len(first)] == first
    assert messages[-2] == {"role": "assistant", "content": "SELECT count(*) FROM items"}
    assert messages[-1]["role"] == "user"
    assert "no such table: items" in messages[-1]["content"]
    assert len(first) == 2


def test_feedback_can_carry_a_hint():
    first = build_messages(SCHEMA, "How many items are there?")
    messages = with_feedback(first, "SELECT T2.name FROM x AS T2", "no such column: T2.name", hint="name is in: item")
    assert "name is in: item" in messages[-1]["content"]
