from text2sql.fetch_data import wanted


def test_question_files_and_databases_are_kept():
    assert wanted("spider_data/dev.json") == "dev.json"
    assert wanted("spider_data/database/shop/shop.sqlite") == "database/shop/shop.sqlite"
    assert wanted("spider_data/test_database/shop/shop.sqlite") == "test_database/shop/shop.sqlite"


def test_everything_else_is_skipped():
    assert wanted("spider_data/database/shop/schema.sql") is None
    assert wanted("spider_data/README.txt") is None
    assert wanted("__MACOSX/spider_data/dev.json") is None
    assert wanted("spider_data/other/shop.sqlite") is None
