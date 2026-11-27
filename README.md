# Text-to-SQL fine-tuning

Fine-tuning a small open model to turn a question and a database schema into a SQL query, and measuring whether the queries it writes return the right rows.

```
question:  How many orders did each customer place?
schema:    customer(id, name, city), orders(id, customer_id, total)
answer:    SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id
```

## How it is measured

A predicted query counts as correct when it returns the same rows as the reference query on the real database. Two queries written differently can both be right, and a query that looks right can return the wrong rows, so comparing the text would measure the wrong thing.

`text2sql.execution` does this on SQLite:

- the database is opened read-only, so a generated query cannot change the data it is judged on;
- a query that runs too long is stopped and counted as wrong;
- row order matters only when the reference query has an `ORDER BY`;
- duplicate rows count, and floats are compared after rounding.

Known limit: column order has to match the reference, which is stricter than some published evaluations.

## Run the tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Roadmap

- [x] execution-based evaluation
- [ ] data: Spider, with databases at test time that were never seen in training
- [ ] baseline: the base model without fine-tuning
- [ ] fine-tuning with LoRA on a rented GPU
- [ ] error analysis by query type
- [ ] experiments tracked in MLflow
- [ ] quantisation, speed and quality compared
- [ ] serving, and a cost comparison with a large hosted model
