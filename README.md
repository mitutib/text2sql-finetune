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

## Data

[Spider](https://yale-lily.github.io/spider) is a public set of questions written by people, each with a reference SQL query and a real SQLite database (CC BY-SA 4.0).

| Split | Examples | Databases | Used for |
|---|---|---|---|
| train | 8,659 | 146 | fine-tuning, with some databases held out for tuning |
| dev | 1,034 | 20 | measuring during development |
| test | 2,147 | 40 | the final number, read once |

No database appears in more than one split. That is the point of the benchmark: the model is judged on schemas it has never seen, so memorising the training databases does not help. `split_by_database` keeps the same rule when part of the training set is held out.

Three training examples have a reference query that does not run and are dropped. Checking the evaluation on the dev set: every reference query matches itself, and answering `SELECT 1` to everything scores 1.1%, the few questions whose answer happens to be the single value 1.

```bash
python -m text2sql.data data/spider    # sizes, shared databases, broken references
```

The archive is not in the repository; `python -m text2sql.fetch_data` downloads it, checks its checksum and unpacks the questions and the databases.

## Prompt

The model is shown the `CREATE TABLE` statements of the database, read from the database itself, followed by the question, and is asked for one query and nothing else. `extract_sql` turns the reply back into a single statement: it drops a code fence or surrounding prose, keeps the first statement, and does not cut at a semicolon inside a string.

The same messages are used for training, with the reference query as the answer, and for evaluation, without it, so the model is tested on exactly the format it was trained on.

## Evaluating a model

```bash
pip install -e ".[model]"
python -m text2sql.fetch_data                       # downloads Spider and unpacks what is needed
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split dev --out outputs/base-dev.jsonl
```

The run writes one line per question, with the predicted query, whether it matched and the database error if it did not run, plus a summary that separates queries that returned the wrong rows from queries that did not run at all. Those two kinds of failure call for different fixes, so they are counted apart.

Generation is greedy, so the same model gives the same answers every time.

## Fine-tuning

```bash
pip install -e ".[train]"
python -m text2sql.train --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out outputs/lora-1.5b
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b \
  --split dev --out outputs/lora-1.5b-dev.jsonl
```

The base model stays frozen and small LoRA matrices are trained on top of its attention and feed-forward layers: under 2% of the parameters at rank 16. The training loop is written out in PyTorch rather than taken from a trainer:

- the loss is computed on the SQL answer only, with the schema and the question masked out, since predicting the prompt is not the task;
- the learning rate warms up over the first 5% of the steps and then follows a cosine down to zero;
- gradients are clipped, and on a GPU the forward pass runs in bfloat16;
- a tenth of the training databases is held out, and the adapter is saved each time the loss on them improves.

That held-out loss is only used to choose the checkpoint. The number that counts is execution accuracy on the dev set, measured afterwards.

## Results

Execution accuracy on the Spider dev set (1,034 questions, 20 databases never seen in training).

| Model | Accuracy | Wrong rows | Did not run |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct, as released | 58.2% | 200 | 232 |

Where the base model fails:

| Reference query | Correct |
|---|---|
| single table, no grouping | 324 / 428 (76%) |
| with `GROUP BY` | 75 / 116 (65%) |
| nested | 39 / 82 (48%) |
| with `JOIN` | 164 / 408 (40%) |

Of the 232 queries that did not run, 211 name a column that does not exist and 17 a table that does not exist. The model writes valid SQL but does not stick to the schema it was shown, and joins are where that hurts most. That is what fine-tuning has to fix.

The run took 80 seconds on one A40.

## Run the tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Roadmap

- [x] execution-based evaluation
- [x] data: Spider, with databases at test time that were never seen in training
- [x] baseline: the base model without fine-tuning
- [ ] fine-tuning with LoRA on a rented GPU
- [ ] error analysis by query type
- [ ] experiments tracked in MLflow
- [ ] quantisation, speed and quality compared
- [ ] serving, and a cost comparison with a large hosted model
