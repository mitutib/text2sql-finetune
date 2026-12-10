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

The model is shown the `CREATE TABLE` statements of the database, read from the database itself, followed by the question, and is asked for one query and nothing else. With `--sample-rows N`, the first N rows of each table follow its `CREATE TABLE`. `extract_sql` turns the reply back into a single statement: it drops a code fence or surrounding prose, keeps the first statement, and does not cut at a semicolon inside a string.

The same messages are used for training, with the reference query as the answer, and for evaluation, without it, so the model is tested on exactly the format it was trained on.

## Evaluating a model

```bash
pip install -e ".[model]"
python -m text2sql.fetch_data                       # downloads Spider and unpacks what is needed
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split dev --out outputs/base-dev.jsonl
```

The run writes one line per question, with the predicted query, whether it matched and the database error if it did not run, plus a summary that separates queries that returned the wrong rows from queries that did not run at all. Those two kinds of failure call for different fixes, so they are counted apart.

Generation is greedy, so on the same machine and library versions the same model gives the same answers. Across them it does not, quite: the fine-tuned model run again a week later on another A40 with a newer `transformers` changed 76 of its 1,034 queries and scored 66.1% instead of 66.5%. Comparisons below are made within one run.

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
| + LoRA, rank 16, fine-tuned on Spider train | **66.5%** | 217 | 129 |

By kind of reference query:

| Reference query | As released | Fine-tuned |
|---|---|---|
| single table, no grouping (428) | 76% | 79% |
| with `GROUP BY` (116) | 65% | 71% |
| nested (82) | 48% | 65% |
| with `JOIN` (408) | 40% | 52% |

What changed:

- The base model's main failure was inventing columns: 211 of its queries named a column that does not exist. After fine-tuning that falls to 123. The model sticks to the schema much more often.
- Joins and nested queries gain the most, which is where the base model was weakest.
- It is not a pure gain. 163 questions went from wrong to right and 77 went from right to wrong. Queries that run but return the wrong rows did not go down at all (200 to 217), so the remaining errors are mostly about understanding the question, not about the schema.

### Where the remaining errors come from

`python -m text2sql.analyse <results>` runs both queries again and sorts each prediction by how it went wrong.

| Outcome | As released | Fine-tuned |
|---|---|---|
| correct | 602 | 688 |
| did not run | 232 | 129 |
| different number of rows | 101 | 104 |
| same shape, different values | 69 | 70 |
| right rows, columns in another order | 17 | 25 |
| duplicates kept or dropped | 5 | 12 |
| other (row order, extra or missing columns) | 8 | 6 |

Looking closer at the fine-tuned model:

- **Right column, wrong table.** Of the 123 queries that fail on a missing column, 102 name a column that does exist in the database, in a different table from the one the query attaches it to. The model knows what it wants and loses track of which alias holds it. The database error says exactly what is wrong, so feeding it back and asking again is the obvious next thing to try.
- **Wrong set of tables.** Of the 174 queries that return the wrong rows, 78 have a different number of joins from the reference: a table too few or too many.
- **Values it cannot know.** In 32 the text values in the conditions differ, such as `'French'` where the data says `'France'`. The prompt shows the schema but no data, so the model has to guess how values are written. Showing a few sample rows per table should help.
- **Stricter than it needs to be.** 25 predictions return the right rows with the columns in another order and are counted as wrong. Counting them would put the fine-tuned model at 69.0%. The headline number stays strict.

Accuracy also varies a lot between databases, from 48 of 120 on `world_1` to 37 of 38 on `employee_hire_evaluation`.

### Asking again when a query does not run

When a generated query fails, the model gets a second turn: its own query and the error SQLite returned, and it writes the query again. Only the prediction is executed to decide this; the reference query is never looked at, so this is something a deployed system could do too. With `--hints`, the error is followed by a line taken from the schema saying which tables hold the missing column (`Column name is in: singer, stadium.`), or which columns have a similar name.

```bash
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b --split dev --retries 1 --hints --out outputs/lora-1.5b-dev-retry-hints.jsonl
```

All three rows come from the same machine, one after another:

| Fine-tuned model | Accuracy | Wrong rows | Did not run |
|---|---|---|---|
| one attempt | 66.1% | 222 | 129 |
| + one retry with the database error | 67.3% | 234 | 104 |
| + one retry with the error and a hint from the schema | **68.4%** | 241 | 86 |

- The error alone gets 25 of the 129 failing queries to run, and 13 of those are right.
- With the hint, 43 run and 24 are right. Telling the model where the column lives helps more than telling it that it is missing.
- No correct answer is lost: only failing queries are retried.
- Most of the repaired queries now run but return the wrong rows, which is why that column grows. A query that names the wrong table is often wrong in other ways too.
- The cost is time: about 1.5 times as long over the dev set (217 s to 322 s), all of it spent on the queries that failed.

### Showing a few rows of each table

With `--sample-rows 3` the prompt shows, after each `CREATE TABLE`, the first three rows of that table, with long values cut at 30 characters. The idea was to show the model how values are actually written (`'France'`, not `'French'`). Prompts get longer: the longest training example grows from about 2,200 to 7,100 tokens, so training was run with `--max-length 4096`, which keeps 7,705 of the 7,787 usable examples instead of 7,623. Since the second epoch had bought nothing, this run used one.

```bash
python -m text2sql.train --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out outputs/lora-1.5b-rows \
  --epochs 1 --sample-rows 3 --max-length 4096 --max-tokens 7000
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b-rows \
  --sample-rows 3 --retries 1 --hints --split dev --out outputs/lora-1.5b-rows-dev-retry-hints.jsonl
```

| Fine-tuned model | Schema only | Schema + 3 rows per table |
|---|---|---|
| one attempt | 66.1% | **69.3%** |
| + one retry with the database error | 67.3% | **70.7%** |
| + one retry with the error and a hint from the schema | 68.4% | **72.1%** |

By kind of reference query, one attempt:

| Reference query | Schema only | Schema + rows |
|---|---|---|
| single table, no grouping (428) | 79% | 82% |
| with `GROUP BY` (116) | 71% | 73% |
| nested (82) | 65% | 74% |
| with `JOIN` (408) | 51% | 54% |

- The gain is not where it was expected. Queries returning wrong values went from 75 to 79, so seeing the rows did not fix the spelling of values.
- It came from queries that run: those that fail drop from 129 to 100. Seeing real rows seems to help the model tell which table a column belongs to.
- Again not a pure gain: 102 questions went from wrong to right and 68 from right to wrong.
- One epoch: lowest validation loss at step 600 of 1,204 (0.193, against 0.198 before), 44 minutes on one A40.
- The retry and the hint add on top of the rows, about as much as before: 72.1% in all, 14 points above the model as released.

With `transformers` 5.26 and the `kernels` package installed, switching the model between training and evaluation mode fetches kernels from the Hugging Face Hub, which fails without a token once the Hub rate-limits. Training is run with `USE_HUB_KERNELS=0` (and `HF_HUB_OFFLINE=1` once the model is downloaded).

### The test set, read once

Everything above was chosen on dev. The configuration that did best there (the adapter trained with sample rows, three rows per table in the prompt, one retry with the error and a hint) was then run once on the test set: 2,147 questions over 40 databases that appear in neither train nor dev.

```bash
python -m text2sql.run_eval --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b-rows \
  --sample-rows 3 --retries 1 --hints --split test --out outputs/lora-1.5b-rows-test-retry-hints.jsonl
```

| Split | Questions | Accuracy | Wrong rows | Did not run |
|---|---|---|---|---|
| dev | 1,034 | 72.1% | 234 | 55 |
| test | 2,147 | **71.5%** | 501 | 111 |

| Reference query | dev | test |
|---|---|---|
| single table, no grouping | 84% (428) | 89% (794) |
| with `GROUP BY` | 73% (116) | 63% (306) |
| nested | 77% (82) | 75% (185) |
| with `JOIN` | 59% (408) | 58% (862) |

- Test is 0.6 points below dev. A dozen choices were made by looking at dev, so some drop was expected; this one is small enough to say the choices were not fitted to dev.
- The mix differs: test has relatively more joins and grouped queries, and grouped queries do worse there (63% against 73%).
- 71.5% is the number to quote. Nothing was changed after reading it.

### Smaller weights

For serving, the adapter is folded into the base model (`text2sql.merge`), which gives one standalone model with no extra work per token. That model is then loaded in 16, 8 or 4 bits with bitsandbytes (`--quantize`, NF4 for 4 bits). All three runs are on the dev set with three sample rows, one attempt, on the same A40, one after another:

```bash
python -m text2sql.merge --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/lora-1.5b-rows --out outputs/merged-rows
python -m text2sql.run_eval --model outputs/merged-rows --sample-rows 3 --quantize 4bit --out outputs/merged-rows-dev-4bit.jsonl
```

| Weights | Accuracy | Model in memory | Peak GPU memory | Time over dev |
|---|---|---|---|---|
| 16 bits (bfloat16) | 69.1% | 3.09 GB | 6.14 GB | 140 s |
| 8 bits | 69.0% | 1.78 GB | 6.03 GB | 582 s |
| 4 bits (NF4) | 68.2% | 1.12 GB | 4.27 GB | 170 s |

- 4 bits takes the weights from 3.1 to 1.1 GB for under one point of accuracy. Underneath, it is more churn than loss: 678 of 1,034 queries are written the same, 33 questions go from wrong to right and 42 from right to wrong.
- 8 bits keeps the accuracy but is four times slower here: bitsandbytes' 8-bit matrix multiply is built to save memory, not time. For this model it is the wrong trade.
- Peak memory falls less than the weights do. With batches of 16 long prompts, much of it is the attention cache, which quantising the weights does not touch.
- Merging changes almost nothing (69.1% against 69.3% with the adapter on top; 979 of 1,034 queries identical, the rest from rounding when the adapter is added to the weights in bfloat16).
- On a 1.5B model the memory saved hardly matters on an A40. It matters for running it on a small GPU, or on a CPU, which is what the serving step will look at.

### Serving

`text2sql.serve` puts the model behind an HTTP API. A request names a question and a database; the answer is the query, the rows it returns, and the error if it failed. A query that fails is retried once with the error and a hint from the schema. The database is opened read-only, so a generated `DELETE` is refused by SQLite, and only names of databases that exist are accepted.

```bash
pip install -e ".[serve]"
python -m text2sql.serve --model outputs/merged-rows --quantize 4bit --databases data/spider/database
curl -s localhost:8000/sql -H 'content-type: application/json' \
  -d '{"question": "How many singers do we have?", "database": "concert_singer"}'
# {"sql":"SELECT count(*) FROM singer","rows":[[6]],"error":null,"attempts":1,...}
```

`text2sql.bench` sends dev questions to a running server and measures latency, throughput, accuracy and cost per 1,000 requests at the GPU's hourly price. First 200 dev questions, one A40 at $0.60 an hour:

| Weights | Requests in flight | Accuracy | Latency p50 | Latency p95 | Requests/s | $ per 1,000 |
|---|---|---|---|---|---|---|
| 16 bits | 1 | 63.5% | 0.75 s | 2.5 s | 1.03 | 0.16 |
| 16 bits | 8 | 63.5% | 7.8 s | 17.0 s | 0.90 | 0.19 |
| 4 bits | 1 | 65.0% | 0.98 s | 3.5 s | 0.73 | 0.23 |
| 4 bits | 8 | 65.0% | 10.0 s | 23.4 s | 0.68 | 0.24 |

- One request at a time is about 1 per second. The same GPU scoring the dev set in batches of 16 managed 7.4 per second, which is $0.02 per 1,000. Serving one request at a time throws most of the GPU away.
- Eight clients at once do not help: the server runs one request on the model at a time, so they only queue, and latency grows eightfold. The fix is to batch requests that arrive together, which is the next section.
- 4 bits is slower per request than 16 bits on this GPU: the weights are unpacked on every step. It pays for itself only where memory is the limit.
- These 200 questions are easier or harder than the dev set as a whole by chance, so accuracy here is for comparing rows, not with the tables above.

#### Batching requests with vLLM

With `--backend` the model no longer lives in this process. It runs in a server that speaks the OpenAI chat API and batches continuously: a request that arrives while others are being generated joins them at the next token instead of waiting for them to finish. This API keeps the part that is specific to the task (the prompt, running the query read-only, the retry with a hint) and stops queueing requests in front of the model.

```bash
pip install vllm   # in its own environment; it pins its own torch
vllm serve outputs/merged-rows --served-model-name merged-rows --port 8011 --max-model-len 4096
python -m text2sql.serve --model merged-rows --backend http://127.0.0.1:8011 --databases data/spider/database
```

Same 200 dev questions, same A40, 16-bit weights, vLLM 0.35:

| Model runs in | Requests in flight | Accuracy | Latency p50 | Latency p95 | Requests/s | $ per 1,000 |
|---|---|---|---|---|---|---|
| this process | 1 | 63.5% | 0.75 s | 2.5 s | 1.03 | 0.16 |
| this process | 8 | 63.5% | 7.8 s | 17.0 s | 0.90 | 0.19 |
| vLLM | 1 | 62.0% | 0.27 s | 0.83 s | 3.02 | 0.055 |
| vLLM | 8 | 62.5% | 0.30 s | 0.88 s | 21.2 | 0.008 |
| vLLM | 32 | 62.5% | 0.41 s | 1.1 s | 48.9 | 0.003 |

- With 32 requests in flight the GPU answers 49 a second, and the median request still takes 0.4 s. Before, 8 in flight meant waiting 7.8 s.
- Even one request at a time is three times faster than `model.generate`, so not all of the gain is batching.
- The whole dev set through the API with 32 in flight: 71.9% (72.1% when scored offline with the same retry and hint), 54 requests a second, p95 1.0 s, $0.003 per 1,000. The answers differ on a few questions because the two engines do not round alike.
- The price per 1,000 assumes the GPU is kept this busy. At one request a second the same server costs what the first row costs; batching only pays when there is traffic to batch.
- The client and the scoring ran on the same machine as the server, so these are numbers for the server, without a network in between.

What a hosted model would cost for the same traffic, from the average prompt (834 tokens with three sample rows, counted with the Qwen tokenizer) and answer (about 31 tokens), at list prices in December 2026, before any thinking tokens and without prompt caching:

| Model | $ per 1,000 requests |
|---|---|
| this model, one request at a time | 0.16 |
| this model, scored offline in batches of 16 | 0.02 |
| this model, behind vLLM with 32 requests in flight | 0.003 |
| Claude Haiku 5.5 | about 0.10 |
| Claude Sonnet 5.5 | about 2.0 |
| Claude Opus 5.5 | about 4.0 |

The accuracy of the hosted models on Spider was not measured here, so this compares cost only. What it does show: a 1.5B model served one request at a time is not cheaper than the smallest hosted model, and becomes cheaper by a wide margin only with batching and enough traffic to fill the batches.

### The training run

7,623 examples, two epochs, 1,126 steps, 32 minutes on one A40. Validation loss on the held-out training databases was lowest at step 500, near the end of the first epoch (0.198), and drifted up through the second while the training loss kept falling. The saved adapter is the one from step 500, so the second epoch bought nothing.

Two things had to be fixed before the run would fit in 44 GB:

- The loss was computing a score for every vocabulary entry at every position, prompt included. With a vocabulary of about 150,000 that tensor alone took several gigabytes. It is now computed on the answer positions only, which gives the same loss.
- A fixed batch size has to be small enough for the longest schemas and then wastes the GPU on short ones. Batches are now built to a budget of padded tokens: many short examples together, few long ones.

## Tracking experiments

Every training and evaluation run already writes a summary next to its outputs. `text2sql.track` reads those summaries and records them in MLflow: the settings as parameters, the results as metrics, and for a training run the loss and learning rate at every step. Runs are matched by the file they came from, so running it again only adds what is new. Training on a rented GPU needs nothing extra: copy `outputs/` back and record it locally.

```bash
pip install -e ".[track]"
python -m text2sql.track outputs --exclude "smoke*"
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050
```

Options added later (`--retries`, `--hints`, `--sample-rows`) are filled in with the values earlier runs effectively used, so every run can be compared on the same columns.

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
- [x] fine-tuning with LoRA on a rented GPU
- [x] error analysis
- [x] retry with the database error, with a hint from the schema
- [x] sample rows in the prompt
- [x] experiments tracked in MLflow
- [x] quantisation, speed and quality compared
- [x] serving, and a cost comparison with a large hosted model
- [x] batching requests in the server (vLLM)
- [x] the final number, read once on the test set
