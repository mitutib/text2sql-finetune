import json

import pytest

from text2sql.track import find_runs, record, split_summary


def test_split_summary_keeps_results_as_metrics_and_settings_as_params():
    params, metrics = split_summary(
        {"accuracy": 0.693, "did_not_run": 100, "model": "m", "adapter": None, "hints": False, "seconds": 271.9}
    )
    assert metrics == {"accuracy": 0.693, "did_not_run": 100.0, "seconds": 271.9}
    assert params == {"model": "m", "adapter": "none", "hints": "False"}


def write_outputs(tmp_path):
    (tmp_path / "lora-dev.summary.json").write_text(json.dumps({"accuracy": 0.5, "retries": 1}))
    (tmp_path / "smoke.summary.json").write_text(json.dumps({"accuracy": 0.1}))
    run = tmp_path / "lora"
    run.mkdir()
    (run / "train_summary.json").write_text(json.dumps({"epochs": 1, "best_val_loss": 0.19}))
    (run / "train_log.jsonl").write_text(
        '{"step": 1, "train_loss": 0.4, "lr": 0.0001}\n{"step": 2, "train_loss": 0.3, "val_loss": 0.2}\n'
    )
    return tmp_path


def test_find_runs_reads_evaluations_and_trainings(tmp_path):
    runs = {r.name: r for r in find_runs(write_outputs(tmp_path), exclude=["smoke*"])}
    assert set(runs) == {"lora-dev", "lora"}
    assert runs["lora-dev"].kind == "eval"
    assert runs["lora-dev"].params == {"retries": "1", "hints": "False", "sample_rows": "0", "quantize": "none"}
    assert runs["lora"].kind == "train" and runs["lora"].metrics == {"best_val_loss": 0.19}
    assert [row["step"] for row in runs["lora"].steps] == [1, 2]


def test_record_is_safe_to_run_twice(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    out = tmp_path / "out"
    out.mkdir()
    runs = find_runs(write_outputs(out))

    assert record(runs, uri, "test") == 3
    assert record(runs, uri, "test") == 0

    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name("test")
    train = next(r for r in client.search_runs([exp.experiment_id]) if r.data.tags["kind"] == "train")
    assert [m.value for m in client.get_metric_history(train.info.run_id, "train_loss")] == [0.4, 0.3]
    assert train.data.metrics["best_val_loss"] == 0.19
