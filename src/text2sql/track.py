"""Record finished runs in MLflow, from the summaries they wrote.

Usage: python -m text2sql.track outputs --exclude "smoke*"
"""
from __future__ import annotations

import argparse
import fnmatch
import json
from dataclasses import dataclass, field
from pathlib import Path

METRICS = {"accuracy", "wrong_result", "did_not_run", "best_val_loss", "seconds", "model_gb", "peak_gpu_gb"}
STEP_METRICS = ("train_loss", "val_loss", "lr")
# options added later; runs from before them used these values
DEFAULTS = {"eval": {"retries": 0, "hints": False, "sample_rows": 0, "quantize": "none"}, "train": {"sample_rows": 0}}


@dataclass
class Run:
    name: str
    kind: str
    source: str
    params: dict[str, str]
    metrics: dict[str, float]
    steps: list[dict] = field(default_factory=list)


def split_summary(summary: dict) -> tuple[dict[str, str], dict[str, float]]:
    params, metrics = {}, {}
    for key, value in summary.items():
        if key in METRICS and isinstance(value, int | float):
            metrics[key] = float(value)
        else:
            params[key] = "none" if value is None else str(value)
    return params, metrics


def find_runs(outputs: Path, exclude: list[str] = ()) -> list[Run]:
    runs = []
    for path in sorted(outputs.glob("*.summary.json")):
        name = path.name.removesuffix(".summary.json")
        params, metrics = split_summary(DEFAULTS["eval"] | json.loads(path.read_text()))
        runs.append(Run(name, "eval", str(path), params, metrics))
    for path in sorted(outputs.glob("*/train_summary.json")):
        name = path.parent.name
        params, metrics = split_summary(DEFAULTS["train"] | json.loads(path.read_text()))
        log = path.parent / "train_log.jsonl"
        steps = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        runs.append(Run(name, "train", str(path), params, metrics, steps))
    return [r for r in runs if not any(fnmatch.fnmatch(r.name, p) for p in exclude)]


def record(runs: list[Run], tracking_uri: str, experiment: str) -> int:
    import mlflow
    from mlflow.entities import Metric

    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(experiment)
    client = mlflow.MlflowClient()
    known = {r.data.tags.get("source") for r in client.search_runs([exp.experiment_id], max_results=10_000)}
    added = 0
    for run in runs:
        if run.source in known:
            continue
        with mlflow.start_run(run_name=run.name, tags={"source": run.source, "kind": run.kind}) as active:
            mlflow.log_params(run.params)
            mlflow.log_metrics(run.metrics)
            history = [
                Metric(key, float(row[key]), 0, row["step"]) for row in run.steps for key in STEP_METRICS if key in row
            ]
            for i in range(0, len(history), 1000):
                client.log_batch(active.info.run_id, metrics=history[i : i + 1000])
        added += 1
    return added


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("outputs", type=Path)
    p.add_argument("--exclude", action="append", default=[], help="skip runs whose name matches, e.g. 'smoke*'")
    p.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    p.add_argument("--experiment", default="text2sql")
    args = p.parse_args()

    runs = find_runs(args.outputs, args.exclude)
    added = record(runs, args.tracking_uri, args.experiment)
    print(f"{added} new runs recorded, {len(runs) - added} already there")


if __name__ == "__main__":
    main()
