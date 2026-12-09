"""Test a two-seed probability average on matched OOF GRU predictions."""
import csv
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.evaluate import aligned_log_loss, append_experiment, paired_bootstrap, regenerate_numbers

results = ROOT / "results"
records = list(csv.DictReader((results / "experiments.csv").open()))
parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="full")
args = parser.parse_args()


def latest(folds: str, seed: int) -> dict:
    matching = [row for row in records if row["stage"] == "model_screen" and row["model"] == "gru" and row["folds"] in {folds, "0-4"} and row["seeds"] == str(seed) and json.loads(row["config_json"])["epochs"] == 6 and json.loads(row["config_json"]).get("feature_variant", "full") == args.variant]
    for row in reversed(matching):
        frame = pd.read_csv(ROOT / row["artifact"])
        if "target" in frame and any(column.startswith("prob_") for column in frame):
            return row
    raise ValueError(f"No probability artifact for folds {folds}, seed {seed}.")


def evaluate(folds: str, run_id: str) -> dict:
    first, second = latest(folds, 2210), latest(folds, 2211)
    left = pd.read_csv(ROOT / first["artifact"])
    right = pd.read_csv(ROOT / second["artifact"])
    wanted = [int(value) for value in folds.split(",")]
    left = left[left["fold"].isin(wanted)].reset_index(drop=True)
    right = right[right["fold"].isin(wanted)].reset_index(drop=True)
    keys = ["fold", "sequence_id", "prefix_length", "sample_order", "target"]
    if not left[keys].equals(right[keys]):
        raise ValueError("The seeds do not have identical validation prefixes and targets.")
    columns = [column for column in left if column.startswith("prob_")]
    if columns != [column for column in right if column.startswith("prob_")]:
        raise ValueError("Class probability columns differ.")
    classes = [column.removeprefix("prob_") for column in columns]
    probability = (left[columns].to_numpy() + right[columns].to_numpy()) / 2
    losses = aligned_log_loss(probability, left["target"].to_numpy(), classes)
    candidate = left[["fold", "sequence_id", "prefix_length", "sample_order"]].copy()
    candidate["loss"] = losses
    comparison = paired_bootstrap(candidate, left)
    output = results / "runs" / f"{run_id}_oof.csv"
    candidate.to_csv(output, index=False)
    append_experiment(results / "experiments.csv", {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "seed_average",
        "model": "gru",
        "folds": folds,
        "seeds": "2210,2211",
        "control_run": first["run_id"],
        "cv_logloss": losses.mean(),
        "paired_improvement": comparison["improvement"],
        "paired_se": comparison["paired_bootstrap_se"],
        "verdict": "passes" if comparison["clears_practical_bar"] and comparison["clears_uncertainty_bar"] else "reject",
        "reason": "Two-seed mean probabilities vs same-seed single GRU",
        "artifact": str(output.relative_to(ROOT)),
        "config_json": json.dumps({"seed_runs": [first["run_id"], second["run_id"]], "paired": comparison}),
    })
    regenerate_numbers(results / "experiments.csv", results / "numbers.json", results / "eda_summary.json", results / "test_looks.csv")
    return comparison


stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
screen = evaluate("0,1", f"AVG-gru-{args.variant}-screen-{stamp}")
print("screen", screen)
if screen["clears_practical_bar"] and screen["clears_uncertainty_bar"]:
    print("confirmation", evaluate("2,3,4", f"AVG-gru-{args.variant}-confirm-{stamp}"))
