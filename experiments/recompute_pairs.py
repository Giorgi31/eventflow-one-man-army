"""Recompute the report's paired model-selection comparisons from OOF losses."""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.evaluate import append_experiment, paired_bootstrap, regenerate_numbers

results = ROOT / "results"
with (results / "experiments.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))


def find(model, variant, epochs, folds, seed=2210):
    candidates = []
    for row in rows:
        if row["stage"] != "model_screen" or row["model"] != model or row["seeds"] != str(seed):
            continue
        config = json.loads(row["config_json"])
        if config.get("feature_variant", "full") == variant and config["epochs"] == epochs and row["folds"] in {folds, "0-4"}:
            candidates.append(row)
    if not candidates:
        raise ValueError(f"Missing {model}/{variant}/{epochs}/{folds}/{seed} OOF run")
    return candidates[-1]


def paired(candidate, control, fold_numbers, label):
    left = pd.read_csv(ROOT / candidate["artifact"])
    right = pd.read_csv(ROOT / control["artifact"])
    left = left[left["fold"].isin(fold_numbers)].reset_index(drop=True)
    right = right[right["fold"].isin(fold_numbers)].reset_index(drop=True)
    result = paired_bootstrap(left, right)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    append_experiment(results / "experiments.csv", {
        "run_id": f"REPRO-{label}-{stamp}", "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "recomputed_pair", "model": candidate["model"], "folds": ",".join(map(str, fold_numbers)),
        "seeds": candidate["seeds"], "control_run": control["run_id"],
        "paired_improvement": result["improvement"], "paired_se": result["paired_bootstrap_se"],
        "verdict": "measured", "reason": "Recomputed from matched OOF losses", "artifact": candidate["artifact"],
        "config_json": json.dumps({"candidate_run": candidate["run_id"], "paired": result}),
    })
    print(label, result)


for folds, ids in (("0,1", [0, 1]), ("2,3,4", [2, 3, 4])):
    full = find("gru", "full", 6, folds)
    reduced = find("gru", "remove_numeric_and_time", 6, folds)
    transformer = find("transformer", "full", 6, folds)
    paired(reduced, full, ids, f"reduced-vs-full-{folds.replace(',', '-')}")
    paired(reduced, transformer, ids, f"reduced-vs-transformer-{folds.replace(',', '-')}")
    for seed in (2210, 2211):
        paired(find("gru", "full", 6, folds, seed), find("transformer", "full", 6, folds, seed), ids, f"full-gru-vs-transformer-{folds.replace(',', '-')}-s{seed}")
for variant in ("remove_numeric", "remove_time_gap"):
    paired(find("gru", variant, 6, "0,1"), find("gru", "full", 6, "0,1"), [0, 1], f"{variant}-screen")
for variant in ("full", "remove_numeric_and_time"):
    paired(find("gru", variant, 12, "0,1"), find("gru", variant, 6, "0,1"), [0, 1], f"{variant}-12-vs-6")
regenerate_numbers(results / "experiments.csv", results / "numbers.json", results / "eda_summary.json", results / "test_looks.csv")
