"""Paired out-of-fold comparisons and optional seed averaging."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from eventflow.evaluate import aligned_log_loss, append_experiment, paired_bootstrap, read_records, regenerate_numbers


def _find(rows, root, model, variant, epochs, folds, seed):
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


def _folds(root, row, fold_numbers):
    frame = pd.read_csv(root / row["artifact"])
    return frame[frame["fold"].isin(fold_numbers)].reset_index(drop=True)


def _refresh(results):
    regenerate_numbers(results / "experiments.csv", results / "numbers.json", results / "eda_summary.json", results / "test_looks.csv")


def recompute_pairs(root: Path) -> None:
    """Regenerate recorded same-prefix feature and model comparisons."""
    results = root / "results"
    rows = read_records(results / "experiments.csv")

    def compare(candidate, control, fold_numbers, label):
        result = paired_bootstrap(_folds(root, candidate, fold_numbers), _folds(root, control, fold_numbers), int(candidate["seeds"]))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        append_experiment(results / "experiments.csv", {
            "run_id": f"REPRO-{label}-{stamp}", "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "recomputed_pair", "model": candidate["model"], "folds": ",".join(map(str, fold_numbers)),
            "seeds": candidate["seeds"], "control_run": control["run_id"], "paired_improvement": result["improvement"],
            "paired_se": result["paired_bootstrap_se"], "verdict": "measured", "reason": "Recomputed from matched OOF losses",
            "artifact": candidate["artifact"], "config_json": json.dumps({"candidate_run": candidate["run_id"], "paired": result}),
        })
        print(label, result, flush=True)

    for folds, indices in (("0,1", [0, 1]), ("2,3,4", [2, 3, 4])):
        full = _find(rows, root, "gru", "full", 6, folds, 2210)
        reduced = _find(rows, root, "gru", "remove_numeric_and_time", 6, folds, 2210)
        transformer = _find(rows, root, "transformer", "full", 6, folds, 2210)
        compare(reduced, full, indices, f"reduced-vs-full-{folds.replace(',', '-')}")
        compare(reduced, transformer, indices, f"reduced-vs-transformer-{folds.replace(',', '-')}")
        for seed in (2210, 2211):
            compare(_find(rows, root, "gru", "full", 6, folds, seed), _find(rows, root, "transformer", "full", 6, folds, seed), indices, f"full-gru-vs-transformer-{folds.replace(',', '-')}-s{seed}")
    for variant in ("remove_numeric", "remove_time_gap"):
        compare(_find(rows, root, "gru", variant, 6, "0,1", 2210), _find(rows, root, "gru", "full", 6, "0,1", 2210), [0, 1], f"{variant}-screen")
    for variant in ("full", "remove_numeric_and_time"):
        compare(_find(rows, root, "gru", variant, 12, "0,1", 2210), _find(rows, root, "gru", variant, 6, "0,1", 2210), [0, 1], f"{variant}-12-vs-6")
    _refresh(results)


def seed_average(root: Path, variant: str) -> dict:
    """Screen a two-seed probability mean against the single-seed model."""
    results = root / "results"
    rows = read_records(results / "experiments.csv")

    def evaluate(folds, indices, label):
        first = _find(rows, root, "gru", variant, 6, folds, 2210)
        second = _find(rows, root, "gru", variant, 6, folds, 2211)
        left = _folds(root, first, indices)
        right = _folds(root, second, indices)
        keys = ["fold", "sequence_id", "prefix_length", "sample_order", "target"]
        if not left[keys].equals(right[keys]):
            raise ValueError("Seed OOF prefixes or targets differ.")
        columns = [column for column in left if column.startswith("prob_")]
        if not columns or columns != [column for column in right if column.startswith("prob_")]:
            raise ValueError("Seed OOF class probability columns differ.")
        classes = [column.removeprefix("prob_") for column in columns]
        probabilities = (left[columns].to_numpy() + right[columns].to_numpy()) / 2
        losses = aligned_log_loss(probabilities, left["target"].to_numpy(), classes)
        candidate = left[["fold", "sequence_id", "prefix_length", "sample_order"]].copy()
        candidate["loss"] = losses
        comparison = paired_bootstrap(candidate, left)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"AVG-gru-{variant}-{label}-{stamp}"
        output = results / "runs" / f"{run_id}_oof.csv"
        candidate.to_csv(output, index=False)
        append_experiment(results / "experiments.csv", {
            "run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "seed_average", "model": "gru", "folds": folds, "seeds": "2210,2211",
            "control_run": first["run_id"], "cv_logloss": losses.mean(), "paired_improvement": comparison["improvement"],
            "paired_se": comparison["paired_bootstrap_se"], "verdict": "passes" if comparison["clears_practical_bar"] and comparison["clears_uncertainty_bar"] else "reject",
            "reason": "Two-seed probability mean against same-seed single GRU", "artifact": str(output.relative_to(root)),
            "config_json": json.dumps({"seed_runs": [first["run_id"], second["run_id"]], "paired": comparison}),
        })
        _refresh(results)
        print(label, comparison, flush=True)
        return comparison

    screen = evaluate("0,1", [0, 1], "screen")
    if screen["clears_practical_bar"] and screen["clears_uncertainty_bar"]:
        evaluate("2,3,4", [2, 3, 4], "confirm")
    return screen
