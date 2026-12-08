#!/usr/bin/env python3
"""Reproduce EventFlow results from data/ with one explicit command per stage.

The final-score command is intentionally the only code path that opens
eventflow_test_labels.csv. It records the declared reason before scoring.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
# Keep plotting caches inside the project in restricted environments.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "mplcache"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from eventflow.data import EVENT, NUMERIC, classical_features, load_test_prefixes, load_train, prefix_lengths, split_sequences
from eventflow.evaluate import (
    append_experiment,
    cross_validate_baseline,
    cross_validate_deep,
    paired_bootstrap,
    regenerate_numbers,
    shuffled_group_folds,
    train_deep_fold,
    train_final_and_predict,
)


RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def ensure_directories() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    (ROOT / "predictions").mkdir(exist_ok=True)
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)


def regenerate_report_numbers() -> None:
    regenerate_numbers(
        RESULTS / "experiments.csv",
        RESULTS / "numbers.json",
        RESULTS / "eda_summary.json",
        RESULTS / "test_looks.csv",
    )


def next_run_id(prefix: str) -> str:
    existing = list(csv.DictReader((RESULTS / "experiments.csv").open())) if (RESULTS / "experiments.csv").exists() else []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{len(existing) + 1:03d}"


def run_eda(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Make only decision-relevant EDA figures and a slide-ready summary."""
    ensure_directories()
    train_lengths = train.groupby("sequence_id").size()
    test_lengths = test.groupby("sequence_id").size()
    ordered_train = train.sort_values(["sequence_id", "event_index"])
    ordered_test = test.sort_values(["sequence_id", "event_index"])
    train_gaps = ordered_train.groupby("sequence_id")["timestamp"].diff().dropna()
    test_gaps = ordered_test.groupby("sequence_id")["timestamp"].diff().dropna()
    missing = train[NUMERIC].isna().mean().sort_values(ascending=False)
    summary = {
        "train_sequences": int(train_lengths.size),
        "test_sequences": int(test_lengths.size),
        "train_length": train_lengths.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_dict(),
        "test_prefix_length": test_lengths.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_dict(),
        "classes": int(train[EVENT].nunique()),
        "class_fraction": train[EVENT].value_counts(normalize=True).round(5).to_dict(),
        "gap_median_train": float(train_gaps.median()),
        "gap_median_test": float(test_gaps.median()),
        "missing_fraction": missing.round(5).to_dict(),
    }
    (RESULTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(7.2, 4.1))
    bins = np.arange(85, 256, 5)
    axis.hist(train_lengths, bins=bins, alpha=0.72, label="training complete histories")
    axis.hist(test_lengths, bins=bins, alpha=0.72, label="test observed prefixes")
    axis.set(xlabel="observed events per system", ylabel="systems", title="Test prefixes are shorter than complete training histories")
    axis.legend(frameon=True)
    figure.tight_layout()
    figure.savefig(FIGURES / "eda_prefix_lengths.png", dpi=180)
    plt.close(figure)

    event_share = train[EVENT].value_counts(normalize=True).sort_values()
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    axis.barh(event_share.index, event_share.values, color="#3b82b6")
    axis.set(xlabel="share of training events", title="Event classes are imbalanced: calibrate probabilities")
    figure.tight_layout()
    figure.savefig(FIGURES / "eda_class_balance.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.1, 3.8))
    axes[0].hist(np.log1p(train_gaps), bins=50, alpha=0.7, label="train")
    axes[0].hist(np.log1p(test_gaps), bins=50, alpha=0.6, label="test")
    axes[0].set(xlabel="log(1 + time gap)", ylabel="events", title="Gap distributions match")
    axes[0].legend()
    axes[1].barh(missing.index, missing.values, color="#d98c3f")
    axes[1].set(xlabel="missing fraction", title="Sensor missingness is modest")
    figure.tight_layout()
    figure.savefig(FIGURES / "eda_gaps_missingness.png", dpi=180)
    plt.close(figure)
    regenerate_report_numbers()
    print("EDA complete: results/eda_summary.json and results/figures/eda_*.png")


def folds_from_argument(value: str) -> list[int] | None:
    return None if value == "all" else [int(item) for item in value.split(",")]


def log_result(
    run_id: str,
    stage: str,
    model: str,
    folds: str,
    seed: int,
    context: str,
    features: str,
    score,
    oof: pd.DataFrame,
    reason: str,
    config: dict[str, object],
    paired: dict[str, object] | None = None,
    control_run: str = "",
) -> None:
    artifact = RESULTS / "runs" / f"{run_id}_oof.csv"
    oof.to_csv(artifact, index=False)
    cutoff = oof["prefix_length"].to_numpy()
    run_config = {**config, "cutoff_histogram": pd.Series(cutoff).value_counts().sort_index().to_dict()}
    append_experiment(
        RESULTS / "experiments.csv",
        {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": stage,
            "model": model,
            "folds": folds,
            "seeds": str(seed),
            "context": context,
            "features": features,
            "cv_logloss": f"{score.log_loss:.5f}",
            "cv_se": f"{score.bootstrap_se:.5f}",
            "control_run": control_run,
            "paired_improvement": "" if paired is None else f"{paired['improvement']:.5f}",
            "paired_se": "" if paired is None else f"{paired['paired_bootstrap_se']:.5f}",
            "cutoff_median": f"{np.median(cutoff):.1f}",
            "cutoff_p90": f"{np.percentile(cutoff, 90):.1f}",
            "verdict": "adopt_screen" if paired and paired["clears_practical_bar"] and paired["clears_uncertainty_bar"] else "measured",
            "reason": reason,
            "artifact": str(artifact.relative_to(ROOT)),
            "config_json": json.dumps(run_config, sort_keys=True),
        },
    )
    regenerate_report_numbers()


def run_baselines(train: pd.DataFrame, lengths: np.ndarray, folds: list[int] | None, seeds: list[int], selected_models: list[str] | None = None) -> None:
    models = [
        ("E001", "uniform", "none", "none"),
        ("E002", "transition", "1", "last event"),
        ("E003", "template_logistic", "1", "current event, metadata and sensors"),
        ("E004", "history_logistic", "12", "last 12 events, recent gaps, current metadata and sensor deltas"),
    ]
    if selected_models is not None:
        if "history_logistic" in selected_models and "template_logistic" not in selected_models:
            raise ValueError("The history model requires the template control in the same run.")
        if set(selected_models) - {model for _, model, _, _ in models}:
            raise ValueError("Unknown baseline model requested.")
        models = [entry for entry in models if entry[1] in selected_models]
    outputs: dict[tuple[str, int], tuple[object, list[dict[str, float]], pd.DataFrame]] = {}
    for _, model, _, _ in models:
        for seed in seeds:
            outputs[(model, seed)] = cross_validate_baseline(train, lengths, model, folds=folds, model_seed=seed)
    noise_by_model = {
        model: (float(np.std([outputs[(model, seed)][0].log_loss for seed in seeds], ddof=1)) if len(seeds) > 1 else None)
        for _, model, _, _ in models
    }
    control_ids: dict[int, str] = {}
    for _, model, context, features in models:
        for seed in seeds:
            score, detail, oof = outputs[(model, seed)]
            paired = paired_bootstrap(oof, outputs[("template_logistic", seed)][2], seed) if model == "history_logistic" else None
            run_id = next_run_id(f"V-{model}-s{seed}")
            log_result(
                run_id,
                "validation",
                model,
                "0-4" if folds is None else ",".join(map(str, folds)),
                seed,
                context,
                features,
                score,
                oof,
                "baseline harness check" if model != "history_logistic" else "classical causal-history candidate vs same-seed template control",
                {"fold_detail": detail, "samples": score.examples, "seed_noise_sd": noise_by_model[model], "all_seeds": seeds},
                paired,
                control_ids.get(seed, ""),
            )
            if model == "template_logistic":
                control_ids[seed] = run_id
            suffix = "" if paired is None else f"; paired gain {paired['improvement']:.4f} ± {paired['paired_bootstrap_se']:.4f}"
            print(f"{model:18s} seed {seed} log loss {score.log_loss:.4f} ± {score.bootstrap_se:.4f}{suffix}")
        print(f"{model:18s} seed-noise SD: {noise_by_model[model] if noise_by_model[model] is not None else 'needs a second seed'}")


def history_control(folds: str, seed: int) -> tuple[str, pd.DataFrame]:
    rows = list(csv.DictReader((RESULTS / "experiments.csv").open()))
    matches = [
        row
        for row in rows
        if row["model"] == "history_logistic" and row["folds"] == folds and row["seeds"] == str(seed) and row["timestamp"] >= "2026-12-07T18:55:00"
    ]
    if not matches:
        raise FileNotFoundError(f"No history-logistic control for folds={folds}, seed={seed}.")
    control = matches[-1]
    return control["run_id"], pd.read_csv(ROOT / control["artifact"])


def run_deep(
    train: pd.DataFrame,
    lengths: np.ndarray,
    model_name: str,
    folds: list[int] | None,
    epochs: int,
    seeds: list[int],
) -> None:
    fold_text = "0-4" if folds is None else ",".join(map(str, folds))
    outputs = {
        seed: cross_validate_deep(train, lengths, model_name, folds=folds, model_seed=seed, epochs=epochs)
        for seed in seeds
    }
    noise = float(np.std([outputs[seed][0].log_loss for seed in seeds], ddof=1)) if len(seeds) > 1 else None
    for seed in seeds:
        score, detail, oof = outputs[seed]
        control_id, control_oof = history_control(fold_text, seed)
        paired = paired_bootstrap(oof, control_oof, seed)
        run_id = next_run_id(f"D-{model_name}-s{seed}")
        log_result(
            run_id,
            "model_screen",
            model_name,
            fold_text,
            seed,
            "64",
            "event, metadata, sensors, missingness, gaps",
            score,
            oof,
            "deep candidate vs same-seed frozen classical control",
            {"fold_detail": detail, "epochs": epochs, "seed_noise_sd": noise, "all_seeds": seeds, "split_seed": 2210, "sampling_seed": 2210, "inner_split": "10% of outer training systems for epoch selection, followed by refit on all outer training systems", "learning_rate": 0.002, "weight_decay": 0.0001, "batch_size": 192, "optimizer": "AdamW", "schedule": "cosine", "gradient_clip": 1.0, "embedding_dim": 12, "gru_hidden_size": 96, "transformer_heads": 4, "transformer_layers": 2, "dropout": 0.15},
            paired,
            control_id,
        )
        print(f"{model_name:18s} seed {seed} log loss {score.log_loss:.4f} ± {score.bootstrap_se:.4f}; paired gain {paired['improvement']:.4f} ± {paired['paired_bootstrap_se']:.4f}")
    print(f"{model_name:18s} seed-noise SD: {noise if noise is not None else 'needs a second seed'}")


def final_train(train: pd.DataFrame, test: pd.DataFrame, lengths: np.ndarray, model_name: str, epochs: int) -> None:
    probabilities, detail = train_final_and_predict(train, test, lengths, model_name, 2210, epochs)
    output = ROOT / "predictions" / "final_probabilities.csv"
    probabilities.to_csv(output, index=False)
    run_id = next_run_id(f"F-{model_name}")
    metadata = {"run_id": run_id, "model": model_name, "epochs": epochs, **detail}
    (ROOT / "predictions" / "final_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    append_experiment(RESULTS / "experiments.csv", {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": "final_train", "model": model_name, "folds": "all", "seeds": "2210", "context": "64", "features": "event, metadata, sensors, missingness, gaps", "verdict": "prediction written without test labels", "reason": "frozen model refit", "artifact": "predictions/final_probabilities.csv", "config_json": json.dumps(metadata, sort_keys=True)})
    regenerate_report_numbers()
    print(f"Wrote {output.relative_to(ROOT)} without reading test labels.")


def final_score(reason: str, score_kind: str, data_dir: Path) -> None:
    """The sole intentional reader of supplied test labels; logs before access."""
    if not reason.strip():
        raise ValueError("A reason must be declared before a test-label score.")
    prediction_path = ROOT / "predictions" / "final_probabilities.csv"
    if not prediction_path.exists():
        raise FileNotFoundError("Run final-train before final-score.")
    looks = list(csv.DictReader((RESULTS / "test_looks.csv").open())) if (RESULTS / "test_looks.csv").exists() else []
    if score_kind not in {"sanity", "final"}:
        raise ValueError("score_kind must be sanity or final.")
    if any(row.get("score_kind") == score_kind for row in looks):
        raise RuntimeError(f"The {score_kind} test score has already been used; score budget is exhausted.")
    if score_kind == "final" and not any(row.get("score_kind") == "sanity" for row in looks):
        raise RuntimeError("Run the predeclared sanity score before the one final score.")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    prediction_hash = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    metadata = json.loads((ROOT / "predictions" / "final_metadata.json").read_text())
    with (RESULTS / "test_looks.csv").open("a", newline="") as handle:
        csv.writer(handle).writerow([timestamp, score_kind, reason, "python run.py final-score", metadata["run_id"], prediction_hash, "pending"])
    probabilities = pd.read_csv(prediction_path)
    if probabilities["sequence_id"].duplicated().any():
        raise ValueError("Prediction sequence ids must be unique.")
    classes = [column for column in probabilities.columns if column != "sequence_id"]
    matrix = probabilities[classes].to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Predictions must be finite, nonnegative distributions summing to one.")
    labels = pd.read_csv(data_dir / "eventflow_test_labels.csv")
    if labels["sequence_id"].duplicated().any() or set(labels["sequence_id"]) != set(probabilities["sequence_id"]):
        raise ValueError("Predictions and test labels must have exactly the same unique sequence ids.")
    if set(labels["next_event"]) - set(classes):
        raise ValueError("Prediction columns are missing one or more test event classes.")
    merged = labels.merge(probabilities, on="sequence_id", validate="one_to_one")
    lookup = {name: index for index, name in enumerate(classes)}
    matrix = merged[classes].to_numpy()
    loss = -np.log(np.clip(matrix[np.arange(len(merged)), [lookup[x] for x in merged["next_event"]]], 1e-12, 1.0)).mean()
    log = pd.read_csv(RESULTS / "test_looks.csv")
    log.loc[log.index[-1], "result"] = f"log_loss={loss:.5f}"
    log.to_csv(RESULTS / "test_looks.csv", index=False)
    regenerate_report_numbers()
    print(f"{score_kind.upper()} test log loss: {loss:.5f}")


def run_generation(data_dir: Path, epochs: int) -> None:
    from eventflow.generation import run

    result = run(data_dir, RESULTS, epochs=epochs)
    run_id = next_run_id("GEN-event-gru")
    immutable_artifact = RESULTS / "runs" / f"{run_id}.json"
    immutable_artifact.write_text(json.dumps(result, indent=2) + "\n")
    append_experiment(
        RESULTS / "experiments.csv",
        {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "generation",
            "model": "event-only GRU",
            "seeds": "2210",
            "context": "90 observed events; 20 sampled events",
            "features": "event identity",
            "verdict": "measured",
            "reason": "held-out sampled rollouts and simple reference generators",
            "artifact": str(immutable_artifact.relative_to(ROOT)),
            "config_json": json.dumps(result, sort_keys=True),
        },
    )
    regenerate_report_numbers()


def run_analyses(train: pd.DataFrame, lengths: np.ndarray) -> None:
    from eventflow.analysis import run

    result = run(train, lengths, RESULTS)
    run_id = next_run_id("ANALYSIS-classical")
    immutable_artifact = RESULTS / "runs" / f"{run_id}.json"
    immutable_artifact.write_text(json.dumps(result, indent=2) + "\n")
    append_experiment(
        RESULTS / "experiments.csv",
        {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "ablation_and_error",
            "model": "history_logistic",
            "folds": "2",
            "seeds": "2210",
            "context": "12",
            "features": "one-factor feature changes",
            "cv_logloss": result["ablations"]["full"]["log_loss"],
            "verdict": "analysis",
            "reason": "single confirmation fold; interpret as exploratory",
            "artifact": str(immutable_artifact.relative_to(ROOT)),
            "config_json": json.dumps(result, sort_keys=True),
        },
    )
    regenerate_report_numbers()


def run_deep_analysis(train: pd.DataFrame, lengths: np.ndarray, epochs: int) -> None:
    """Measure fixed-model GRU input interventions on one held-out fold."""
    sequences = split_sequences(train)
    ids = list(sequences)
    training_indices, valid_indices = shuffled_group_folds(ids, 5, 2210)[2]
    training = {ids[index]: sequences[ids[index]] for index in training_indices}
    validation = {ids[index]: sequences[ids[index]] for index in valid_indices}
    score, detail = train_deep_fold("gru", training, validation, lengths, 2, 2210, 2210, epochs=epochs, interventions=True)
    run_id = next_run_id("ANALYSIS-gru")
    result = {
        "run_id": run_id,
        "scope": "One held-out fold; fixed-model inference interventions without retraining. Zeroed numerical channels set means and not-missing indicators; zeroed time gap can be outside training support. One-event input retains the last gap and absolute position. Not retrained ablations.",
        "log_loss": score.log_loss,
        "bootstrap_se": score.bootstrap_se,
        "interventions": detail["interventions"],
        "per_class": detail["per_class"],
        "by_length": detail["by_length"],
        "confused_pairs": detail["confused_pairs"],
        "best_epoch": detail["best_epoch"],
    }
    (RESULTS / "gru_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    immutable_artifact = RESULTS / "runs" / f"{run_id}.json"
    immutable_artifact.write_text(json.dumps(result, indent=2) + "\n")
    append_experiment(RESULTS / "experiments.csv", {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": "sensitivity_and_error", "model": "gru", "folds": "2", "seeds": "2210", "context": "64", "features": "fixed-model input interventions", "cv_logloss": score.log_loss, "cv_se": score.bootstrap_se, "verdict": "analysis", "reason": "Single-fold inference sensitivity, not retraining ablation", "artifact": str(immutable_artifact.relative_to(ROOT)), "config_json": json.dumps(result, sort_keys=True)})
    regenerate_report_numbers()


def run_gru_ablation(train: pd.DataFrame, lengths: np.ndarray, epochs: int, variant: str) -> None:
    """Retrain one GRU with a single input change on confirmation fold 2."""
    if variant not in {"remove_numeric", "remove_time_gap", "context_1", "context_4"}:
        raise ValueError(f"Unknown GRU ablation: {variant}")
    rows = list(csv.DictReader((RESULTS / "experiments.csv").open()))
    controls = [row for row in rows if row["stage"] == "model_screen" and row["model"] == "gru" and row["folds"] == "2,3,4" and row["seeds"] == "2210" and json.loads(row["config_json"])["epochs"] == epochs]
    if not controls:
        raise ValueError("A same-configuration confirmation control must exist before ablation.")
    control = controls[-1]
    control_oof = pd.read_csv(ROOT / control["artifact"])
    control_oof = control_oof[control_oof["fold"] == 2].reset_index(drop=True)
    sequences = split_sequences(train)
    ids = list(sequences)
    train_idx, valid_idx = shuffled_group_folds(ids, 5, 2210)[2]
    training = {ids[index]: sequences[ids[index]] for index in train_idx}
    validation = {ids[index]: sequences[ids[index]] for index in valid_idx}
    context = {"context_1": 1, "context_4": 4}.get(variant, 64)
    feature_variant = "full" if variant in {"context_1", "context_4"} else variant
    score, detail = train_deep_fold("gru", training, validation, lengths, 2, 2210, 2210, context=context, epochs=epochs, feature_variant=feature_variant)
    samples = detail["samples"]
    oof = pd.DataFrame({"sequence_id": [sid for sid, _ in samples], "prefix_length": [length for _, length in samples], "sample_order": np.arange(len(samples)), "loss": detail["losses"]})
    paired = paired_bootstrap(oof, control_oof)
    run_id = next_run_id(f"ABL-gru-{variant}")
    log_result(run_id, "retrained_ablation", "gru", "2", 2210, str(context), variant, score, oof, "single-factor retrained ablation on one held-out fold", {"epochs": epochs, "feature_variant": feature_variant, "paired": paired}, paired, control["run_id"])
    print(f"{variant}: loss {score.log_loss:.4f}; candidate-minus-full {-paired['improvement']:.4f} ± {paired['paired_bootstrap_se']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["eda", "baselines", "deep", "analyses", "deep-analysis", "gru-ablation", "generation", "final-train", "final-score", "all"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", default="all", help="all or comma-separated fold ids, for example 0,1")
    parser.add_argument("--model", choices=["history_logistic", "gru", "transformer"], default="gru")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", default="2210,2211", help="comma-separated model seeds for the seed-noise check")
    parser.add_argument("--models", default="all", help="all or comma-separated baseline names")
    parser.add_argument("--reason", default="")
    parser.add_argument("--score-kind", default="")
    parser.add_argument("--variant", default="")
    args = parser.parse_args()
    ensure_directories()
    if args.command == "final-score":
        final_score(args.reason, args.score_kind, args.data_dir)
        return
    if args.command == "generation":
        run_generation(args.data_dir, args.epochs)
        return
    train = load_train(args.data_dir)
    test = load_test_prefixes(args.data_dir)
    lengths = prefix_lengths(test)
    if args.command == "eda":
        run_eda(train, test)
    elif args.command == "baselines":
        run_baselines(train, lengths, folds_from_argument(args.folds), [int(seed) for seed in args.seeds.split(",")], None if args.models == "all" else args.models.split(","))
    elif args.command == "deep":
        if args.model == "history_logistic":
            raise ValueError("The deep command requires --model gru or --model transformer.")
        run_deep(train, lengths, args.model, folds_from_argument(args.folds), args.epochs, [int(seed) for seed in args.seeds.split(",")])
    elif args.command == "analyses":
        run_analyses(train, lengths)
    elif args.command == "deep-analysis":
        run_deep_analysis(train, lengths, args.epochs)
    elif args.command == "gru-ablation":
        run_gru_ablation(train, lengths, args.epochs, args.variant)
    elif args.command == "final-train":
        final_train(train, test, lengths, args.model, args.epochs)
    elif args.command == "all":
        run_eda(train, test)
        run_baselines(train, lengths, None, [int(seed) for seed in args.seeds.split(",")])
        run_deep(train, lengths, "gru", None, args.epochs, [int(seed) for seed in args.seeds.split(",")])
        run_deep(train, lengths, "transformer", None, args.epochs, [int(seed) for seed in args.seeds.split(",")])
        run_analyses(train, lengths)
        run_generation(args.data_dir, 5)
        if args.model == "gru":
            run_deep_analysis(train, lengths, args.epochs)
        final_train(train, test, lengths, args.model, args.epochs)


if __name__ == "__main__":
    main()
