"""Controlled classical-model ablations and held-out error summaries."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eventflow.data import classical_features, next_targets, sample_prefixes, split_sequences
from eventflow.evaluate import aligned_log_loss, history_feature_columns, logistic_pipeline, paired_bootstrap, shuffled_group_folds


def run(train: pd.DataFrame, test_lengths: np.ndarray, output_dir: Path, seed: int = 2210) -> dict:
    """Use confirmation fold 2, with identical samples for each ablation."""
    sequences = split_sequences(train)
    ids = list(sequences)
    train_idx, valid_idx = shuffled_group_folds(ids, 5, 2210)[2]
    training = {ids[index]: sequences[ids[index]] for index in train_idx}
    validation = {ids[index]: sequences[ids[index]] for index in valid_idx}
    train_samples = sample_prefixes(training, test_lengths, len(training) * 8, 2212)
    valid_samples = sample_prefixes(validation, test_lengths, len(test_lengths) * 4, 2312, repeat_observed_lengths=True)
    x_train = classical_features(training, train_samples, context=12)
    x_valid = classical_features(validation, valid_samples, context=12)
    y_train = next_targets(training, train_samples)
    y_valid = next_targets(validation, valid_samples)

    variants = {
        "full": [],
        "remove_sensors": [c for c in x_train if c.startswith(("current_", "delta_", "missing_")) and c not in {"current_subsystem", "current_severity", "current_shift_code", "current_operator_group", "current_device_family", "current_firmware_channel"}],
        "remove_time_gaps": [c for c in x_train if c.startswith("gap_lag_")],
        "context_1": [f"event_lag_{lag}" for lag in range(1, 12)],
        "context_4": [f"event_lag_{lag}" for lag in range(4, 12)],
        "remove_sensor_deltas": [c for c in x_train if c.startswith("delta_")],
        "remove_intercept": [],
    }
    records = {}
    loss_tables = {}
    full_probabilities = None
    full_classes = None
    for name, excluded in variants.items():
        columns = [column for column in x_train if column not in excluded]
        cat, num = history_feature_columns(x_train[columns])
        model = logistic_pipeline(cat, num, seed + 2, c=0.7)
        if name == "remove_intercept":
            model.set_params(model__fit_intercept=False)
        model.fit(x_train[columns], y_train)
        probabilities = model.predict_proba(x_valid[columns])
        classes = model.named_steps["model"].classes_.tolist()
        losses = aligned_log_loss(probabilities, y_valid, classes)
        table = pd.DataFrame({"sequence_id": [sid for sid, _ in valid_samples], "prefix_length": [length for _, length in valid_samples], "sample_order": np.arange(len(valid_samples)), "loss": losses})
        loss_tables[name] = table
        records[name] = {"log_loss": float(losses.mean()), "removed_columns": excluded}
        if name == "full":
            full_probabilities = probabilities
            full_classes = classes
        else:
            records[name]["comparison_to_full"] = paired_bootstrap(table, loss_tables["full"])
        print(f"analysis {name}: {losses.mean():.4f}", flush=True)

    predicted = np.asarray(full_classes)[full_probabilities.argmax(axis=1)]
    errors = pd.DataFrame({"target": y_valid, "predicted": predicted, "loss": loss_tables["full"]["loss"], "prefix_length": [length for _, length in valid_samples]})
    class_table = errors.groupby("target").agg(count=("loss", "size"), log_loss=("loss", "mean"))
    class_table["accuracy"] = errors.assign(correct=errors.target.eq(errors.predicted)).groupby("target")["correct"].mean()
    errors["length_bucket"] = pd.cut(errors.prefix_length, bins=[89, 119, 149, 179, 220], include_lowest=True)
    by_length = errors.groupby("length_bucket", observed=True).agg(count=("loss", "size"), log_loss=("loss", "mean"))
    confusions = errors.loc[errors.target != errors.predicted].groupby(["target", "predicted"]).size().sort_values(ascending=False).head(10)
    result = {
        "run_id": "ANALYSIS-classical-fold2-seed2210",
        "fold": 2,
        "seed": seed,
        "sequences": len(set(sid for sid, _ in valid_samples)),
        "examples": len(valid_samples),
        "ablations": records,
        "per_class": class_table.reset_index().to_dict("records"),
        "by_length": [{"range": str(index), **row.to_dict()} for index, row in by_length.iterrows()],
        "confused_pairs": [{"true": index[0], "predicted": index[1], "count": int(count)} for index, count in confusions.items()],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    errors.to_csv(output_dir / "analysis_errors.csv", index=False)
    figure, axis = plt.subplots(figsize=(7.5, 4))
    labels = {"full": "Full model", "remove_sensors": "Remove all numeric readings", "remove_time_gaps": "Remove time gaps", "context_1": "Remove earlier event identities", "context_4": "Remove identities older than four events", "remove_sensor_deltas": "Remove sensor differences", "remove_intercept": "Remove classifier intercept"}
    axis.barh([labels[name] for name in records], [records[name]["log_loss"] for name in records], color="#3b82b6")
    axis.set(xlabel="held-out log loss (lower is better)", title="Controlled feature ablations, one held-out fold")
    figure.tight_layout()
    (output_dir / "figures").mkdir(exist_ok=True)
    figure.savefig(output_dir / "figures" / "ablations.png", dpi=180)
    plt.close(figure)
    return result
