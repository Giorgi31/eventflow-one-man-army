"""Validation, baseline models, and the shared neural training loop."""

from __future__ import annotations

import copy
import csv
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from eventflow.data import (
    CATEGORICAL,
    EVENT,
    NUMERIC,
    SEQUENCE,
    DeepPreprocessor,
    classical_features,
    class_names,
    current_rows,
    next_targets,
    sample_prefixes,
    split_sequences,
    tensor_sequences,
)
from eventflow.models import (
    GRUClassifier,
    PrefixDataset,
    TransformerClassifier,
    collate_prefixes,
)


@dataclass
class Score:
    log_loss: float
    bootstrap_se: float
    examples: int
    sequences: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def device() -> torch.device:
    requested = os.environ.get("EVENTFLOW_DEVICE", "auto")
    if requested != "auto":
        if requested == "cpu":
            return torch.device("cpu")
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        raise ValueError(f"Requested device {requested!r} is unavailable.")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def aligned_log_loss(probabilities: np.ndarray, targets: np.ndarray, classes: list[str]) -> np.ndarray:
    """Per-example multiclass log loss for a known, stable class order."""
    lookup = {name: index for index, name in enumerate(classes)}
    target_index = np.asarray([lookup[target] for target in targets])
    selected = probabilities[np.arange(len(target_index)), target_index]
    return -np.log(np.clip(selected, 1e-12, 1.0))


def score_by_sequence(
    losses: np.ndarray, samples: list[tuple[str, int]], bootstrap_seed: int = 2210
) -> Score:
    """Mean log loss and a bootstrap SE where sequences, not rows, are units."""
    table = pd.DataFrame({"sequence_id": [sid for sid, _ in samples], "loss": losses})
    groups = table.groupby("sequence_id", sort=False)["loss"].agg(["sum", "count"])
    sums = groups["sum"].to_numpy()
    counts = groups["count"].to_numpy()
    rng = np.random.default_rng(bootstrap_seed)
    draws = rng.integers(0, len(groups), size=(1000, len(groups)))
    bootstrap_means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return Score(
        log_loss=float(losses.mean()),
        bootstrap_se=float(bootstrap_means.std(ddof=1)),
        examples=len(losses),
        sequences=len(groups),
    )


def oof_losses(samples: list[tuple[str, int]], losses: np.ndarray, detail: dict[str, object]) -> pd.DataFrame:
    """One loss per fixed validation prefix, retained for paired comparisons."""
    output = pd.DataFrame(
        {
            "sequence_id": [sequence_id for sequence_id, _ in samples],
            "prefix_length": [prefix_length for _, prefix_length in samples],
            "sample_order": np.arange(len(samples)),
            "loss": losses,
        }
    )
    output["target"] = detail["targets"]
    for index, name in enumerate(detail["classes"]):
        output[f"prob_{name}"] = detail["probabilities"][:, index]
    return output


def paired_bootstrap(
    candidate: pd.DataFrame, control: pd.DataFrame, seed: int = 2210
) -> dict[str, float | bool]:
    """Sequence-clustered paired bootstrap for candidate minus control loss.

    Negative deltas favour the candidate. Pairing requires the exact same
    sampled validation prefixes and checks that invariant loudly.
    """
    key = ["sequence_id", "prefix_length", "sample_order"]
    left = candidate.sort_values(key).reset_index(drop=True)
    right = control.sort_values(key).reset_index(drop=True)
    if not left[key].equals(right[key]):
        raise ValueError("Paired comparison received different validation prefixes.")
    paired = left.assign(delta=left["loss"].to_numpy() - right["loss"].to_numpy())
    groups = paired.groupby("sequence_id", sort=False)["delta"].agg(["sum", "count"])
    sums = groups["sum"].to_numpy()
    counts = groups["count"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(2000, len(groups)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    delta = float(sums.sum() / counts.sum())
    standard_error = float(means.std(ddof=1))
    improvement = -delta
    return {
        "candidate_minus_control": delta,
        "improvement": improvement,
        "paired_bootstrap_se": standard_error,
        "clears_practical_bar": improvement >= 0.010,
        "clears_uncertainty_bar": improvement > 2.0 * standard_error,
        "sequences": int(len(groups)),
    }


def shuffled_group_folds(sequence_ids: list[str], n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic folds made from independent sequence identifiers."""
    sequence_ids = np.asarray(sequence_ids)
    shuffled = np.random.default_rng(seed).permutation(len(sequence_ids))
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(shuffled, groups=shuffled))


def make_preprocessor(categorical_columns: list[str], numeric_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric_columns,
            ),
        ],
        sparse_threshold=0.3,
    )


def template_features(rows: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Exactly the supplied template's current-record representation."""
    categorical_columns = ["event_type", "subsystem", "shift_code", "operator_group", "device_family", "firmware_channel"]
    numeric_columns = ["severity"] + NUMERIC
    return rows[categorical_columns + numeric_columns], categorical_columns, numeric_columns


def history_feature_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_columns = [column for column in features if column.startswith("event_lag_")]
    categorical_columns += [
        column
        for column in features
        if column in {"current_subsystem", "current_severity", "current_shift_code", "current_operator_group", "current_device_family", "current_firmware_channel"}
    ]
    numeric_columns = [column for column in features if column not in categorical_columns]
    return categorical_columns, numeric_columns


def logistic_pipeline(categorical_columns: list[str], numeric_columns: list[str], seed: int, c: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(categorical_columns, numeric_columns)),
            (
                "model",
                LogisticRegression(
                    C=c,
                    max_iter=250,
                    tol=1e-3,
                    solver="saga",
                    multi_class="multinomial",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def transition_probabilities(
    train_sequences: dict[str, pd.DataFrame],
    validation_sequences: dict[str, pd.DataFrame],
    validation_samples: list[tuple[str, int]],
    classes: list[str],
    alpha: float = 0.25,
) -> np.ndarray:
    """Smoothed P(next event | last event), fit only on training sequences."""
    lookup = {name: index for index, name in enumerate(classes)}
    counts = np.full((len(classes), len(classes)), alpha, dtype=np.float64)
    for sequence in train_sequences.values():
        previous = sequence[EVENT].to_numpy()[:-1]
        following = sequence[EVENT].to_numpy()[1:]
        for left, right in zip(previous, following):
            counts[lookup[left], lookup[right]] += 1
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    return np.stack(
        [probabilities[lookup[validation_sequences[sid].iloc[length - 1][EVENT]]] for sid, length in validation_samples]
    )


def baseline_fold(
    model_name: str,
    train_sequences: dict[str, pd.DataFrame],
    validation_sequences: dict[str, pd.DataFrame],
    test_lengths: np.ndarray,
    fold: int,
    model_seed: int,
    sampling_seed: int,
) -> tuple[Score, dict[str, object]]:
    """Fit one baseline on training histories and score test-like held-out cuts."""
    classes = class_names(pd.concat(train_sequences.values(), ignore_index=True))
    train_samples = sample_prefixes(train_sequences, test_lengths, len(train_sequences) * 8, sampling_seed + fold)
    validation_samples = sample_prefixes(
        validation_sequences,
        test_lengths,
        len(test_lengths) * 4,
        sampling_seed + 100 + fold,
        repeat_observed_lengths=True,
    )
    targets = next_targets(validation_sequences, validation_samples)
    if model_name == "uniform":
        probabilities = np.full((len(validation_samples), len(classes)), 1.0 / len(classes))
    elif model_name == "transition":
        probabilities = transition_probabilities(train_sequences, validation_sequences, validation_samples, classes)
    elif model_name == "template_logistic":
        train_rows = current_rows(train_sequences, train_samples)
        validation_rows = current_rows(validation_sequences, validation_samples)
        train_targets = next_targets(train_sequences, train_samples)
        train_x, cat, num = template_features(train_rows)
        valid_x, _, _ = template_features(validation_rows)
        model = logistic_pipeline(cat, num, model_seed + fold)
        model.fit(train_x, train_targets)
        probabilities = model.predict_proba(valid_x)
        classes = model.named_steps["model"].classes_.tolist()
    elif model_name == "history_logistic":
        train_x = classical_features(train_sequences, train_samples)
        valid_x = classical_features(validation_sequences, validation_samples)
        train_targets = next_targets(train_sequences, train_samples)
        cat, num = history_feature_columns(train_x)
        model = logistic_pipeline(cat, num, model_seed + fold, c=0.7)
        model.fit(train_x, train_targets)
        probabilities = model.predict_proba(valid_x)
        classes = model.named_steps["model"].classes_.tolist()
    else:
        raise ValueError(f"Unknown baseline {model_name}.")
    losses = aligned_log_loss(probabilities, targets, classes)
    return score_by_sequence(losses, validation_samples), {
        "samples": validation_samples, "losses": losses, "targets": targets,
        "classes": classes, "probabilities": probabilities,
    }


def cross_validate_baseline(
    frame: pd.DataFrame,
    test_lengths: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    folds: list[int] | None = None,
    model_seed: int = 2210,
    split_seed: int = 2210,
) -> tuple[Score, list[dict[str, float]], pd.DataFrame]:
    """Grouped CV for a baseline, with a prefix-matched validation target."""
    sequences = split_sequences(frame)
    sequence_ids = list(sequences)
    selected_folds = set(range(n_splits) if folds is None else folds)
    all_losses: list[np.ndarray] = []
    all_samples: list[tuple[str, int]] = []
    all_oof: list[pd.DataFrame] = []
    fold_rows: list[dict[str, float]] = []
    for fold, (train_idx, valid_idx) in enumerate(shuffled_group_folds(sequence_ids, n_splits, split_seed)):
        if fold not in selected_folds:
            continue
        train_sequences = {sequence_ids[i]: sequences[sequence_ids[i]] for i in train_idx}
        valid_sequences = {sequence_ids[i]: sequences[sequence_ids[i]] for i in valid_idx}
        score, detail = baseline_fold(model_name, train_sequences, valid_sequences, test_lengths, fold, model_seed, split_seed)
        fold_rows.append({"fold": fold, **asdict(score)})
        all_losses.append(detail["losses"])
        all_samples.extend(detail["samples"])
        fold_oof = oof_losses(detail["samples"], detail["losses"], detail)
        fold_oof.insert(0, "fold", fold)
        all_oof.append(fold_oof)
    losses = np.concatenate(all_losses)
    return score_by_sequence(losses, all_samples), fold_rows, pd.concat(all_oof, ignore_index=True)


def build_loaders(
    train_encoded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    valid_encoded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    train_samples: list[tuple[str, int]],
    valid_samples: list[tuple[str, int]],
    context: int,
    batch_size: int,
    feature_variant: str = "full",
) -> tuple[DataLoader, DataLoader]:
    """The single loader implementation used by both deep models."""
    train_loader = DataLoader(
        PrefixDataset(train_encoded, train_samples, context, feature_variant),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_prefixes,
    )
    valid_loader = DataLoader(
        PrefixDataset(valid_encoded, valid_samples, context, feature_variant),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_prefixes,
    )
    return train_loader, valid_loader


def predict_loader(model: nn.Module, loader: DataLoader, run_device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    batches: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for categorical, numeric, lengths, target in loader:
            logits = model(categorical.to(run_device), numeric.to(run_device), lengths.to(run_device))
            batches.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.append(target.numpy())
    return np.concatenate(batches), np.concatenate(targets)


def train_deep_fold(
    model_name: str,
    train_sequences: dict[str, pd.DataFrame],
    valid_sequences: dict[str, pd.DataFrame],
    test_lengths: np.ndarray,
    fold: int,
    model_seed: int,
    sampling_seed: int,
    context: int = 64,
    epochs: int = 12,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 192,
    interventions: bool = False,
    feature_variant: str = "full",
) -> tuple[Score, dict[str, object]]:
    """Select epochs inside the outer train fold, then score outer data once.

    The outer validation sequences are never used for early stopping.  We first
    choose an epoch count on an inner sequence split, then retrain from scratch
    on the complete outer-training fold for that fixed count.
    """
    def build_model(processor: DeepPreprocessor) -> nn.Module:
        cardinalities = [len(processor.categories[column]) + 1 for column in CATEGORICAL]
        numeric_dim = len(NUMERIC) * 2 + 2
        classes = len(processor.categories[EVENT])
        if model_name == "gru":
            return GRUClassifier(cardinalities, numeric_dim, classes)
        if model_name == "transformer":
            return TransformerClassifier(cardinalities, numeric_dim, classes, context)
        raise ValueError(f"Unknown deep model {model_name}.")

    def fit_epochs(
        model: nn.Module,
        loader: DataLoader,
        epochs_to_run: int,
        validation_loader: DataLoader | None = None,
    ) -> list[dict[str, float]]:
        run_device = device()
        model.to(run_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_to_run)
        criterion = nn.CrossEntropyLoss()
        history: list[dict[str, float]] = []
        for epoch in range(epochs_to_run):
            model.train()
            train_loss_sum = 0.0
            seen = 0
            for categorical, numeric, lengths, target in loader:
                optimizer.zero_grad()
                logits = model(categorical.to(run_device), numeric.to(run_device), lengths.to(run_device))
                loss = criterion(logits, target.to(run_device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss_sum += float(loss.detach()) * len(target)
                seen += len(target)
            row = {"epoch": float(epoch + 1), "train_loss": train_loss_sum / seen}
            if validation_loader is not None:
                probabilities, target_index = predict_loader(model, validation_loader, run_device)
                row["valid_loss"] = float(
                    -np.log(np.clip(probabilities[np.arange(len(target_index)), target_index], 1e-12, 1.0)).mean()
                )
            history.append(row)
            print(
                f"{model_name} fold {fold} seed {model_seed} epoch {epoch + 1}/{epochs_to_run} "
                f"train={row['train_loss']:.4f}"
                + (f" inner_valid={row['valid_loss']:.4f}" if validation_loader is not None else ""),
                flush=True,
            )
            scheduler.step()
        return history

    sequence_ids = np.asarray(list(train_sequences))
    generator = np.random.default_rng(sampling_seed + fold)
    inner_size = max(1, round(0.1 * len(sequence_ids)))
    inner_ids = set(generator.choice(sequence_ids, size=inner_size, replace=False))
    inner_train = {sequence_id: sequence for sequence_id, sequence in train_sequences.items() if sequence_id not in inner_ids}
    inner_valid = {sequence_id: sequence for sequence_id, sequence in train_sequences.items() if sequence_id in inner_ids}

    # Epoch selection, entirely contained in the outer training fold.
    set_seed(model_seed + fold)
    selector_processor = DeepPreprocessor.fit(inner_train)
    selector_train = tensor_sequences(inner_train, selector_processor)
    selector_valid = tensor_sequences(inner_valid, selector_processor)
    selector_samples = sample_prefixes(inner_train, test_lengths, len(inner_train) * 8, sampling_seed + fold)
    selector_valid_samples = sample_prefixes(
        inner_valid, test_lengths, len(test_lengths) * 2, sampling_seed + 100 + fold, repeat_observed_lengths=True
    )
    selector_loader, selector_valid_loader = build_loaders(
        selector_train, selector_valid, selector_samples, selector_valid_samples, context, batch_size, feature_variant
    )
    selector_model = build_model(selector_processor)
    selection_history = fit_epochs(selector_model, selector_loader, epochs, selector_valid_loader)
    selected_epoch = int(min(selection_history, key=lambda row: row["valid_loss"])["epoch"])

    # Unbiased outer validation: fresh model, all outer train sequences, fixed epoch count.
    set_seed(model_seed + fold)
    processor = DeepPreprocessor.fit(train_sequences)
    train_encoded = tensor_sequences(train_sequences, processor)
    valid_encoded = tensor_sequences(valid_sequences, processor)
    train_samples = sample_prefixes(train_sequences, test_lengths, len(train_sequences) * 8, sampling_seed + fold)
    valid_samples = sample_prefixes(
        valid_sequences, test_lengths, len(test_lengths) * 4, sampling_seed + 100 + fold, repeat_observed_lengths=True
    )
    train_loader, valid_loader = build_loaders(
        train_encoded, valid_encoded, train_samples, valid_samples, context, batch_size, feature_variant
    )
    model = build_model(processor)
    final_history = fit_epochs(model, train_loader, selected_epoch)
    probabilities, target_index = predict_loader(model, valid_loader, device())
    classes_by_index = [name for name, _ in sorted(processor.categories[EVENT].items(), key=lambda item: item[1])]
    targets = np.asarray([classes_by_index[index] for index in target_index])
    losses = aligned_log_loss(probabilities, targets, classes_by_index)
    detail = {
        "samples": valid_samples,
        "losses": losses,
        "targets": targets,
        "classes": classes_by_index,
        "probabilities": probabilities,
        "selection_history": selection_history,
        "final_history": final_history,
        "best_epoch": selected_epoch,
        "device": str(device()),
    }
    if interventions:
        if model_name != "gru":
            raise ValueError("The recurrent intervention is defined for the GRU only.")
        baseline = oof_losses(valid_samples, losses, detail)
        intervention_results = {}
        for variant in ("remove_numeric", "remove_time_gap", "last_event_only"):
            batches = []
            model.eval()
            with torch.no_grad():
                for categorical, numeric, lengths, _ in valid_loader:
                    categorical = categorical.to(device())
                    numeric = numeric.to(device())
                    lengths = lengths.to(device())
                    if variant == "remove_numeric":
                        numeric = numeric.clone()
                        numeric[:, :, :len(NUMERIC) * 2] = 0
                    if variant == "remove_time_gap":
                        numeric = numeric.clone()
                        numeric[:, :, -2] = 0
                    if variant == "last_event_only":
                        rows = torch.arange(len(lengths), device=device())
                        categorical = categorical[rows, lengths - 1].unsqueeze(1)
                        numeric = numeric[rows, lengths - 1].unsqueeze(1)
                        lengths = torch.ones_like(lengths)
                    logits = model(categorical, numeric, lengths)
                    batches.append(torch.softmax(logits, dim=1).cpu().numpy())
            altered_probabilities = np.concatenate(batches)
            altered_losses = aligned_log_loss(altered_probabilities, targets, classes_by_index)
            altered = oof_losses(valid_samples, altered_losses, {"targets": targets, "classes": classes_by_index, "probabilities": altered_probabilities})
            intervention_results[variant] = {
                "log_loss": float(altered_losses.mean()),
                "paired": paired_bootstrap(altered, baseline),
            }
        intervention_results["last_event_only"]["note"] = "One GRU update from a zero initial state; disables access to earlier recurrent history."
        per_class = pd.DataFrame({"target": targets, "loss": losses, "prediction": np.asarray(classes_by_index)[probabilities.argmax(axis=1)], "length": [length for _, length in valid_samples]})
        detail["interventions"] = intervention_results
        detail["per_class"] = per_class.groupby("target")["loss"].agg(["size", "mean"]).reset_index().to_dict("records")
        per_class["length_band"] = pd.cut(per_class["length"], bins=[89, 119, 149, 179, 220], include_lowest=True)
        length_groups = per_class.groupby("length_band", observed=True)["loss"].agg(["size", "mean"])
        detail["by_length"] = [{"range": str(index), "count": int(row["size"]), "log_loss": float(row["mean"])} for index, row in length_groups.iterrows()]
        confusions = per_class[per_class.target != per_class.prediction].groupby(["target", "prediction"]).size().sort_values(ascending=False).head(10)
        detail["confused_pairs"] = [{"true": key[0], "predicted": key[1], "count": int(count)} for key, count in confusions.items()]
    return score_by_sequence(losses, valid_samples), detail


def cross_validate_deep(
    frame: pd.DataFrame,
    test_lengths: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    folds: list[int] | None = None,
    model_seed: int = 2210,
    split_seed: int = 2210,
    **config: object,
) -> tuple[Score, list[dict[str, float]], pd.DataFrame]:
    """Grouped, prefix-matched CV for either deep architecture."""
    sequences = split_sequences(frame)
    sequence_ids = list(sequences)
    selected_folds = set(range(n_splits) if folds is None else folds)
    all_losses: list[np.ndarray] = []
    all_samples: list[tuple[str, int]] = []
    all_oof: list[pd.DataFrame] = []
    fold_rows: list[dict[str, float]] = []
    for fold, (train_idx, valid_idx) in enumerate(shuffled_group_folds(sequence_ids, n_splits, split_seed)):
        if fold not in selected_folds:
            continue
        train_sequences = {sequence_ids[i]: sequences[sequence_ids[i]] for i in train_idx}
        valid_sequences = {sequence_ids[i]: sequences[sequence_ids[i]] for i in valid_idx}
        score, detail = train_deep_fold(
            model_name, train_sequences, valid_sequences, test_lengths, fold, model_seed, split_seed, **config
        )
        fold_rows.append({"fold": fold, **asdict(score), "best_epoch": detail["best_epoch"]})
        all_losses.append(detail["losses"])
        all_samples.extend(detail["samples"])
        fold_oof = oof_losses(detail["samples"], detail["losses"], detail)
        fold_oof.insert(0, "fold", fold)
        all_oof.append(fold_oof)
    losses = np.concatenate(all_losses)
    return score_by_sequence(losses, all_samples), fold_rows, pd.concat(all_oof, ignore_index=True)


def append_experiment(path: Path, row: dict[str, object]) -> None:
    """Append one immutable run record; duplicate ids are a deliberate error."""
    columns = [
        "run_id", "timestamp", "stage", "model", "folds", "seeds", "context", "features", "cv_logloss", "cv_se",
        "control_run", "paired_improvement", "paired_se", "cutoff_median", "cutoff_p90", "verdict", "reason", "artifact", "config_json",
    ]
    previous = read_records(path)
    if any(old["run_id"] == str(row["run_id"]) for old in previous):
        raise ValueError(f"Run id {row['run_id']} already exists; records are immutable.")
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in columns})


def read_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def regenerate_numbers(experiment_path: Path, numbers_path: Path, eda_path: Path, test_looks_path: Path) -> None:
    """Generate report/deck numbers solely from immutable run and test-look logs."""
    experiments = read_records(experiment_path)
    runs = {}
    for row in experiments:
        values = dict(row)
        if values.get("config_json"):
            values["config"] = json.loads(values.pop("config_json"))
        if values.get("stage") == "generation":
            config = values["config"]
            config["total_rollouts"] = config["prefixes"] * config["rollouts_per_prefix"]
        if values["timestamp"] < "2026-12-07T18:55:00":
            values["record_status"] = "superseded_for_uncertainty_and_seed_noise"
            values["interpretation"] = "Historical run: bootstrap uncertainty and paired gain used an obsolete weighting method; model seeds also changed splits. Use only after reanalysis."
        else:
            values["record_status"] = "current"
            values["interpretation"] = "Current prediction-weighted sequence bootstrap and fixed split/sampling seeds."
        if values.get("stage") == "final_train" and values.get("artifact") == "predictions/final_probabilities.csv":
            values["record_status"] = "superseded_prediction_file"
            values["interpretation"] = "Historical provisional refit; mutable prediction path was overwritten and cannot be used as its original artifact."
        runs[values["run_id"]] = values
    test_looks = read_records(test_looks_path)
    final_scores = [row for row in test_looks if row.get("score_kind") == "final" and row.get("result", "").startswith("log_loss=")]
    payload = {
        "eda": json.loads(eda_path.read_text()) if eda_path.exists() else {},
        "runs": runs,
        "test_looks": test_looks,
        "final_test_log_loss": float(final_scores[-1]["result"].split("=")[1]) if final_scores else None,
    }
    numbers_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def train_final_and_predict(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_lengths: np.ndarray,
    model_name: str,
    seed: int,
    epochs: int,
    context: int = 64,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 192,
    feature_variant: str = "full",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Refit a selected temporal model on training histories and predict test prefixes.

    No test label is loaded here. The only test inputs are observed prefixes.
    """
    set_seed(seed)
    train_sequences = split_sequences(train_frame)
    test_sequences = split_sequences(test_frame)
    test_samples = [(sequence_id, len(sequence)) for sequence_id, sequence in test_sequences.items()]
    if model_name == "history_logistic":
        train_samples = sample_prefixes(train_sequences, test_lengths, len(train_sequences) * 8, seed)
        train_features = classical_features(train_sequences, train_samples, context=12)
        test_features = classical_features(test_sequences, test_samples, context=12)
        categorical, numeric = history_feature_columns(train_features)
        model = logistic_pipeline(categorical, numeric, seed, c=0.7)
        model.fit(train_features, next_targets(train_sequences, train_samples))
        classes = model.named_steps["model"].classes_.tolist()
        output = pd.DataFrame(model.predict_proba(test_features), columns=classes)
        output.insert(0, SEQUENCE, [sequence_id for sequence_id, _ in test_samples])
        return output, {"classes": classes, "device": "cpu", "train_examples": len(train_samples)}
    processor = DeepPreprocessor.fit(train_sequences)
    train_encoded = tensor_sequences(train_sequences, processor)
    test_encoded = tensor_sequences(test_sequences, processor)
    train_samples = sample_prefixes(train_sequences, test_lengths, len(train_sequences) * 8, seed)
    train_loader, test_loader = build_loaders(
        train_encoded, test_encoded, train_samples, test_samples, context, batch_size, feature_variant
    )
    cardinalities = [len(processor.categories[column]) + 1 for column in CATEGORICAL]
    numeric_dim = next(iter(train_encoded.values()))[1].shape[1]
    classes = len(processor.categories[EVENT])
    if model_name == "gru":
        model = GRUClassifier(cardinalities, numeric_dim, classes)
    elif model_name == "transformer":
        model = TransformerClassifier(cardinalities, numeric_dim, classes, context)
    else:
        raise ValueError(f"Unknown deep model {model_name}.")
    run_device = device()
    model.to(run_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for categorical, numeric, lengths, target in train_loader:
            optimizer.zero_grad()
            logits = model(categorical.to(run_device), numeric.to(run_device), lengths.to(run_device))
            loss = criterion(logits, target.to(run_device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(target)
        scheduler.step()
        history.append(loss_sum / len(train_samples))
        print(f"final {model_name} epoch {epoch + 1}/{epochs} train={history[-1]:.4f}", flush=True)
    probabilities, _ = predict_loader(model, test_loader, run_device)
    classes_by_index = [name for name, _ in sorted(processor.categories[EVENT].items(), key=lambda item: item[1])]
    output = pd.DataFrame(probabilities, columns=classes_by_index)
    output.insert(0, SEQUENCE, [sequence_id for sequence_id, _ in test_samples])
    return output, {"train_loss": history, "device": str(run_device), "classes": classes_by_index}
