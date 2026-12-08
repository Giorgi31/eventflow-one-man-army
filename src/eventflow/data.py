"""Data loading and strictly causal prefix representations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SEQUENCE = "sequence_id"
INDEX = "event_index"
TIME = "timestamp"
EVENT = "event_type"
CATEGORICAL = [
    "event_type",
    "subsystem",
    "severity",
    "shift_code",
    "operator_group",
    "device_family",
    "firmware_channel",
]
STATIC_CATEGORICAL = CATEGORICAL[1:]
NUMERIC = [
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_2",
    "telemetry_ch_3",
    "telemetry_ch_4",
]


def load_train(data_dir: Path) -> pd.DataFrame:
    """Read complete training histories, ordered within each system."""
    frame = pd.read_csv(data_dir / "eventflow_train.csv")
    return frame.sort_values([SEQUENCE, INDEX], kind="stable").reset_index(drop=True)


def load_test_prefixes(data_dir: Path) -> pd.DataFrame:
    """Read observed test prefixes. This deliberately does not read labels."""
    frame = pd.read_csv(data_dir / "eventflow_test.csv")
    return frame.sort_values([SEQUENCE, INDEX], kind="stable").reset_index(drop=True)


def split_sequences(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return independent chronological histories keyed by sequence id."""
    return {
        str(sequence_id): group.reset_index(drop=True)
        for sequence_id, group in frame.groupby(SEQUENCE, sort=False)
    }


def prefix_lengths(frame: pd.DataFrame) -> np.ndarray:
    """Observed number of events in each test prefix, excluding labels."""
    return frame.groupby(SEQUENCE, sort=False).size().to_numpy(dtype=np.int64)


def sample_prefixes(
    sequences: dict[str, pd.DataFrame],
    observed_lengths: np.ndarray,
    sample_count: int,
    seed: int,
    repeat_observed_lengths: bool = False,
) -> list[tuple[str, int]]:
    """Sample (sequence_id, observed-prefix length) with an available target.

    A cutoff length is drawn first from the observed test-prefix distribution;
    a held-out sequence that can support that cutoff is then drawn uniformly.
    The target is at `prefix_length`, so a prefix must leave one future row.
    With `repeat_observed_lengths=True`, `sample_count` must be an exact
    multiple of the number of test prefixes and the validation cut-length
    histogram is exactly the observed test histogram times that multiplier.
    """
    generator = np.random.default_rng(seed)
    unique_lengths = np.unique(observed_lengths)
    eligible = {
        int(length): [sequence_id for sequence_id, sequence in sequences.items() if len(sequence) > length]
        for length in unique_lengths
    }
    impossible = [length for length, sequence_ids in eligible.items() if not sequence_ids]
    if impossible:
        raise ValueError(f"No held-out sequence can support cutoff lengths {impossible}.")
    if repeat_observed_lengths:
        if sample_count % len(observed_lengths) != 0:
            raise ValueError("Exact cutoff matching needs a whole number of observed-length repeats.")
        cutoff_lengths = np.tile(observed_lengths, sample_count // len(observed_lengths)).copy()
        generator.shuffle(cutoff_lengths)
    else:
        cutoff_lengths = generator.choice(observed_lengths, size=sample_count, replace=True)
    samples = [
        (str(generator.choice(eligible[int(length)])), int(length))
        for length in cutoff_lengths
    ]
    return samples


def class_names(frame: pd.DataFrame) -> list[str]:
    """Stable class order learned from a training fold."""
    return sorted(frame[EVENT].unique().tolist())


def next_targets(
    sequences: dict[str, pd.DataFrame], samples: list[tuple[str, int]]
) -> np.ndarray:
    """Extract labels only from each complete training history."""
    return np.asarray([sequences[sid].iloc[length][EVENT] for sid, length in samples])


def current_rows(
    sequences: dict[str, pd.DataFrame], samples: list[tuple[str, int]]
) -> pd.DataFrame:
    """Rows at each causal prefix boundary; the target row is never included."""
    rows = [sequences[sid].iloc[length - 1].copy() for sid, length in samples]
    return pd.DataFrame(rows).reset_index(drop=True)


def classical_features(
    sequences: dict[str, pd.DataFrame],
    samples: list[tuple[str, int]],
    context: int = 12,
) -> pd.DataFrame:
    """Create a causal, tabular representation from rows at or before a cutoff.

    `event_lag_0` is the final observed event. Numerical differences compare a
    row with its immediately preceding row, never a future measurement.
    """
    records: list[dict[str, object]] = []
    for sequence_id, prefix_length in samples:
        prefix = sequences[sequence_id].iloc[:prefix_length]
        record: dict[str, object] = {"prefix_length": prefix_length}
        last = prefix.iloc[-1]
        for column in STATIC_CATEGORICAL:
            record[f"current_{column}"] = last[column]
        for lag in range(context):
            row_position = prefix_length - 1 - lag
            record[f"event_lag_{lag}"] = (
                prefix.iloc[row_position][EVENT] if row_position >= 0 else "<PAD>"
            )
        gaps = prefix[TIME].diff().to_numpy()
        for lag in range(min(context, 4)):
            row_position = prefix_length - 1 - lag
            record[f"gap_lag_{lag}"] = (
                float(gaps[row_position]) if row_position > 0 else 0.0
            )
        for column in NUMERIC:
            value = last[column]
            previous = prefix.iloc[-2][column] if prefix_length >= 2 else np.nan
            record[f"current_{column}"] = value
            record[f"delta_{column}"] = value - previous
            record[f"missing_{column}"] = int(pd.isna(value))
        records.append(record)
    return pd.DataFrame.from_records(records)


@dataclass
class DeepPreprocessor:
    """Fold-local categorical maps and numerical imputation/scaling values."""

    categories: dict[str, dict[object, int]]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, sequences: dict[str, pd.DataFrame]) -> "DeepPreprocessor":
        all_rows = pd.concat(sequences.values(), ignore_index=True)
        categories = {
            column: {value: index + 1 for index, value in enumerate(sorted(all_rows[column].unique()))}
            for column in CATEGORICAL
        }
        raw_numeric = all_rows[NUMERIC].to_numpy(dtype=np.float32)
        medians = np.nanmedian(raw_numeric, axis=0)
        filled = np.where(np.isnan(raw_numeric), medians, raw_numeric)
        means = filled.mean(axis=0)
        scales = filled.std(axis=0)
        scales[scales < 1e-6] = 1.0
        return cls(categories, medians.astype(np.float32), means.astype(np.float32), scales.astype(np.float32))

    def transform(self, sequence: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Encode one full sequence. Output shapes: cats [T, 7], nums [T, 34]."""
        categorical = np.stack(
            [
                sequence[column]
                .map(self.categories[column])
                .fillna(0)
                .to_numpy(dtype=np.int64)
                for column in CATEGORICAL
            ],
            axis=1,
        )
        raw_numeric = sequence[NUMERIC].to_numpy(dtype=np.float32)
        missing = np.isnan(raw_numeric).astype(np.float32)
        filled = np.where(np.isnan(raw_numeric), self.medians, raw_numeric)
        standardized = (filled - self.means) / self.scales
        gaps = sequence[TIME].diff().fillna(0.0).to_numpy(dtype=np.float32)
        log_gap = np.log1p(gaps).reshape(-1, 1)
        position = (sequence[INDEX].to_numpy(dtype=np.float32) / 250.0).reshape(-1, 1)
        numeric = np.concatenate([standardized, missing, log_gap, position], axis=1)
        return categorical, numeric.astype(np.float32)


def tensor_sequences(
    sequences: dict[str, pd.DataFrame], preprocessor: DeepPreprocessor
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Encode histories and their next-event labels for a deep model."""
    event_map = preprocessor.categories[EVENT]
    transformed = {}
    for sequence_id, sequence in sequences.items():
        cats, nums = preprocessor.transform(sequence)
        labels = sequence[EVENT].map(event_map).fillna(0).to_numpy(dtype=np.int64) - 1
        transformed[sequence_id] = (cats, nums, labels)
    return transformed
