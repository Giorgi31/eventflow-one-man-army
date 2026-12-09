"""Regression test: rows after a prefix must not change its representation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow.data import CATEGORICAL, NUMERIC, DeepPreprocessor, classical_features, sample_prefixes, tensor_sequences
from eventflow.models import GRUClassifier, PrefixDataset, TransformerClassifier, collate_prefixes
from eventflow.evaluate import paired_bootstrap


class CausalityTest(unittest.TestCase):
    def make_sequence(self) -> pd.DataFrame:
        length = 20
        frame = pd.DataFrame(
            {
                "sequence_id": ["unit"] * length,
                "event_index": np.arange(length),
                "timestamp": np.arange(length, dtype=float),
                "event_type": np.resize(["A", "B", "C"], length),
                "subsystem": ["cooling"] * length,
                "severity": np.arange(length) % 4,
                "shift_code": np.arange(length) % 3,
                "operator_group": ["G0"] * length,
                "device_family": ["F0"] * length,
                "firmware_channel": ["FW0"] * length,
            }
        )
        for column in NUMERIC:
            frame[column] = np.arange(length, dtype=float)
        return frame

    def test_future_perturbation_does_not_change_prefix_input(self) -> None:
        original = self.make_sequence()
        changed = original.copy()
        # The observed prefix is rows [0, 9]. Perturb all later input fields.
        for column in CATEGORICAL:
            changed.loc[10:, column] = 99 if pd.api.types.is_numeric_dtype(changed[column]) else "future-only"
        changed.loc[10:, NUMERIC] = -999.0
        changed.loc[10:, "timestamp"] = 10_000.0 + np.arange(len(changed) - 10)
        changed.loc[10:, "event_index"] = 10_000 + np.arange(len(changed) - 10)
        prefix_length = 10

        original_features = classical_features({"unit": original}, [("unit", prefix_length)])
        changed_features = classical_features({"unit": changed}, [("unit", prefix_length)])
        pd.testing.assert_frame_equal(original_features, changed_features)

        processor = DeepPreprocessor.fit({"unit": original})
        original_dataset = PrefixDataset(tensor_sequences({"unit": original}, processor), [("unit", prefix_length)], 64)
        changed_dataset = PrefixDataset(tensor_sequences({"unit": changed}, processor), [("unit", prefix_length)], 64)
        original_cats, original_nums, _ = original_dataset[0]
        changed_cats, changed_nums, _ = changed_dataset[0]
        self.assertTrue(np.array_equal(original_cats.numpy(), changed_cats.numpy()))
        self.assertTrue(np.array_equal(original_nums.numpy(), changed_nums.numpy()))

        torch.manual_seed(2210)
        cardinalities = [len(processor.categories[column]) + 1 for column in CATEGORICAL]
        model = GRUClassifier(cardinalities, original_nums.shape[1], len(processor.categories["event_type"]))
        model.eval()
        with torch.no_grad():
            original_logits = model(*collate_prefixes([original_dataset[0]])[:3])
            changed_logits = model(*collate_prefixes([changed_dataset[0]])[:3])
        self.assertTrue(torch.equal(original_logits, changed_logits))

        torch.manual_seed(2210)
        transformer = TransformerClassifier(
            cardinalities, original_nums.shape[1], len(processor.categories["event_type"]), context=64
        )
        transformer.eval()
        with torch.no_grad():
            original_logits = transformer(*collate_prefixes([original_dataset[0]])[:3])
            changed_logits = transformer(*collate_prefixes([changed_dataset[0]])[:3])
        self.assertTrue(torch.equal(original_logits, changed_logits))

    def test_validation_cut_lengths_match_test_histogram_exactly(self) -> None:
        sequences = {f"s{index}": self.make_sequence() for index in range(5)}
        observed = np.asarray([16, 17, 18])
        samples = sample_prefixes(sequences, observed, sample_count=12, seed=2210, repeat_observed_lengths=True)
        sampled_lengths = sorted(length for _, length in samples)
        self.assertEqual(sampled_lengths, [16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18])

    def test_paired_difference_weights_predictions_but_resamples_systems(self) -> None:
        control = pd.DataFrame({"sequence_id": ["a", "a", "b"], "prefix_length": [1, 2, 1], "sample_order": [0, 1, 2], "loss": [2.0, 2.0, 2.0]})
        candidate = control.copy()
        candidate["loss"] = [1.0, 1.0, 2.0]
        result = paired_bootstrap(candidate, control)
        self.assertAlmostEqual(result["improvement"], 2.0 / 3.0)
        self.assertEqual(result["sequences"], 2)

    def test_ablation_does_not_modify_shared_source_features(self) -> None:
        sequence = self.make_sequence()
        processor = DeepPreprocessor.fit({"unit": sequence})
        encoded = tensor_sequences({"unit": sequence}, processor)
        before = encoded["unit"][1].copy()
        dataset = PrefixDataset(encoded, [("unit", 10)], 8, "remove_numeric")
        _, numeric, _ = dataset[0]
        self.assertTrue(np.all(numeric.numpy()[:, :32] == 0))
        self.assertTrue(np.array_equal(encoded["unit"][1], before))
        original_categorical = encoded["unit"][0].copy()
        dataset = PrefixDataset(encoded, [("unit", 10)], 8, "remove_numeric_and_time_metadata")
        categorical, numeric, _ = dataset[0]
        self.assertTrue(np.all(categorical.numpy()[:, 1:] == 0))
        self.assertTrue(np.all(numeric.numpy()[:, :32] == 0))
        self.assertTrue(np.all(numeric.numpy()[:, -2] == 0))
        self.assertTrue(np.array_equal(encoded["unit"][0], original_categorical))


if __name__ == "__main__":
    unittest.main()
