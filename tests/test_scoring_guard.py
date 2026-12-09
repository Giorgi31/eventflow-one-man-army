"""Exercise test-score controls with synthetic labels only."""
from pathlib import Path
import json
import hashlib
import csv
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import run


class ScoringGuardTest(unittest.TestCase):
    def test_one_sanity_and_one_final_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            (results / "runs").mkdir()
            (root / "predictions").mkdir()
            (results / "test_looks.csv").write_text("timestamp,score_kind,reason,command,run_id,prediction_sha256,result\n")
            pd.DataFrame({"sequence_id": ["a", "b"], "next_event": ["A", "B"]}).to_csv(root / "eventflow_test_labels.csv", index=False)
            probabilities = root / "probabilities.csv"
            pd.DataFrame({"sequence_id": ["a", "b"], "A": [0.8, 0.3], "B": [0.2, 0.7]}).to_csv(probabilities, index=False)
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"run_id": "synthetic", "model": "gru", "feature_variant": "remove_numeric_and_time", "epochs": 6, "prediction_sha256": hashlib.sha256(probabilities.read_bytes()).hexdigest()}))
            with (results / "experiments.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["run_id", "timestamp", "stage", "config_json"])
                writer.writeheader()
                writer.writerow({"run_id": "synthetic", "timestamp": "2026-12-09T00:00:00+00:00", "stage": "final_train", "config_json": metadata.read_text()})
            (root / "predictions" / "final_metadata.json").write_text(metadata.read_text())
            (results / "runs" / "synthetic_predictions.csv").write_bytes(probabilities.read_bytes())
            with patch.object(run, "ROOT", root), patch.object(run, "RESULTS", results):
                run.final_score("synthetic sanity", "sanity", root, probabilities, metadata)
                with self.assertRaises(RuntimeError):
                    run.final_score("duplicate sanity", "sanity", root, probabilities, metadata)
                run.final_score("synthetic final", "final", root, probabilities, metadata)
                with self.assertRaises(RuntimeError):
                    run.final_score("duplicate final", "final", root, probabilities, metadata)
                run.verify_recorded_score(root)
                self.assertEqual(pd.read_csv(results / "test_looks.csv").iloc[-1]["score_kind"], "verification")


if __name__ == "__main__":
    unittest.main()
