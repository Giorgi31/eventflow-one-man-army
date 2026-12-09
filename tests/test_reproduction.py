"""Small checks for clean-run control selection."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import run


class ReproductionTest(unittest.TestCase):
    def test_all_fold_control_can_supply_screen_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            pd.DataFrame({"fold": [0, 1, 2], "loss": [1.0, 2.0, 3.0]}).to_csv(results / "oof.csv", index=False)
            rows = [{"run_id": "control", "stage": "validation", "model": "history_logistic", "folds": "0-4", "seeds": "2210", "timestamp": "2026-12-09T00:00:00+00:00", "artifact": "results/oof.csv"}]
            with (results / "experiments.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with patch.object(run, "ROOT", root), patch.object(run, "RESULTS", results):
                run_id, data = run.history_control("0,1", 2210)
            self.assertEqual(run_id, "control")
            self.assertEqual(data["fold"].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
