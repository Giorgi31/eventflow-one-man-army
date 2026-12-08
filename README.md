# EventFlow: next-event prediction

**Work in progress.** Team: One man army. Member: Giorgi Kekenadze.

Predict the next event as a probability distribution over 14 classes. The metric is multiclass log loss; lower is better. Training and validation split complete systems, so one history cannot appear in both parts of a fold. Validation prefixes match the observed test-prefix length distribution; no test labels are used for model selection.

## Setup

Use Python 3.9 and place the three provided CSV files in `data/`. The data are deliberately excluded from Git. From the project directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Examples (local CPU; runtime depends heavily on hardware):

```sh
.venv/bin/python run.py eda
.venv/bin/python run.py baselines --folds 0,1 --seeds 2210,2211
.venv/bin/python run.py deep --model gru --folds 0,1 --seeds 2210,2211 --epochs 6
.venv/bin/python run.py deep --model transformer --folds 0,1 --seeds 2210,2211 --epochs 6
```

`results/experiments.csv` holds runs, their configurations and held-out prediction-loss artifacts. `results/numbers.json` is generated from the records. Earlier records flagged historical in the JSON have superseded uncertainty estimates; use current runs for reporting. The complete single-command reproduction, final analyses, and final model remain in progress.

The first sixteen ledger entries are retained as historical records. Their original bootstrap uncertainty and seed-noise interpretation are superseded; do not use their `adopt_screen` fields for automated decisions. Reanalysis records and later fixed-split runs contain the corrected comparisons. See mistakes M003, M005 and M006 in `docs/JOURNAL.md`.

## Test-label access

Three example test labels were inadvertently displayed during an initial data inspection before access controls were installed. They were not used for training, tuning or scoring. The event is recorded in `docs/JOURNAL.md` and `results/test_looks.csv`. The scoring command records a reason and prediction hash before opening labels, and permits at most one sanity score and one final score. No test score has been run yet.

## AI use

The team must complete this section in its own words, listing the AI tools used, purposes, and affected files, in line with the course policy. Every submitted result, line of code and decision must be understood by the team member.

If the final repository is private, invite the teaching team using the address from the group-specific instructor email and include its URL in the LMS submission.
