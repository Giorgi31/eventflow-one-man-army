# EventFlow: next-event prediction

**Submission preparation in progress.** Team: One man army. Member: Giorgi Kekenadze.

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

The full analysis and prediction workflow can be rerun with:

```sh
.venv/bin/python run.py all --model gru --variant remove_numeric_and_time --epochs 6
```

It repeats cross-validation, the learning curve, ablations and rollouts, and writes final probabilities. It does not reopen the test labels. EDA and tests normally take minutes; baseline fitting, deep-model cross-validation and ablations together take hours on a CPU. The precise full-workflow runtime and fresh-clone end-to-end reproduction have not yet been measured. To select a device explicitly, set `EVENTFLOW_DEVICE=cpu`, `cuda`, or `mps`; unavailable requested devices fail rather than silently changing hardware.

| Step | Approximate local time |
|---|---|
| Install pinned dependencies | Several minutes, depending on download speed |
| Unit tests | Under a minute after first-import caches are built |
| EDA and figures | About five seconds on the development Mac |
| Two-fold baseline screen | Several minutes on CPU |
| One deep-model screen | Tens of minutes on CPU; varies with epochs and hardware |
| Event-only generation study | About nine seconds in the recorded local run |
| Full workflow | Multiple hours; the fresh-clone end-to-end run is in progress |

For a grader independently verifying the recorded final score in a fresh clone, run `.venv/bin/python run.py verify-score --data-dir data`. This intentionally reads the supplied labels again, logs that verification before access, and accepts only the exact previously scored prediction file and SHA-256 hash. It is an audit of the fixed score, not permission to score a new candidate or tune on the test set. The project team has not run this extra verification on the real labels.

`results/experiments.csv` holds runs, their configurations and held-out prediction-loss artifacts. `results/numbers.json` is generated from the records. Earlier records flagged historical in the JSON have superseded uncertainty estimates; use current runs for reporting. A full fresh-clone reproduction remains to be completed.

## Recorded results

| Evaluation | Multiclass log loss | Record |
|---|---:|---|
| Uniform probabilities, test sanity check | 2.63906 | `results/test_looks.csv` |
| Selected GRU, confirmation folds 2–4, seed 2210 | 1.54176 | `D-gru-remove_numeric_and_time-s2210-20261208T171656Z-067` |
| Selected GRU, final test evaluation | 1.55737 | `results/test_looks.csv`, `F-gru-20261208T172836Z-078` |

The final model uses event and categorical metadata histories and event position. Numerical measurements, missingness indicators and the time-gap channel are masked. Masking removes their information but does not eliminate their preprocessing or projection parameters. The final refit used an Apple MPS device; exact floating-point values can differ across CPU, CUDA and MPS. Local validation used whole-system splits and an inner epoch-selection split, with a six-epoch cap. The final refit used six epochs and eight sampled prefixes per training system.

The first sixteen ledger entries are retained as historical records. Their original bootstrap uncertainty and seed-noise interpretation are superseded; do not use their `adopt_screen` fields for automated decisions. Reanalysis records and later fixed-split runs contain the corrected comparisons. See mistakes M003, M005 and M006 in `docs/JOURNAL.md`.

## Test-label access

Three example test labels were inadvertently displayed during an initial data inspection before access controls were installed. They were not used for training, tuning or scoring. The event is recorded in `docs/JOURNAL.md` and `results/test_looks.csv`. The scoring command records a reason and prediction hash before opening labels, and permits at most one sanity score and one final score. Both permitted scores have been run and recorded.

## AI use

OpenAI Codex was used to help develop and debug the data processing, validation, model training, generation and analysis code (`run.py`, `src/` and `tests/`); inspect and document experiment results (`results/` and `docs/`); and draft the report, presentation and oral-preparation materials (`report/`, `deck/` and the separate `prep/` folder). The tool was also used to review the validation and reproducibility workflow. All reported experiments must be actually run, and Giorgi must review and understand the submitted code, results and design choices before submission and the oral examination. No AI-generated model weights, external model APIs, pretrained models or external training data were used for prediction.

If the final repository is private, invite the teaching team using the address from the group-specific instructor email and include its URL in the LMS submission.
