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

It repeats cross-validation, the learning curve, ablations and rollouts, and writes final probabilities. It does not reopen the test labels. EDA and tests normally take minutes; the full workflow took about six hours on an Apple MPS machine in the clean-clone run documented below. To select a device explicitly, set `EVENTFLOW_DEVICE=cpu`, `cuda`, or `mps`; unavailable requested devices fail rather than silently changing hardware.

| Step | Approximate local time |
|---|---|
| Install pinned dependencies | Several minutes, depending on download speed |
| Unit tests | Under a minute after first-import caches are built |
| EDA and figures | About five seconds on the development Mac |
| Two-fold baseline screen | Several minutes on CPU |
| One deep-model screen | Tens of minutes on CPU; varies with epochs and hardware |
| Event-only generation study | About nine seconds in the recorded local run |
| Full workflow | About six hours on Apple MPS in the clean-clone run |

For a grader independently verifying the recorded final score in a fresh clone, run `.venv/bin/python run.py verify-score --data-dir data`. This intentionally reads the supplied labels again, logs that verification before access, and accepts only the exact previously scored prediction file and SHA-256 hash. It is an audit of the fixed score, not permission to score a new candidate or tune on the test set. The project team has not run this extra verification on the real labels.

On 10 December 2026, a clean clone of commit `d9c2b78` was installed from the pinned requirements and run with `python run.py all --model gru --variant remove_numeric_and_time --epochs 6`. The run completed using only `eventflow_train.csv` and the unlabeled `eventflow_test.csv`; it did not include or open `eventflow_test_labels.csv`. The six unit tests and `experiments/check_numbers.py` passed in that clone.

The fresh MPS refit produced probabilities that were close to, but not byte-identical with, the frozen scored file. Do not replace the frozen scored predictions with this rerun. No test labels were opened and no new test score was calculated; the recorded final score remains 1.55737. See `M013` in `docs/JOURNAL.md` for the comparison.

`results/experiments.csv` holds runs, their configurations and held-out prediction-loss artifacts. `results/numbers.json` is generated from the records. Earlier records flagged historical in the JSON have superseded uncertainty estimates; use current runs for reporting.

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

OpenAI Codex was used as a coding assistant to draft, edit, debug and review implementation code, tests and experiment scripts (`run.py`, `src/`, `tests/` and `experiments/`). It also assisted with organizing and drafting technical documentation, the report, presentation and oral-preparation materials (`docs/`, `report/`, `deck/` and the separate `prep/` folder).

Giorgi Kekenadze led the project and made the substantive decisions about its problem framing, infrastructure and architecture, validation design, experimental methodology, model selection and interpretation of results. He reviewed the code, results and final materials. No AI-generated model weights, external model APIs, pretrained models or external training data were used for prediction.

Project repository (public): https://github.com/Giorgi31/eventflow-one-man-army
