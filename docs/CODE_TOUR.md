# Code tour

All shapes use `B` for batch size, `T` for observed events and `C=14` for event classes. Only the final scoring function reads the test labels in the submission pipeline. Training and exploratory analysis use training histories and unlabelled test prefixes.

| File / function | Purpose | Input → output | Evidence |
|---|---|---|---|
| `run.py` | Command-line entry point; writes records and guards test scoring | CSVs and configuration → figures, logs, predictions | EDA, run ledger, eventual final test score |
| `data.py:sample_prefixes` | Match observed test-prefix lengths and choose eligible complete histories | sequence dictionary and length distribution → `(sequence_id, prefix_length)` pairs | Grouped validation sampling |
| `data.py:classical_features` | Encode causal event lags, gaps, measurements and missingness | observed prefix → one feature row | History logistic and ablations |
| `data.py:DeepPreprocessor` | Learn fold-local categorical maps and numerical scaling | training rows → per-event categorical `[T,7]` and numeric `[T,34]` | GRU and Transformer input |
| `models.py:GRUClassifier` | Update a recurrent state across the prefix | categories `[B,T,7]`, numbers `[B,T,34]`, lengths `[B]` → logits `[B,C]` | Deep sequence comparison |
| `models.py:TransformerClassifier` | Apply causally masked self-attention over the prefix | same shapes → logits `[B,C]` | Deep sequence comparison |
| `evaluate.py:cross_validate_baseline` and `cross_validate_deep` | Keep whole systems separate; fit preprocessing only inside folds | histories and test prefix lengths → per-prefix losses, probabilities and fold scores | Validation comparison |
| `evaluate.py:paired_bootstrap` | Resample systems and compare paired losses | matched per-prefix losses → improvement and standard error | Adoption decisions |
| `comparisons.py` | Recompute paired selection decisions and seed averaging in-process | matching out-of-fold predictions → logged differences and decisions | Feature, model and averaging comparisons |
| `evaluate.py:train_final_and_predict` | Refit the selected GRU and generate the test probability table | complete training systems and test prefixes → `[900,14]` probabilities | Frozen prediction file and final test result |
| `analysis.py:run` | Fit one-factor classical feature ablations and summarize errors | training data and held-out test-prefix lengths → JSON and plot | Classical fold-2 analysis |
| `generation.py:run` | Train an event-only GRU and sample continuations | training events → rollout examples, distribution diagnostics, plot | Generation study |
| `tests/test_causality.py` | Perturb future inputs and verify unchanged prefix inputs and model outputs | synthetic histories → assertions | Leakage regression check |
| `tests/test_scoring_guard.py` | Verify score budget and exact-hash grader verification using synthetic labels | temporary synthetic files → assertions | Test-access control |

`results/experiments.csv` is an append-only run ledger. `results/numbers.json` is regenerated from records; earlier records identify obsolete uncertainty calculations. `results/test_looks.csv` records the pre-control label exposure and subsequent test-scoring attempts.

The selected final model uses `feature_variant=remove_numeric_and_time`. This masks sensor readings, missingness and gap inputs but leaves their preprocessing and projection parameters in the implementation. The immutable scored prediction file is `results/runs/F-gru-20261208T172836Z-078_predictions.csv`; its SHA-256 is recorded in the final test-look row.
