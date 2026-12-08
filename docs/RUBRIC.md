# EventFlow rubric-to-evidence map

Status key: `TODO`, `IN PROGRESS`, `DONE`, `BLOCKED`.

Team: **One man army**. Member: **Giorgi Kekenadze**. The user reports a presentation on **15 December 2026**; its time and format are not yet confirmed.

## Delivery and schedule

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Report PDF, 5-8 pages excluding cover and references | `report/report.pdf`, built from `report/report.md` | TODO |
| Team name, student names and repository link on cover | report cover template; One man army / Giorgi Kekenadze | TODO - repository URL needed |
| Repository URL shared with teaching team | `README.md` submission checklist | TODO - user action |
| One LMS submission at least two days before booked presentation slot | `docs/SUBMISSION_CHECKLIST.md`; 10 Dec midnight deadline is earlier than 13 Dec | TODO - presentation time needed |
| Presentation and individual oral preparation | `deck/`, `prep/ORAL_GUIDE.md` | TODO |
| Confirm 5-minute vs 10-minute presentation conflict | instructor confirmation recorded in journal | BLOCKED - user/instructor action |
| Confirm solo team and 15 Dec slot against published rules | instructor/group-specific confirmation recorded in journal | BLOCKED - user/instructor action |

## Written report (20% of project; weights below are within report)

| Rubric line | Weight | Evidence / artifact | Status |
|---|---:|---|---|
| Data understanding and representation design | 30% | EDA figures, preprocessing description, feature ablation | IN PROGRESS |
| Model development and comparison | 30% | Classical, GRU, Transformer comparison table and model diagrams | TODO |
| Optimisation and experimental rigor | 15% | Grouped exact-prefix-matched CV, paired bootstrap, seed-noise check, experiment log, adoption rule | IN PROGRESS |
| Results, ablations and error analysis | 15% | Final table, one-factor ablations, per-class/confusion/length figures | TODO |
| Generative event-sequence analysis | 10% | sampled rollouts, real/reference comparison, marginal/order/diversity diagnostics in `results/generation.json` | IN PROGRESS - report and deck integration/review |

## Presentation (30% of project)

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Problem, evidence, results, limitations and conclusion are clear | concise deck and speaker notes | TODO |
| All members participate equally | notes for Giorgi Kekenadze; solo-team approval unconfirmed | TODO |
| At least one rollout and main generation diagnostics | generation slide in `deck/slide_source.md` | IN PROGRESS - visual deck pending |
| A rejected hunch is explained with evidence | "What did not help" slide | TODO |

## Individual oral (40% of project)

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Explain the complete pipeline and any individual contribution | `prep/ORAL_GUIDE.md`, code map, learning logs | TODO |
| Justify choices, hyperparameters, limitations and rejected ideas | decision journal and drill cards | IN PROGRESS |
| Explain data, validation, architectures, training and generation | diagrams and board derivations in oral guide | TODO |
| Be ready for relevant submitted labs | `prep/LAB_REVIEW.md` | TODO |

## Code and reproducibility (10% of project)

| Rubric line | Weight | Evidence / artifact | Status |
|---|---:|---|---|
| Reproducibility | 50% | pinned requirements, one command, fixed seeds, fresh-clone test | IN PROGRESS |
| Code quality and experiment records | 50% | <=8 readable source files, `results/experiments.csv`, code tour | IN PROGRESS |
| No leakage / train-only fitted preprocessing |  | grouped splits, expanded causality test, fold-local encoders/scalers | IN PROGRESS - final pipeline review |
| Test-label governance |  | Two-look score budget and immutable audit in `results/test_looks.csv`; pre-control exposure candidly documented in journal | IN PROGRESS |
| AI use disclosure |  | README section, finalized by team | TODO - wording left to team |

## Backward plan (as of 7 Dec 2026)

| Date | Freeze gate | Output |
|---|---|---|
| 7 Dec | Validation design and baselines | EDA, harness, adoption rule |
| 8 Dec AM | Model comparison freeze (about 60% of remaining work time) | selected pipeline, rejected-ideas table |
| 8 Dec PM | Analysis freeze | ablations, error analysis, generation study |
| 9 Dec | Communication and reproducibility | report, deck, notes, fresh-clone rehearsal |
| 10 Dec | Submission buffer | final score once, PDF/repo/LMS checks |
