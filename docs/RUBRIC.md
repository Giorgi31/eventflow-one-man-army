# EventFlow rubric-to-evidence map

Status key: `TODO`, `IN PROGRESS`, `DONE`, `BLOCKED`.

Team: **One man army**. Member: **Giorgi Kekenadze**. The user reports a presentation on **15 December 2026**; its time and format are not yet confirmed. The public repository is `https://github.com/Giorgi31/eventflow-one-man-army`.

## Delivery and schedule

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Report PDF, 5-8 pages excluding cover and references | `report/report.pdf`, built from `report/report.md`; seven total pages | DONE - fresh-clone full reproduction remains pending |
| Team name, student names and repository link on cover | report cover; One man army / Giorgi Kekenadze and public repo URL | DONE |
| Repository URL shared with teaching team | Public repository URL in `README.md`; LMS submission remains | TODO - submit URL through LMS |
| One LMS submission at least two days before booked presentation slot | `docs/SUBMISSION_CHECKLIST.md`; 10 Dec midnight deadline is earlier than 13 Dec | TODO - presentation time needed |
| Presentation and individual oral preparation | `deck/presentation.pdf`, `deck/slide_source.md`, separate `prep/ORAL_GUIDE.md` | IN PROGRESS - Giorgi's rehearsal and review |
| Confirm any group-specific presentation timing override | course announcement specifies a 5-minute group presentation and about 10-minute individual oral | IN PROGRESS - check group-specific instructions |
| Confirm solo team and 15 Dec slot against published rules | instructor/group-specific confirmation recorded in journal | BLOCKED - user/instructor action |

## Written report (20% of project; weights below are within report)

| Rubric line | Weight | Evidence / artifact | Status |
|---|---:|---|---|
| Data understanding and representation design | 30% | EDA figures, preprocessing description, feature ablation | DONE |
| Model development and comparison | 30% | Classical, GRU and Transformer comparison and explanations | DONE |
| Optimisation and experimental rigor | 15% | Grouped exact-prefix-matched CV, paired bootstrap, seed-noise check, experiment log, adoption rule | DONE |
| Results, ablations and error analysis | 15% | Final table, one-factor ablations, per-class/confusion/length analysis | DONE |
| Generative event-sequence analysis | 10% | sampled rollouts, real/reference comparison, marginal/order/diversity diagnostics in `results/generation.json` | DONE |

## Presentation (30% of project)

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Problem, evidence, results, limitations and conclusion are clear | concise deck and speaker notes | DONE - rehearse before presenting |
| All members participate equally | notes for Giorgi Kekenadze; solo-team approval unconfirmed | BLOCKED - confirmation |
| At least one rollout and main generation diagnostics | generation slide in `deck/presentation.pdf` | DONE |
| A rejected hunch is explained with evidence | longer-schedule result in slide 4 | DONE |

## Individual oral (40% of project)

| Requirement | Evidence / artifact | Status |
|---|---|---|
| Explain the complete pipeline and any individual contribution | `prep/ORAL_GUIDE.md`, code map, learning logs | IN PROGRESS - Giorgi must complete contribution and practice |
| Justify choices, hyperparameters, limitations and rejected ideas | decision journal and drill cards | IN PROGRESS - Giorgi's review |
| Explain data, validation, architectures, training and generation | derivations in oral guide | IN PROGRESS - Giorgi's practice |
| Be ready for relevant submitted labs | `prep/LAB_REVIEW.md` | IN PROGRESS - identify actual submissions and review |

## Code and reproducibility (10% of project)

| Rubric line | Weight | Evidence / artifact | Status |
|---|---:|---|---|
| Reproducibility | 50% | pinned requirements, one command, fixed seeds; fresh-clone dependencies and tests passed | IN PROGRESS - full workflow running |
| Code quality and experiment records | 50% | <=8 readable source files, `results/experiments.csv`, code tour | DONE - full reproduction still running |
| No leakage / train-only fitted preprocessing |  | grouped splits, expanded causality test, fold-local encoders/scalers | DONE - test-label inspection incident separately recorded |
| Test-label governance |  | Two-look score budget and immutable audit in `results/test_looks.csv`; pre-control exposure candidly documented in journal | DONE |
| AI use disclosure |  | README section listing tool, uses and files | IN PROGRESS - Giorgi review |

## Backward plan (as of 7 Dec 2026)

| Date | Freeze gate | Output |
|---|---|---|
| 7 Dec | Validation design and baselines | EDA, harness, adoption rule |
| 8 Dec AM | Model comparison freeze (about 60% of remaining work time) | selected pipeline, rejected-ideas table |
| 8 Dec PM | Analysis freeze | ablations, error analysis, generation study |
| 9 Dec | Communication and reproducibility | report, deck, notes, fresh-clone rehearsal |
| 10 Dec | Submission buffer | final score once, PDF/repo/LMS checks |
