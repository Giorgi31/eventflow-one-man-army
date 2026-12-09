# EventFlow: Temporal Event Prediction

**AI2210 - Deep Learning & Neural Networks**  
**Team:** One man army  
**Student:** Giorgi Kekenadze  
**Repository:** https://github.com/Giorgi31/eventflow-one-man-army  
**Status:** WORKING DRAFT - NOT READY FOR SUBMISSION

> The reduced-input GRU has been selected and scored. Final reproduction checks remain pending. The ablations, error analysis and generation study each use one held-out fold. Review all code and claims before submission.

## 1. Data understanding and representation design

EventFlow asks us to predict the identity of the next event after observing a system's history. The output is a probability for each event class. A useful model must assign plausible probabilities to alternative outcomes, because log loss penalizes a confident error more strongly than an uncertain one.

The supplied training data contain complete event histories from 6,500 systems. The 900 test systems supply only observed prefixes. Complete training histories have between 120 and 250 events; test prefixes have between 90 and 220 events (EDA, `results/eda_summary.json`). Median history length is 185 in training and median prefix length is 155 in test (EDA). A validation strategy based on the final event of every complete training sequence would therefore evaluate a different distribution of positions.

![Observed prefix lengths in training and test](../results/figures/eda_prefix_lengths.png)

Training events span 14 classes, and RECOVERY accounts for 26.5% of training records (EDA). This imbalance means that accuracy alone can conceal poor probabilities for rare events. The median observed time gap is approximately 0.956 in both training and test; fifteen of the sixteen numerical input channels contain some missing values, with missing fractions of approximately 1.2% to 1.6% (EDA). The full-input candidates use time gaps instead of absolute timestamps and encode missingness alongside imputed measurements; the selected reduced model masks those inputs.

![Class frequencies](../results/figures/eda_class_balance.png)

The classical representation contains the last twelve event identities, four recent time gaps, the current categorical record, the latest numerical readings, differences from the preceding reading and missing-value indicators. The event lags preserve local order explicitly. The difference features make a change in a measurement available without requiring the classifier to infer it from absolute readings. This representation was chosen as a simple, inspectable way to use history, rather than as a claim that twelve events is optimal. The selected GRU's context-length ablations are reported in Section 4.

In the full-input deep candidates, each event is represented by categorical embeddings and normalized numerical inputs, including missingness indicators and transformed time gaps. The refrozen reduced-input GRU masks numerical readings, missingness indicators and gaps, retaining categorical event and metadata inputs plus event position (`PAIR-feature-remove_numeric_and_time-screen`, `PAIR-feature-remove_numeric_and_time-confirm`). The implementation still performs the numerical preprocessing and retains its 34-input projection: masking removes information but does not reduce the implemented preprocessing cost or parameter count.

## 2. Model development and comparison

We use three different modelling approaches. The classical candidate is multinomial logistic regression on causal history features. Its class scores are linear in the encoded features, and softmax converts the scores into a distribution. It is easy to inspect but needs explicit features to express temporal patterns.

The gated recurrent unit (GRU) model updates a hidden state as it reads each event. Its gates learn how much of the previous state to retain and how much new information to add. The final hidden state predicts the next class. The Transformer model applies causal self-attention to the observed event window. Each position can use earlier positions, while a causal mask prevents access to later ones. These architectures capture temporal interactions differently. The two deep models use the same prefix loader, training objective and evaluation procedure.

The following table reports two-fold screening results, not test scores. The selected reduced-input GRU is shown separately from the full-input candidate.

| Approach | Validation log loss | Evidence | Interpretation |
|---|---:|---|---|
| Uniform | 2.6391 | `V-uniform-s2210-20261207T190239Z-017` | Checks the 14-class output and metric |
| Previous-event transition | 1.7661 | `V-transition-s2210-20261207T190239Z-019` | Captures one-step class dependence |
| Current-record logistic regression | 1.7197 | `V-template_logistic-s2210-20261207T190239Z-021` | Adds current measurements and metadata |
| History logistic regression | 1.5978 | `V-history_logistic-s2210-20261207T190239Z-023` | Adds explicit recent history |
| Full-input GRU | 1.5382 | `D-gru-s2210-20261207T191105Z-029` | Shared sequence training loop; not the selected input variant |
| Selected reduced-input GRU | 1.5462 | `D-gru-s2210-20261208T121337Z-063` | Masks numeric and time-gap inputs |
| Causal Transformer | 1.5580 | `D-transformer-s2210-20261207T195925Z-031` | Shared sequence training loop |

On independent confirmation folds, the history model improves on current-record logistic by 0.12098 ± 0.00571 and 0.12097 ± 0.00555 for the two fixed-split seeds (`V-history_logistic-s2210-20261207T195942Z-035`, `V-history_logistic-s2211-20261207T195942Z-036`). These changes do not isolate any one feature.

On the two screening folds, full-input GRU losses are 1.53816 and 1.53896, compared with 1.55801 and 1.56354 for the Transformer. Against matched history-logistic controls, full-input GRU improvements are 0.05962 ± 0.00537 and 0.05882 ± 0.00506, and Transformer improvements are 0.03977 ± 0.00554 and 0.03423 ± 0.00542 (`D-gru-s2210-20261207T191105Z-029`, `D-gru-s2211-20261207T191106Z-030`, `D-transformer-s2210-20261207T195925Z-031`, `D-transformer-s2211-20261207T195925Z-032`). The full-input GRU improves over the Transformer by 0.01985 ± 0.00420 and 0.02458 ± 0.00406 on those same prefixes (`PAIR-gru-vs-transformer-screen-seed2210`, `PAIR-gru-vs-transformer-screen-seed2211`). These refer to full inputs and are not the refrozen reduced-input GRU.

On independent confirmation folds 2–4, the Transformer reaches 1.5517 and 1.5476 for the two seeds, improving on matched history-logistic controls by 0.0325 ± 0.0044 and 0.0366 ± 0.0044 (`D-transformer-s2210-20261208T070553Z-040`, `D-transformer-s2211-20261208T070553Z-041`).

**Refrozen selection and trade-offs.** We select a single seed-2210 GRU with a 64-event context, a six-epoch full-data refit and masked numeric and time-gap inputs. Compared with its full-input counterpart, the reduced model loses 0.00807 ± 0.00187 on screening folds and 0.00602 ± 0.00158 on confirmation folds (`PAIR-feature-remove_numeric_and_time-screen`, `PAIR-feature-remove_numeric_and_time-confirm`). Both point estimates are below the 0.010 practical threshold but exceed two SE, so the loss increase is measurable rather than within noise; the screening uncertainty interval also includes changes above 0.010, so this does not prove noninferiority. The reduced GRU's gain over the Transformer is 0.01178 ± 0.00439 in screening and 0.00991 ± 0.00356 in confirmation (`PAIR-reduced-gru-vs-transformer-screen`, `PAIR-reduced-gru-vs-transformer-confirm`). The latter is just below the practical threshold, so we do not claim practically established superiority over the Transformer. We select the GRU as the simpler architecture while acknowledging the measured input trade-off.

## 3. Optimization and experimental rigor

We split by `sequence_id` so that a system cannot appear in both training and validation. For each validation example, a prefix ends before the next event to be predicted. The cutoff length is drawn from the observed test-prefix distribution, then a held-out history long enough to contain that cutoff and its next event is selected. In each fold, the complete empirical test-length histogram is repeated four times (validation runs above). This reproduces the observed marginal distribution of test prefix lengths but does not establish that the hidden test cutoff mechanism is known. In particular, the procedure conditions on training histories having an observed event after the cutoff.

All learned preprocessing is fit on the training portion of each fold. The temporal models select an epoch using an inner split of the outer training systems, then refit on the entire outer training fold and evaluate once on its held-out systems. This separates epoch selection from outer evaluation. Model comparisons use the same sampled prefixes. We calculate the difference in per-example log loss and bootstrap whole sequences, preserving all of a selected system's paired predictions. This accounts for dependence between examples from a system.

Before the comparisons, we defined a practical adoption threshold of 0.010 log loss and required improvement greater than twice its paired bootstrap standard error. Candidates are screened on folds 0 and 1 and confirmed on folds 2 through 4. A component must also be understandable in a short oral explanation. With identical splits and cutoff samples, the sample standard deviations of the two screening-seed losses are approximately 0.00057 for the GRU and 0.00392 for the Transformer (the four deep screening runs above). Two seeds give only a coarse noise estimate. The initial seed comparison changed splits as well as model seeds and must not be presented as a pure model-seed noise estimate.

On the reduced-input candidate, averaging two seeds improved loss by 0.00499 ± 0.00128, below the practical threshold (`AVG-gru-remove_numeric_and_time-screen-2210-2211`). Allowing a 12-epoch maximum rather than six worsened loss by 0.00162 ± 0.00076 (`PAIR-reduced-gru-12-vs-6-screen`). Both were rejected on the candidate intended for submission, satisfying the two-failure stop rule. These are screening results, not confirmation-fold results.

In a one-fold learning curve of the earlier full-input GRU, using 25%, 50% and 100% of training systems yielded 1.5622, 1.5385 and 1.5116 (`CURVE-gru-25-20261208T115944Z-048`, `CURVE-gru-50-20261208T120055Z-049`, `D-gru-s2210-20261208T070840Z-044`). Smaller training sets also received fewer optimizer updates under the fixed epoch cap, so this combines changes in data and training budget; it motivates considering a full-data refit but does not isolate the effect of data size.

The reported metric is multiclass log loss:

**log loss = -(1/N) sum over i of log p(i, true class).**

An implementation assigns the same class order to every prediction, clips numerical probabilities away from zero, and averages over examples. The reference checks are approximate: the project brief quotes about 2.64 for uniform probabilities, 1.81 for a transition table, and 1.75 for a current-row logistic baseline. The two-fold validation values in the table above fall in the same range, although they are not scores on the common test set.

## 4. Results, ablations and error analysis

**Final predictive result:** The refrozen reduced-input GRU obtained test log loss **1.55737**, after the prediction file was frozen and the test look was recorded (`results/test_looks.csv`). The predeclared uniform sanity score was 2.63906. These are one-time common test-set results, not validation estimates.

**Controlled ablations.** On one held-out fold with seed 2210, we retrained variants of the selected reduced-input GRU and compared matched predictions with its full-context baseline. Positive changes indicate worse loss; uncertainty is a paired sequence-bootstrap standard error, not variability across folds.

| Change from selected GRU | Change in log loss ± paired SE |
|---|---:|
| Context length 1 instead of 64 | +0.21173 ± 0.01079 |
| Context length 4 instead of 64 | +0.06388 ± 0.00621 |
| Remove event identity | +0.06825 ± 0.00607 |
| Remove metadata | -0.00226 ± 0.00345 |

These one-fold results show that shorter recurrent context and removal of event identity hurt in this setting (`ABL-gru-context_1-20261208T172716Z-076`, `ABL-gru-context_4-20261208T172722Z-077`, `ABL-gru-remove_event-20261208T172938Z-080`). The event-identity ablation retains correlated metadata, so it does not isolate every proxy for event type. Removing metadata slightly improved loss but fell below the practical threshold and is uncertain (`ABL-gru-remove_metadata-20261208T172945Z-081`); we did not use this post-freeze result to change the model. Numeric and gap interventions on the selected model are no-ops because those channels are already masked, and provide no new evidence of feature importance.

**Error analysis.** On the same held-out fold, the selected GRU has per-class log loss 0.465 on 1,134 RECOVERY targets and 4.455 on 22 CONTROL_ALERT targets (`ANALYSIS-gru-20261208T172849Z-079`). The most frequent confusion is a true MAINTENANCE_CHECK predicted as COOLING_FAULT, 99 out of 475 MAINTENANCE_CHECK targets. Loss is 1.439 for prefix lengths 90–119 (864 predictions) and 1.542 for lengths 180–220 (1,104 predictions). These descriptive differences do not establish that length causes errors; class and system mix can differ between bins (`ANALYSIS-gru-20261208T172849Z-079`).

The cutoff-matching procedure is an approximation to the unseen test construction, and repeated prefixes from the same system are correlated. Clustered uncertainty addresses the latter dependence in validation but does not establish that test systems and training systems are identically distributed.

## 5. Generative event-sequence analysis

A next-event classifier can generate a continuation by sampling from its predicted class distribution, appending the sampled event to the history, and repeating the process. Greedy selection produces only one path and does not show the model's range of possible outcomes. If future sensor readings are unavailable during a rollout, an event-only temporal model can be trained for this analysis.

**Procedure and results.** We trained an event-only GRU from scratch on 5,200 training-fold systems, then sampled four continuations of 20 events for each of 100 held-out prefixes of 90 events (`GEN-event-gru-20261207-reviewed`). We compare the resulting 400 samples with held-out real futures, a first-order transition generator and an independent event-frequency generator. The same 100 real futures are each repeated four times to match sample counts; therefore the apparent 400 real sequences are only 100 independent systems. Another 100 real futures provide the real-versus-real reference. Each real set has only 100 independent systems, so this is a limited reference rather than a precision bound.

| Diagnostic | Real vs real | Reference generator | Temporal generator |
|---|---:|---:|---:|
| Event-frequency JS divergence (bits) | 0.0048 | Markov 0.0028; independent 0.0038 | 0.0067 |
| Bigram JS divergence (bits) | 0.0415 | Markov 0.0298; independent 0.1913 | 0.0358 |
| Unique trigram fraction | 0.0821* | Markov 0.1797; independent 0.1985 | 0.1624 |
| Training five-gram match fraction | 0.9338* | Markov 0.8716; independent 0.6275 | 0.9322 |

*The real values are affected by repeating each real continuation four times; direct diversity comparisons are inappropriate. Five-gram matching counts the fraction of generated or real five-grams observed anywhere in the training histories. Common short patterns make these rates high, so they do not establish copying or its absence. All results are from a single held-out split (`GEN-event-gru-20261207-reviewed`).

For one prefix, the real future begins RECOVERY, RECOVERY, RECOVERY, LOAD_INCREASE, while one sampled continuation begins LOAD_DECREASE, RECOVERY, RECOVERY, RECOVERY (`GEN-event-gru-20261207-reviewed`). The GRU's aggregate bigram divergence is lower than the independent generator's in this run, but the Markov reference is also strong. These statistics cover local ordering only: they do not validate longer-range structure or establish significant differences.

## Test-set use and reproducibility

Development uses training histories and the observed, unlabelled test-prefix lengths. During initial inspection, the header and three example test labels were displayed before the access controls were established. No score, aggregate, training or tuning decision used those labels. The incident is recorded in the test-look log and must be stated plainly. The predeclared uniform sanity look scored 2.63906 and the refrozen selected model's final look scored 1.55737; the scoring log records purpose and prediction hash (`results/test_looks.csv`).

The repository will contain the code, dependency file, experiment log, instructions, output probabilities and analysis artifacts needed to reproduce the frozen result. A fresh-clone reproduction is **PENDING**. The repository link and, if private, instructor access must be supplied before submission.

## References

1. AI2210 course project brief, *EventFlow: Temporal Event Prediction*, supplied with the assignment.
