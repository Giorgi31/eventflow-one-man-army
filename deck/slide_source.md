# EventFlow - five-minute presentation source

**WORKING DRAFT.** Giorgi Kekenadze, One man army. The reduced-input GRU has been refit and scored. Ablation and generation numbers are from one held-out fold. The GitHub URL and final checks remain pending. The announced presentation duration is five minutes; a group-specific email mentions ten minutes, so confirm the applicable duration. Each slide is one static block with no staged text.

## Slide 1 - EventFlow: predicting the next event

**On slide**

EventFlow  
Predicting the next operational event  
Giorgi Kekenadze - One man army

**Speaker:** Giorgi. **Time:** 0:00-0:30.

**Spoken notes:** Each system produces a history of operational events and sensor readings. The task is to predict a probability distribution over fourteen possible next events. The score is log loss, which penalizes confident mistakes. A good system must place sensible probability on alternatives, not just select one class. I will explain how the evaluation works, why I chose the final model, and what the generated sequences reveal.

## Slide 2 - Evaluation matches the prediction task

**On slide**

6,500 complete training systems  
900 observed test prefixes  
Separate systems across folds  
Match the test-prefix length distribution

**Visual:** `results/figures/eda_prefix_lengths.png`

**Speaker:** Giorgi. **Time:** 0:30-1:15.

**Spoken notes:** Training histories are complete, while each test history stops before the event to predict. Test prefixes are shorter: the median is 155 events, versus 185 for complete training histories. I split whole systems into training and validation folds. I draw cutoff lengths from the observed test-prefix distribution, then choose held-out histories long enough to have a next event. Preprocessing statistics come only from the training fold. This avoids sharing a system across the split, but it does not prove that we know the hidden test-cutoff mechanism. I compare predictions on matched prefixes and bootstrap whole systems, preserving their correlated examples.

**Sources, not spoken:** `results/eda_summary.json`; validation artifacts in `results/runs/`.

## Slide 3 - Recent history improves the classical baseline

**On slide**

| Validation model | Log loss |
|---|---:|
| Uniform | 2.639 |
| Previous event | 1.766 |
| Current record | 1.720 |
| Recent history | 1.598 |
| Full-input GRU | 1.538 |
| Selected reduced-input GRU | 1.546 |
| Transformer | 1.558 |

*Two screening folds, one seed. Lower is better.*

**Speaker:** Giorgi. **Time:** 1:15-2:05.

**Spoken notes:** The uniform baseline checks the output and the loss calculation. A transition table uses the last event. The classical history model adds earlier event identities and measurement features. Both neural architectures improve on the classical history model. The full-input GRU has the lowest screening loss shown here. I chose a reduced-input GRU for the final pipeline, accepting a measurable loss trade-off to use fewer input types. These values are from two screening folds with one seed, not the common test set. On confirmation folds the reduced GRU's advantage over the Transformer falls just below the practical improvement threshold. It is therefore not a practically established win over the Transformer.

**Sources, not spoken:** `V-uniform-s2210-20261207T190239Z-017`, `V-transition-s2210-20261207T190239Z-019`, `V-template_logistic-s2210-20261207T190239Z-021`, `V-history_logistic-s2210-20261207T190239Z-023`, `D-gru-s2210-20261207T191105Z-029`, `D-gru-s2210-20261208T121337Z-063`, `D-transformer-s2210-20261207T195925Z-031`, `PAIR-reduced-gru-vs-transformer-confirm`.

## Slide 4 - What helped the selected GRU?

**On slide**

Context 1 instead of 64: +0.212 ± 0.011 loss  
Remove event identity: +0.068 ± 0.006 loss  
Longer reduced-GRU schedule: +0.0016 ± 0.0008 loss, rejected

**Speaker:** Giorgi. **Time:** 2:05-2:50.

**Spoken notes:** The selected GRU uses a 64-event context and masks numerical readings and gaps. On one held-out fold, retraining it with only one event increased loss by about 0.212. Removing event identity also increased loss, although correlated metadata remained. I expected a longer training schedule to help, but it slightly worsened screening loss and did not meet the adoption bar. Averaging seeds also fell short of the practical threshold. Masking the numerical channels has a measurable loss cost. The code still computes the numerical preprocessing and projection, so masking does not reduce implemented computation.

**Sources, not spoken:** `PAIR-feature-remove_numeric_and_time-screen`, `PAIR-feature-remove_numeric_and_time-confirm`, `PAIR-reduced-gru-vs-transformer-confirm`, `PAIR-reduced-gru-12-vs-6-screen`, `AVG-gru-remove_numeric_and_time-screen-2210-2211`, `ABL-gru-context_1-20261208T172716Z-076`, `ABL-gru-context_4-20261208T172722Z-077`, `ABL-gru-remove_event-20261208T172938Z-080`, `ABL-gru-remove_metadata-20261208T172945Z-081`.

## Slide 5 - Generated continuations

**On slide**

Real: RECOVERY, RECOVERY, RECOVERY, LOAD_INCREASE  
Sample: LOAD_DECREASE, RECOVERY, RECOVERY, RECOVERY  
Bigram divergence: GRU 0.036, Markov 0.030, independent 0.191  
One held-out fold; lower divergence is better

**Speaker:** Giorgi. **Time:** 2:50-3:45.

**Spoken notes:** A separate event-only GRU generated four twenty-event continuations from each of one hundred held-out prefixes. Here are the first four events of a real future and one sample from the same prefix. I compared event frequencies, event ordering and diversity. The GRU's bigram divergence is much lower than independent sampling in this run, but the simple transition generator is also strong. A separate real-versus-real comparison gives useful context, although it uses only two groups of one hundred systems. About 93 percent of generated five-grams occurred somewhere in training, close to the real reference. Common short patterns mean that this does not establish copying. Real futures were repeated, so their diversity fraction is not directly comparable.

**Sources, not spoken:** `GEN-event-gru-20261207-reviewed`.

## Slide 6 - Conclusions and limitations

**On slide**

Recent history improves the classical validation baseline  
Refrozen reduced-input GRU: final test log loss 1.55737  
The sampled GRU captures some local ordering  
The simple transition generator remains competitive

**Speaker:** Giorgi. **Time:** 3:45-5:00.

**Spoken notes:** The selected model scored 1.55737 on the final test look. Its confirmation advantage over the Transformer was just below the practical bar, so I cannot claim a practically established win. In one held-out fold, the most frequent confusion was maintenance check predicted as cooling fault, with 99 mistakes among 475 maintenance-check targets. Rare classes had relatively few examples, so their estimates are less stable. The generator's longer-range quality remains unverified. The validation cutoffs match observed test lengths, but the original cutoff process is unknown. The dataset is simulated, which limits conclusions about real operational systems. During initial inspection, three example test labels were accidentally displayed. No score or tuning decision used those examples, and the access is recorded. The uniform sanity score and final score are separately logged. The final selection was frozen before that last score was calculated.

**Sources, not spoken:** `ANALYSIS-gru-20261208T172849Z-079`, `results/test_looks.csv`.
