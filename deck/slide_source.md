# EventFlow - five-minute presentation source

**WORKING DRAFT.** Giorgi Kekenadze, One man army. Results labelled PENDING must be replaced with measured, reviewed results before presenting. Ablation and generation numbers are from one held-out fold. The announced presentation duration is five minutes; a group-specific email mentions ten minutes, so confirm the applicable duration. Each slide is one static block with no staged text.

## Slide 1 - EventFlow: predicting the next event

**On slide**

EventFlow  
Predicting the next operational event  
Giorgi Kekenadze - One man army

**Speaker:** Giorgi. **Time:** 0:00-0:30.

**Notes:** Each system produces a history of operational events and sensor readings. My task is to estimate a probability distribution for the next event after the observed history. There are fourteen possible classes. The score is log loss, so an incorrect prediction is especially costly when the model assigns the correct event a very small probability. I will explain how I evaluated the models, what the history adds, and what the generated sequences reveal.

## Slide 2 - Evaluation matches the prediction task

**On slide**

6,500 complete training systems  
900 observed test prefixes  
Separate systems across folds  
Match the test-prefix length distribution

**Visual:** `results/figures/eda_prefix_lengths.png`

**Speaker:** Giorgi. **Time:** 0:30-1:15.

**Notes:** The training histories are complete, whereas the test histories stop immediately before the event we want to predict. The test prefixes are generally shorter: the median is 155 events compared with 185 for complete training histories. I therefore split whole systems into training and validation folds, then construct validation prefixes using the observed test-prefix lengths. Each cutoff is drawn first, and a held-out history long enough to have a next event is selected. Every fold repeats the empirical length distribution. All imputation and scaling values come from the training fold. This avoids using the same system on both sides of the validation split. It does not prove that I know exactly how the test prefixes were generated. Source: `results/eda_summary.json`; validation artifacts in `results/runs/`.

## Slide 3 - Recent history improves the classical baseline

**On slide**

| Validation model | Log loss |
|---|---:|
| Uniform | 2.639 |
| Previous event | 1.766 |
| Current record | 1.720 |
| Recent history | 1.598 |
| GRU | 1.538 |
| Transformer | 1.558 |

*Two screening folds, one seed. Lower is better.*

**Speaker:** Giorgi. **Time:** 1:15-2:05.

**Notes:** The uniform baseline checks the output and loss calculation. The classical history model adds recent event identities and time gaps. On screening folds the GRU scores 1.5382 and 1.5390 across seeds; the Transformer scores 1.5580 and 1.5635. Against the matching history model, GRU gains are 0.05962 ± 0.00537 and 0.05882 ± 0.00506; Transformer gains are 0.03977 ± 0.00554 and 0.03423 ± 0.00542. The GRU is ahead of the Transformer by 0.01985 ± 0.00420 and 0.02458 ± 0.00406 on paired prefixes. These are screening results only; independent confirmation is in progress. Fixed-split two-seed SD is 0.00057 for GRU and 0.00391 for Transformer, a coarse estimate. Sources: `V-uniform-s2210-20261207T190239Z-017`, `V-transition-s2210-20261207T190239Z-019`, `V-template_logistic-s2210-20261207T190239Z-021`, `V-history_logistic-s2210-20261207T190239Z-023`, `D-gru-s2210-20261207T191105Z-029`, `D-gru-s2211-20261207T191106Z-030`, `D-transformer-s2210-20261207T195925Z-031`, `D-transformer-s2211-20261207T195925Z-032`, `PAIR-gru-vs-transformer-screen-seed2210` and `PAIR-gru-vs-transformer-screen-seed2211`.

## Slide 4 - Model choices and controlled tests

**On slide**

Classical: explicit event lags  
GRU: recurrent hidden state  
Transformer: masked attention  
One-fold ablation: removing older events adds 0.121 ± 0.010 loss  
Sensor differences add 0.002 ± 0.001 loss when removed  
**Final model: PENDING**

**Speaker:** Giorgi. **Time:** 2:05-2:50.

**Notes:** The classical model relies on the features I construct. The GRU reads a sequence one event at a time; the Transformer applies masked attention. On one held-out fold, removing older event identities increased classical loss by 0.121 with paired standard error 0.010; other history features, including time gaps, remained. A hunch that sensor differences would materially help did not clear the adoption bar: removing them increased loss by 0.0016, with standard error 0.0013. These ablations are preliminary single-fold evidence on the classical candidate. Deep-model confirmation is in progress and final model choice remains pending. Source: `ANALYSIS-classical-fold2-seed2210`.

## Slide 5 - Generated continuations

**On slide**

Real: RECOVERY, RECOVERY, RECOVERY, LOAD_INCREASE  
Sample: LOAD_DECREASE, RECOVERY, RECOVERY, RECOVERY  
Bigram divergence: GRU 0.036, Markov 0.030, independent 0.191  
One held-out fold; lower divergence is better

**Speaker:** Giorgi. **Time:** 2:50-3:45.

**Notes:** An event-only GRU generated four continuations of twenty events from each of one hundred held-out prefixes. Here are the first four events of one real future and one sample from that same prefix. For local ordering, the bigram divergence was 0.036 for the GRU, 0.030 for a simple transition generator and 0.191 for independent event sampling. The real-versus-real value was 0.041, based on two groups of one hundred held-out systems, and should not be treated as a precise bound. The generated unique-trigram fraction was 0.162, and 93.2% of generated five-grams appeared somewhere in training. The corresponding real five-gram rate was 93.4%; common patterns mean this does not prove copying. Each real future was repeated four times, so the real diversity fraction is not directly comparable. Source: `GEN-event-gru-20261207-reviewed`.

## Slide 6 - Conclusions and limitations

**On slide**

Recent history improves the classical validation baseline  
Final model and error analysis: **PENDING**  
The sampled GRU captures some local ordering  
The simple transition generator remains competitive

**Speaker:** Giorgi. **Time:** 3:45-5:00.

**Notes:** Recent event identities help the classical model on the tested fold. The generator produces more realistic local event ordering than independent sampling in this run, but a first-order transition model is a strong reference and longer-range quality remains unverified. The deep-model confirmation and final error analysis still need completion. The validation cutoffs match observed test lengths, although the original cutoff mechanism is unknown. I will report the test score after selecting the pipeline using training-data validation. Three example labels were accidentally displayed during initial inspection; no score or tuning decision used them, and the access is recorded. [Replace pending statements after the pipeline is frozen.]
