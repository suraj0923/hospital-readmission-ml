# Does feature complexity pay off?

**Decision.** Keep the compact logistic benchmark for demonstrations. Additional fields did not show a clear average precision gain for logistic regression. Boosting deserves another study before changing the application.

Run `python study.py` after the dataset download. [Full fold results](study.json) cover all 101,766 encounters. Each score comes from one of five training sets excluding that patient's entire history. Compare rows within this table only. The earlier dashboard uses a different split.

| Inputs and estimator | Pooled average precision |
|---|---:|
| Prior inpatient count alone, logistic | 0.18311 |
| Eight original counts, logistic | 0.19186 |
| Counts plus four ratios and utilization indicators, logistic | 0.19212 |
| Above plus age band, emergency admission and three medication indicators, logistic | 0.19186 |
| Same extended inputs, gradient boosting | 0.19651 |

The 95% paired patient bootstrap interval for the extended minus eight-count logistic comparison was −0.00113 to +0.00108. Resampling whole patients 400 times preserves repeated encounters. The interval conditions on fixed out-of-fold predictions and excludes uncertainty from refitting.

This is exploratory. Features were chosen after earlier work on these data. The boosted model was not tested against an independent hospital or time period. These results cannot establish clinical benefit.

For comparison, mean fold AP was 0.17179, 0.19247, 0.19295, 0.19273 and 0.19746 respectively. Pooled AP ranks observations across models fitted in different folds. Small differences in fitted scores can break ties across folds, especially with prior stays alone. Prefer the mean fold AP for ranking designs. The bootstrap interval above concerns the pooled contrast only.
