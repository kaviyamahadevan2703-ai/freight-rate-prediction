# Nov-Dec 2025 accuracy verification

## 1. Can Nov-Dec accuracy be calculated? **No.**
I checked every uploaded file (`check_labels.py`, output in `check_labels_output.txt`):

| File | Rows | Has `posted_rate`? | Nov-Dec rows with an actual |
|---|---|---|---|
| train-test.csv | 48,000 | yes | **0** (dates end 2025-10-31) |
| validation.csv | 12,000 (all Nov-Dec: 5,836 Nov + 6,164 Dec) | **no** | 0 |
| validation-predictions-template.csv | 12,000 | no (empty prediction slot) | 0 |
| december-chart-inputs.csv | 31 | no (empty prediction column) | 0 |
| Microsoft_Services_Store.winmd | 5 KB Windows metadata stub | no | 0 |

So **MAE, MAPE, median APE and RMSE for November and December cannot be computed, and I have not estimated or simulated them.** The same applies to items 3 and 4 (same-record comparison on Nov-Dec, Nov-Dec actual-vs-predicted table and largest errors): they need the labels that Spotter computes after submission. When you obtain them, `score_nov_dec.py` does all of it in one command (month by month, both models on the same rows, largest errors, actual-vs-predicted CSV):
```bash
python verification/score_nov_dec.py --labels path/to/nov_dec_actuals.csv      # columns: load_id,posted_rate
```
It refuses to run (and says so) if labels are missing. I tested the tool on real Sep-Oct backtest rows only to confirm it works.

## 7. Substitute evidence: time-based backtests (labels known; NOT Nov-Dec results)
Train on earlier months, predict the next two months, same rows for every model. W1 has the same shape as the real task (train Jan-Aug, predict Sep and Oct, the way you will predict Nov and Dec after training on Jan-Oct). The original model is the untouched `model.py`; the ensemble is `improved_model/model.py`.

| Backtest window | Model | Rows | MAE $ | MAPE % | Median APE % | RMSE $ |
|---|---|---|---|---|---|---|
| W1: train Jan-Aug -> test Sep,Oct (same shape as Nov,Dec) | original_hybrid | 9523 | 97.787 | 4.308 | 1.506 | 630.508 |
| W1: train Jan-Aug -> test Sep,Oct (same shape as Nov,Dec) | improved_ensemble | 9523 | 99.881 | 4.38 | 1.598 | 631.595 |
| W1: train Jan-Aug -> test Sep,Oct (same shape as Nov,Dec) | improved ensemble, market_index withheld | 9523 | 99.887 | 4.381 | 1.598 | 631.596 |
| W2: train Jan-Jun -> test Jul,Aug | original_hybrid | 9671 | 103.36 | 4.381 | 1.849 | 622.736 |
| W2: train Jan-Jun -> test Jul,Aug | improved_ensemble | 9671 | 93.918 | 4.009 | 1.529 | 621.539 |
| W2: train Jan-Jun -> test Jul,Aug | improved ensemble, market_index withheld | 9671 | 105.568 | 4.487 | 1.994 | 622.727 |
| W3: train Jan-Apr -> test May,Jun | original_hybrid | 9696 | 199.055 | 7.984 | 5.761 | 662.762 |
| W3: train Jan-Apr -> test May,Jun | improved_ensemble | 9696 | 151.481 | 6.102 | 3.705 | 646.99 |
| W3: train Jan-Apr -> test May,Jun | improved ensemble, market_index withheld | 9696 | 136.959 | 5.525 | 3.083 | 642.764 |

W1 by month:

| Test month | Model | Rows | MAE $ | MAPE % | Median APE % | RMSE $ |
|---|---|---|---|---|---|---|
| Sep (like Nov) | original_hybrid | 4670 | 95.776 | 3.934 | 1.548 | 613.06 |
| Sep (like Nov) | improved_ensemble | 4670 | 97.074 | 3.976 | 1.554 | 613.937 |
| Oct (like Dec) | original_hybrid | 4853 | 99.724 | 4.668 | 1.467 | 646.853 |
| Oct (like Dec) | improved_ensemble | 4853 | 102.582 | 4.77 | 1.634 | 648.133 |

**What this says for Nov-Dec.** In the calm window that resembles the validation period, the original hybrid was better than the improved ensemble by about 2% MAE (97.8 vs 99.9) and 0.07 MAPE points. The ensemble was clearly better only in W2 (-9% MAE) and W3 (-24% MAE), where the market moved a lot. Caveat: Sep-Oct were looked at while I designed the ensemble, so W1 is not a pristine test either; it is simply the most relevant evidence available.

## 5a. Why the ensemble is not expected to win Nov-Dec: the market-index mechanism is inactive
Check on `validation.csv` (`verify2_output.txt`): `market_index` ranges 0.724-1.099 (mean 0.927; 0 rows above 1.1). My market member only reacts to the index above 1.1 (a hinge), so **its market term contributes exactly zero at prediction time for every Nov-Dec row** (the hinge fitted on training data still influences how the price level is estimated, but there is no market adjustment to apply). Its predictions differ from the original's only through recency weighting, lane encoding and a few extra tree features (mean absolute difference between the two submissions: $8.73, 0.31% median). On the Sep-Oct backtest, real, shuffled, date-median and withheld `market_index` all gave the same MAE (99.88, 99.88, 99.89, 99.89). In other words the +5.5% Jul-Oct gain I reported earlier came from months in which the index was high, and it does not carry over to this validation period.

## 5b. Overfitting
* Same rows, in-sample vs out-of-fold MAE (final models, 5 random folds): original 114.7 vs 117.0 (+2.0%); ensemble 107.9 vs 110.3 (+2.2%). Small, similar gaps: **no evidence of overfitting**, and the ensemble is not more overfit than the original. (Random folds handicap the recency-weighted ensemble, so this is a conservative view for it.)
* Out-of-time error (W1: 97.8 / 99.9) is close to the earlier rolling-fold estimates for those months, i.e. the training-time estimates were not inflated by overfitting. The larger error comes from the label noise below, not from the models memorising.
* The tuning itself (feature and hyper-parameter choices) used the Apr-Oct data, so fold results are mildly optimistic; that is selection bias, not model overfitting, and is why only the true Nov-Dec labels can settle the question.

## 5c. Is `market_index` leaking labels?
* **Mechanically, no leak in my code or protocol:** `market_index` is an input column that is present in `validation.csv` (which has no labels); no label from the test period is ever used, and the backtests give the model only the test month's input columns.
* **Data-level checks:** the row-level deviation of `market_index` from its date median has a small positive correlation with the within-date label residual (r = +0.078, n = 46,963; `quote_signal`, which neither model uses, shows +0.065). That is weak (0.6% of variance) but not zero, so I cannot certify that the row-level part is pure noise. It does not matter for these predictions: replacing the index with its date median changes nothing (99.88 vs 99.89 MAE), and the hinge is inactive on the validation file.
* **Look-ahead caveat for real forecasting:** if, in production, tomorrow's market index is only known after the fact, using it to forecast would be look-ahead. The assessment supplies it in the validation inputs, so using it is allowed here. The backtests show what happens without it (`improved ensemble, market_index withheld`): identical in W1, worse in W2 (105.6 vs 93.9), and in W3 better (137.0 vs 151.5), so the effect of the index depends on the regime and is not reliably positive.
* The daily label level correlates with the index at lag 0 (0.71) but equally at lags of +-7 and +-14 days (0.71), consistent with a smooth, weekly-cycling series; this cannot tell a legitimate index from a derived one, so I make no claim beyond the points above.

## 4 (substitute). Backtest actual vs predicted and the largest errors (Sep-Oct, W1)
Ten sample rows (all 9,523 rows are in `backtest_W1_sep_oct_actual_vs_predicted.csv`):

*(Example rows removed from the public copy so that no assessment data rows are published. The full version is kept privately.)*

![actual vs predicted](backtest_actual_vs_predicted.png)

The ten largest ensemble errors (every one is a label outlier; full list `backtest_W1_largest_errors.csv`):

*(Example rows removed from the public copy so that no assessment data rows are published. The full version is kept privately.)*

* Each of them is a load posted at $5-11 per mile against a typical $2.1, so $10,000-$16,000 under-predictions. Both models predict about the same value; neither can anticipate them (outlier incidence is flat across equipment, weekday, weight and market deciles).
* 1.5% of rows (rate/mile <1 or >4) cause 57-58% of the total absolute error; the top 1% of errors alone make up about 52%. MAE excluding those rows is 41.8 (original) vs 43.9 (ensemble).
* Both models under-predict on average (mean actual $2,406 vs predicted $2,361 / $2,351 in Sep) because high outliers pull the mean up and the models target the median. That is expected for an absolute-error model and is not a calibration fault.
* Therefore a Nov-Dec MAE near 100 can be expected whenever outliers occur at the usual 1.4% rate, regardless of which model you submit; RMSE (about 630) is almost entirely this noise.

## Conclusion
1. **Nov-Dec accuracy is unknown and cannot be calculated from your data.** Nothing above is a Nov-Dec number.
2. **No sign of overfitting** (2% in-sample/out-of-fold gap for both models).
3. **No label leakage mechanism found**, but one caveat: the row-level index shows a weak (r = 0.08) within-date association with labels, and a production forecast would need the index to be known in advance.
4. **My earlier expectation was too optimistic.** The ensemble's gains came from volatile months; the validation file's index is low and never crosses the 1.1 hinge, so I now expect the original to be equal or marginally better (about 0-2% MAE) on Nov-Dec. Relevant evidence: W1, +2.1% worse for the ensemble.
5. Practical advice: you have two valid submissions, and they differ by about 0.3%. If you want the choice most supported by the evidence for this regime, submit the **original**. The ensemble is a hedge against a market move that the validation inputs do not show. Neither file was modified.
