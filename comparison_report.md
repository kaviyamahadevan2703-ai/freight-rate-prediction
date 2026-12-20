# Original vs improved model: comparison report

All numbers come from `cv_results.csv` / `model_comparison.csv` (rolling-origin folds: train on every earlier month, test on the next month; identical folds for every model). Nothing here is estimated.

## Headline (the metric you quoted: mean of the Jul-Oct folds)
| Metric | Original hybrid, Jul-Oct | Improved ensemble, Jul-Oct | Change |
|---|---|---|---|
| MAE ($) | 101.7 | 96.1 | -5.5% |
| MAPE (%) | 4.39 | 4.16 | -5.2% |
| Median APE (%) | 1.78 | 1.51 | -14.9% |
| RMSE ($) | 626.1 | 625.6 | -0.1% |

![per-fold](comparison_per_fold.png)

## Per fold, original hybrid vs improved ensemble
| Test month | Orig MAE | New MAE | MAE chg | Orig MAPE | New MAPE | MAPE chg | Fold role |
|---|---|---|---|---|---|---|---|
| Apr | 129.2 | 84.2 | -34.8% | 6.05 | 4.43 | -26.9% | untouched_early |
| May | 160.6 | 112.2 | -30.1% | 7.09 | 5.18 | -27.1% | tuning |
| Jun | 212.4 | 174.8 | -17.7% | 7.86 | 6.40 | -18.6% | tuning |
| Jul | 118.1 | 99.6 | -15.7% | 4.68 | 3.96 | -15.3% | tuning |
| Aug | 93.9 | 89.2 | -4.9% | 4.30 | 4.10 | -4.8% | tuning |
| Sep | 95.7 | 97.1 | +1.4% | 3.93 | 3.98 | +1.1% | seen_after_tuning |
| Oct | 99.2 | 98.7 | -0.5% | 4.64 | 4.61 | -0.6% | seen_after_tuning |

The improved ensemble is better in 6 of 7 folds and never more than 1.4% worse. **The gain is concentrated in months where the market moved a lot (Apr, May, Jun, Jul). In the calm months (Sep, Oct) it is statistically a tie with the original** (paired bootstrap below).

## Paired bootstrap vs the original hybrid (resampling whole days; negative = improved is better)
| period | dMAE | MAE_ci_lo | MAE_ci_hi | dMAPE_pts | MAPE_ci_lo | MAPE_ci_hi |
|---|---|---|---|---|---|---|
| Jul-Oct (comparable to original claim) | -5.684 | -7.444 | -3.852 | -0.231 | -0.3 | -0.16 |
| Sep-Oct (most recent, closest to Nov-Dec) | 0.417 | -0.393 | 1.313 | 0.007 | -0.025 | 0.041 |
| all 7 folds Apr-Oct | -22.062 | -25.274 | -18.851 | -0.852 | -0.97 | -0.73 |

## All models, identical folds
| Model | Jul-Oct MAE | Jul-Oct MAPE% | Jul-Oct MdAPE% | Jul-Oct RMSE | Sep-Oct MAE | Apr-Oct MAE | Folds better than orig (of 7) | Worst fold vs orig % | Fit s | Predict s | Size KB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original_hybrid (submitted) | 101.72 | 4.39 | 1.78 | 626.11 | 97.45 | 129.87 | 0 | 0.0 | 1.26 | 0.07 | 612.0 |
| huber_only | 115.4 | 5.19 | 2.45 | 628.88 | 113.38 | 138.84 | 0 | 16.49 | 0.7 | 0.01 | 49.0 |
| gbm_alone | 102.42 | 4.43 | 1.8 | 626.61 | 98.28 | 130.12 | 2 | 1.0 | 1.2 | 0.12 | 1050.0 |
| random_forest | 109.32 | 4.76 | 2.06 | 628.19 | 106.16 | 134.52 | 1 | 9.67 | 9.53 | 0.22 | 32962.0 |
| huber + market + recency | 115.18 | 5.2 | 2.45 | 630.32 | 124.32 | 121.3 | 3 | 40.03 | nan | nan | nan |
| gbm_alone + market + recency | 103.62 | 4.48 | 1.84 | 628.23 | 112.12 | 106.09 | 4 | 21.22 | 2.94 | 0.13 | 1060.0 |
| random_forest + market + recency | 110.14 | 4.82 | 2.0 | 628.94 | 116.23 | 113.83 | 4 | 27.11 | 7.83 | 0.2 | 19580.0 |
| hybrid + market(linear) + recency (no lane TE) | 100.92 | 4.39 | 1.77 | 627.69 | 111.04 | 108.45 | 5 | 29.55 | nan | nan | nan |
| hybrid + market(linear) + recency + lane TE | 100.13 | 4.36 | 1.75 | 627.76 | 110.91 | 107.64 | 5 | 30.32 | nan | nan | nan |
| market_member (hinge market + recency + lane TE) | 96.84 | 4.21 | 1.56 | 626.05 | 101.13 | 108.09 | 4 | 15.27 | 1.99 | 0.07 | 463.0 |
| stable_member (original architecture, fixed rounds) | 101.73 | 4.39 | 1.78 | 626.2 | 97.36 | 130.08 | 1 | 0.36 | nan | nan | nan |
| IMPROVED ENSEMBLE (final) | 96.14 | 4.16 | 1.52 | 625.65 | 97.89 | 107.97 | 6 | 1.42 | 4.89 | 0.18 | 1554.0 |

Columns "+ market + recency" give the plain GBM / forest / Huber the same market-index and recency advantage, so the comparison is not tilted toward the hybrid design.

## Read this before relying on the numbers
* Design choices were made on the May-Aug folds. The Sep fold (+30% worse for my first design) then motivated the hinge variant and the ensemble, so **Sep-Oct are not a clean hold-out any more**. Only April was never used for any decision. Every fold-level number is therefore somewhat optimistic; the genuinely unseen test is Nov-Dec.
* My pre-declared selection rule (best mean subject to worst fold <= +10%) technically favoured averaging the original with the *linear*-market model (mean change -15.5%, worst fold +9.5%). I shipped the hinge version instead (mean -13.9%, worst fold +1.4%, tie on Sep-Oct) because consistency was the stated goal. That is a judgement call; the 1.6-point difference is within fold-to-fold noise.
* Validation inputs have a market_index range (mean 0.927) similar to Sep-Oct training months, i.e. a calm regime. **If Nov-Dec stays calm, expect an outcome close to the original model (roughly +/-1%), not a 5% gain.** The improvement shows up when the market level shifts.


## Post-verification update (see `verification/nov_dec_verification_report.md`)
* No Nov-Dec actuals exist in the uploaded data, so Nov-Dec accuracy has **not** been measured; every number above is from earlier-month backtests.
* The validation file's `market_index` never exceeds 1.099, so the market hinge of the improved ensemble is inactive for all Nov-Dec rows. In the Sep-Oct backtest that mimics Nov-Dec (train Jan-Aug), the original hybrid was about 2% better in MAE (97.8 vs 99.9) and 0.07 MAPE points better. The statement above that a calm Nov-Dec should give "about the original's performance, within +/-1%" was too generous: the evidence points to the original being equal or marginally better in this regime.
* The Jul-Oct gain (-5.5% MAE) is real in those months, but it came from periods when the market index was high.
