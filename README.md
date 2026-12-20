# improved_model: Freight Rate Prediction, second iteration

Everything here is new; the original `model.py`, `run.py`, `validation_predictions.csv` and December predictions in the repo root are untouched (checksums verified against `backup_original/`).
See `comparison_report.md` for the original-vs-improved report (with figure) and `model_comparison.csv` / `cv_results.csv` for the raw tables.

## Setup and exact commands
```bash
python -m pip install -r improved_model/requirements.txt      # numpy, pandas, scikit-learn, matplotlib

# Train the final model, rolling validation (Jul-Oct), and write the new predictions (about 35 s on 1 CPU)
python improved_model/run.py
#   -> improved_model/outputs/validation_predictions.csv        (12,000 rows, template order)
#   -> improved_model/outputs/december_chart_inputs.csv         (31 fixed-lane December predictions)
#   -> improved_model/outputs/cv_results_run.csv                (ensemble vs original architecture, same folds)

# Validate the new files with the official scorer and create the chart
python score.py --predictions improved_model/outputs/validation_predictions.csv \
                --december-predictions improved_model/outputs/december_chart_inputs.csv \
                --output-dir improved_model/outputs/scorer_results

# Re-run every experiment (about 10 min on 1 CPU); logs and raw results land in improved_model/experiments/
cd improved_model/experiments
python step1.py && python step2.py && python step3.py && python step4.py a && python step4.py b && python step5.py && python step6.py
python compare.py "original_hybrid,orig_huber,orig_gbm_alone,huber+market+recency,gbm_alone+market+recency,hybrid+market+recency" fast
python compare.py "market_hybrid_linear,market_hybrid_hinge,stable_member (orig architecture),ENSEMBLE (final)" shipped
python compare.py "orig_random_forest,random_forest+market+recency" slow
python step7.py          # needs the fast + shipped compare runs above
for w in cities routes future missing; do python generalize.py $w; done
for m in original_hybrid orig_huber orig_gbm_alone orig_random_forest gbm_alone+market+recency random_forest+market+recency market_hybrid_hinge "ENSEMBLE (final)"; do python bench2.py "$m"; done
python aggregate_final.py
```
`step1.py` writes the baseline logs that later steps read; `compare.py` (all three runs) must precede `step7.py`, `generalize.py` and `aggregate_final.py`.

## What the final model is
Geometric mean of two members; each predicts log(rate per mile) with a Huber linear stage plus a gradient-boosted residual stage.

| | stable member | market member |
|---|---|---|
| Linear stage | spline(log distance), equipment, weight, weekday | same + **market-index hinge** `max(index - 1.1, 0)` |
| Training weights | equal | **recency**: `exp(-age / 45 days)` |
| Residual GBM features | coordinates, weight | coordinates, weight, log distance, equipment, weekday, **lane target encoding** |
| GBM | 300 rounds, lr 0.05, 31 leaves | 150 rounds, lr 0.08, 15 leaves |

Why each change (all numbers: mean of the May-Aug tuning folds unless stated; original hybrid = MAE 146.6 / MAPE 6.00):
1. **Market index in the linear stage** (MAE 146.6 -> 105.5). `market_index` is an input column in both training and validation data. The original model ignored it. It is only useful in the linear stage: handing it to the trees worked worse (101.3 vs 99.5 with it in the linear stage and recency on), since trees cannot extrapolate a level shift.
2. **Recency weighting** (105.5 -> 99.5 for tau = 45 days; no recency 104.9 vs 98.4 in the final-config ablation). At the same index level, rates drifted up through the year (low-index residual: -5% in Jan-Apr, -1.4% in May-Aug, +0.5% in Sep-Oct), and the drift and index are collinear in short histories, so a linear time trend was unstable (it destroyed Jul and Aug). Down-weighting old data lets the level follow the recent regime without extrapolating a trend.
3. **Hinge form of the index.** The index barely moves rates below about 1.1 and does above it. A purely linear term misjudged September (+30% worse than the original); the hinge cut that to +6.7%.
4. **Lane target encoding** (about -1% MAE): shrunken (k = 20) out-of-fold mean of the stage-1 residual per pickup>delivery lane; unseen lanes get 0.
5. **Ensemble with the original-architecture member.** Month-level price-level errors of the two members are often opposite in sign (April: -3.5% vs +3.5% median error), so the average cancels most of it. Equal weights; no weight tuning.

Things tried that did **not** help and were not kept (tuning folds, vs reference): distance-weighted loss (+0.2 to +0.4%), equipment-specific spline (+0.06%), day-of-month (+1.95%), haversine/detour ratio (-0.25%, noise), midpoint/delta coordinates (+0.01%), `quote_signal` (-1% alone; worse with the index), linear time trend, trailing-average index (+1.7% to +6.6% worse), 16 random GBM hyper-parameter sets (all within 98.2-99.5, a plateau), squared-error loss (+13.7%), 5 or 12 spline knots (no change).

Not run: **XGBoost, LightGBM and CatBoost are not installed in this environment and there is no network to install them**, so they were not tested. scikit-learn's `HistGradientBoostingRegressor` (the same histogram-boosting family as LightGBM) was used as the optimized GBM and was tuned (see above). Nothing is claimed about the three libraries.

## Data quality (tested on the final model, tuning folds)
* **Negative weights** (0.6% of rows): `abs()` kept. Raw signed weight is worse (+0.6% MAE overall). On negative-weight rows themselves the earlier audit measured MAE 73 with `abs()` vs 125 raw.
* **Missing weights** (0.6% train, 1.4% validation): median imputation kept. NaN-native handling in the trees: +0.01% (no difference); an indicator column earlier gave nothing.
* **Extreme rates** (1.4% of labels, rate/mile outside 1-4): unpredictable from any column (outlier share is flat across equipment, weekday, weight, market and quote deciles; only negative-weight rows are about 2x). They are about half of every model's MAE and nearly all of RMSE (about 626 for every model, so RMSE cannot tell these models apart). Training without them changed MAE by only -0.25%; they were **kept**, as the Huber and absolute-error losses already limit their influence, and they are valid observations.
* **Missing market_index** (0.8% train, 2.1% validation): filled with the date median (this batch + training history). Injecting extra missing values into test rows barely matters: ensemble MAE 96.14 -> 96.15 (10%), 96.19 (30%), 100.84 (100% missing).

## Results (cv_results.csv / model_comparison.csv; mean of the Jul-Oct folds, the same convention as your $101.7 / 4.39%)
| Model | MAE | MAPE % | Median APE % | RMSE | Fit s | Predict s (12k rows) | Size |
|---|---|---|---|---|---|---|---|
| Original hybrid (submitted) | 101.7 | 4.39 | 1.78 | 626.1 | 1.3 | 0.07 | 612 KB |
| Market member alone | 96.8 | 4.21 | 1.56 | 626.1 | 2.0 | 0.07 | 463 KB |
| **Improved ensemble (final)** | **96.1** | **4.16** | **1.52** | 625.6 | 4.9 | 0.18 | 1,554 KB |
| GBM alone | 102.4 | 4.43 | 1.80 | 626.6 | 1.2 | 0.12 | 1,050 KB |
| Random forest | 109.3 | 4.76 | 2.06 | 628.2 | 9.5 | 0.22 | 32,962 KB |
| Huber only | 115.4 | 5.19 | 2.45 | 628.9 | 0.7 | 0.006 | 49 KB |

Over all seven folds (Apr-Oct) the ensemble is better than the original in 6 of 7 folds for both MAE and MAPE; mean MAE 108.0 vs 129.9. In Jul-Oct, paired bootstrap (resampling days): MAE -5.7 (95% CI -7.4 to -3.9), MAPE -0.23 points (CI -0.30 to -0.16). In Sep-Oct alone: MAE +0.4 (CI -0.4 to +1.3), i.e. a tie.

## Generalization (identical models, Sep/Oct test months, 6 random draws; MAE)
| Test | Original | Improved ensemble |
|---|---|---|
| Seen cities / unseen cities (8 cities removed from training) | 97.1 / 101.8 | 97.6 / 102.5 |
| Seen routes / unseen routes (15% of lanes removed) | 97.1 / 100.8 | 97.6 / 101.9 |
| Forecast gap 0 / 1 / 2 / 3 months (test months Aug-Oct) | 96.3 / 94.5 / 93.1 / 101.1 | 95.0 / 95.8 / 96.9 / 105.1 |
| Weights missing in 0 / 10 / 30 / 100% of test rows (Jul-Oct) | 101.7 / 103.6 / 108.0 / 121.5 | 96.1 / 98.2 / 103.2 / 118.4 |

So: unseen cities and routes cost both models about 4-5% (nothing worse for the new one), the new model **loses its edge as the forecast gap grows** (the market member alone decays from 98.0 to 113.4 over 0-3 months, because its level is anchored to the latest training month), and heavy missing weights hurt everything.

## Limitations (please read)
* Folds are not independent evidence after tuning (see `comparison_report.md`). The only truly unseen data is Nov-Dec.
* The validation inputs look like a calm market (mean index 0.927, close to Sep-Oct). In a calm regime the improved ensemble should perform about like the original; the 5% Jul-Oct gain mainly comes from months in which the market moved.
* The model depends on `market_index` being present in the data it scores. `predict()` reads that column of the batch to build a date-level series (inputs only, never labels). For the December chart, whose inputs contain no index, `run.py` uses the date-level median of the **validation.csv input column** for each December date; the chart therefore reflects the index as well as weekday, unlike the original date-only chart.
* Ensemble cost: 3.9x the fit time and 2.5x the size of the original hybrid. Still seconds.

## Files
`model.py` (FreightHybrid, FreightEnsemble) | `run.py` | `requirements.txt` | `cv_results.csv` (every model, every fold) | `model_comparison.csv` | `comparison_report.md` + `comparison_per_fold.png` | `outputs/` (new validation and December predictions, scorer chart) | `experiments/` (all experiment code, logs `log_*.csv`, `gen_*.csv`, `bench_final.csv`, `bootstrap_final.csv`)


## Post-verification update (see `verification/nov_dec_verification_report.md`)
* No Nov-Dec actuals exist in the uploaded data, so Nov-Dec accuracy has **not** been measured; every number above is from earlier-month backtests.
* The validation file's `market_index` never exceeds 1.099, so the market hinge of the improved ensemble is inactive for all Nov-Dec rows. In the Sep-Oct backtest that mimics Nov-Dec (train Jan-Aug), the original hybrid was about 2% better in MAE (97.8 vs 99.9) and 0.07 MAPE points better. The statement above that a calm Nov-Dec should give "about the original's performance, within +/-1%" was too generous: the evidence points to the original being equal or marginally better in this regime.
* The Jul-Oct gain (-5.5% MAE) is real in those months, but it came from periods when the market index was high.
