# Freight Rate Prediction Challenge

Predict the rate (USD) of a freight load from lane, distance, equipment, weight and date.

**Recommended (primary) submission model: the original Hybrid** (`model.py` + `run.py`): a Huber linear stage plus a gradient-boosted residual stage.
An improved ensemble is kept as an **alternative** in `improved_model/`; it is not the primary because it did slightly worse in the calm Sep-Oct backtest that resembles the Nov-Dec task (see "Validation results").

> **No November-December accuracy is claimed anywhere.** `validation.csv` has no labels and the training data ends 2025-10-31; Spotter computes the final metrics after submission. Every number below comes from earlier-month validation.

## Setup (Python 3.10+)
```bash
python -m pip install -r requirements.txt        # numpy, pandas, scikit-learn, matplotlib
```
Inputs are in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Run (primary model)
```bash
python run.py                                    # rolling validation + final fit (about 10 s)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
`run.py` writes `validation_predictions.csv` (12,000 rows: `load_id,predicted_rate`), fills `predicted_rate` in `data/december_chart_inputs.csv` and writes `cv_results.csv`. `score.py` validates both files and creates `scorer_results/candidate_december.png`. Expected output: `Validated 12,000 final predictions.` / `Validated 31 fixed December predictions.` / `Created chart: scorer_results/candidate_december.png`.
The run is deterministic: a fresh run reproduces the committed `validation_predictions.csv` and December file byte for byte.

## Model architecture (`model.py`)
Target is `log(posted_rate / distance)`; prediction is `exp(output) * distance`.
1. **Stage 1, Huber linear regression** (epsilon 1.2): cubic spline of log distance (8 knots), equipment dummies, weight, day-of-week dummies.
2. **Stage 2, HistGradientBoostingRegressor** (absolute-error loss, up to 300 rounds, learning rate 0.05, 31 leaves, min leaf 100, L2 5) fitted to the stage-1 residual using the pickup/delivery coordinates and weight. Coordinates let the model handle the 8 validation cities that never appear in training.
3. **Cleaning:** negative weights (0.6% of rows, sign flips) are replaced by their absolute value; missing weights use the training median; extreme rates (1.4% of labels) are kept (robust losses limit their influence). `market_index`, `quote_signal` and a time trend are not used.

## Validation approach
The data is time-ordered and rates follow the market, so random splits would leak. Validation is rolling-origin: for each test month k = Jul, Aug, Sep, Oct, train on all earlier months and test on month k (no shuffling; identical folds for every model compared).

## Validation results (primary model, `cv_results.csv`)
| Test month | MAE ($) | MAPE (%) | Median APE (%) | RMSE ($) |
|---|---|---|---|---|
| Jul | 117.93 | 4.68 | 2.47 | 631.7 |
| Aug | 93.77 | 4.30 | 1.64 | 613.0 |
| Sep | 95.78 | 3.93 | 1.55 | 613.1 |
| Oct | 99.31 | 4.65 | 1.46 | 646.7 |
| **Mean** | **101.70** | **4.39** | **1.78** | **626.1** |

Same folds, other models (`model_comparison.csv`): gradient boosting alone MAE 102.4 / MAPE 4.43%; random forest 109.3 / 4.76%; Huber only 115.4 / 5.19%. The hybrid is best of these. RMSE is dominated by label outliers (about 626 for every model) and is not informative.

**Backtests that mimic the Nov-Dec task** (train on earlier months, predict the next two; `verification/`):
| Train -> test | Hybrid MAE / MAPE | Improved ensemble MAE / MAPE |
|---|---|---|
| Jan-Aug -> Sep, Oct (calm, like Nov-Dec) | **97.8 / 4.31%** | 99.9 / 4.38% |
| Jan-Jun -> Jul, Aug | 103.4 / 4.38% | **93.9 / 4.01%** |
| Jan-Apr -> May, Jun (volatile market) | 199.1 / 7.98% | **151.5 / 6.10%** |

The ensemble wins only when the market moves. The validation file's `market_index` (mean 0.927, max 1.099) never reaches the 1.1 level at which the ensemble's market term activates, hence the primary recommendation.

Robustness: unseen cities and unseen routes cost about 4-5% MAE; in-sample vs out-of-fold MAE differs by 2.0% (no sign of overfitting); no label leakage mechanism found (the primary model does not use `market_index`).

## December chart
Fixed lane Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. The primary model has no market or trend inputs, so the curve is a weekday pattern from $816.74 (Sun) to $834.83 (Thu). Chart: `scorer_results/candidate_december.png`.

## Alternative model (`improved_model/`)
Geometric mean of this hybrid and a second member with a market-index hinge, 45-day recency weighting and lane target encoding. Jul-Oct: MAE 96.1 / MAPE 4.16% (vs 101.7 / 4.39%), but see the backtests above. Run: `python improved_model/run.py` (writes only to `improved_model/outputs/`). Its predictions are in `improved_model/outputs/` and also pass `score.py`.

## Limitations
* Nov-Dec accuracy is unknown until scored; backtest numbers are estimates from earlier months.
* About 1.4% of loads have extreme rates ($5-11 per mile vs a typical $2.1). They cause roughly 57% of total absolute error and are unpredictable from the inputs, so an MAE near 100 is plausible for any model.
* Month-level price shifts (3-6% in volatile months) cannot be learned from under a year of data; the primary model carries the Jan-Oct average level.
* Unseen cities (about 12% of validation loads) cost about 4-5% MAE.
* Design choices were made on the same Jan-Oct data, so fold numbers are somewhat optimistic. XGBoost, LightGBM and CatBoost were not tested (not installable in the build environment).

## Files
`model.py`, `run.py`, `score.py`, `requirements.txt` | `validation_predictions.csv` | `data/` | `cv_results.csv`, `model_comparison.csv` | `scorer_results/candidate_december.png` | `Freight_Rate_Final_Report.docx` / `.pdf` | `improved_model/` (alternative) | `verification/` (backtests, leakage and overfitting checks) | `audit/` (code audit and model comparison)
