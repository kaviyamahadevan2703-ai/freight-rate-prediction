# Freight Rate Prediction Challenge

## Project Overview

This project predicts the freight load rate (USD) using lane information, distance, equipment type, weight, and pickup date.

The objective is to build a reliable machine learning model that estimates freight prices accurately using historical shipment data.

## Primary Model: Hybrid Regression Model

The primary submission uses a Hybrid Machine Learning model combining:

1. **Huber Linear Regression** – Captures the main relationship between distance, equipment, weight, and weekday.
2. **Gradient Boosting Regressor** – Learns nonlinear residual patterns using pickup and delivery coordinates and weight.

The target variable is:

`log(posted_rate / distance)`

The final prediction is converted back into USD.

## Model Architecture

### Stage 1 – Huber Regression
- Cubic spline transformation of log distance.
- Equipment category encoding.
- Weight feature.
- Day-of-week features.
- Robust regression to reduce the influence of outliers.

### Stage 2 – Gradient Boosting
- HistGradientBoostingRegressor.
- Absolute-error loss.
- Pickup and delivery coordinates.
- Weight information.

## Validation Strategy

A rolling-origin time-based validation approach was used to avoid data leakage.

The model was evaluated on July, August, September, and October.

### Primary Model Results

| Metric | Result |
|---|---:|
| Mean MAE | $101.70 |
| Mean MAPE | 4.39% |
| Median APE | 1.78% |
| Mean RMSE | $626.1 |

The Hybrid model performed better than the individual models tested under the same validation folds.

## Improved Model – Alternative

An improved ensemble model is also included in the `improved_model/` directory.

It combines two model members using a geometric mean and introduces:
- Market index hinge features.
- Recency-weighted training.
- Lane target encoding.
- Gradient boosting residual learning.

### Improved Model Results

| Model | MAE | MAPE |
|---|---:|---:|
| Original Hybrid | $101.7 | 4.39% |
| Improved Ensemble | $96.1 | 4.16% |

The improved ensemble performed better across the July–October validation folds. However, the original Hybrid model is retained as the primary submission because it performed slightly better in the September–October backtest, which more closely resembles the November–December task.

## How to Run the Project

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Run the Primary Model

```bash
python run.py
```

This generates:
- `validation_predictions.csv`
- December predictions in `data/december_chart_inputs.csv`
- `cv_results.csv`

### 3. Validate Predictions

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates the prediction files and generates the December chart.

## Project Structure

```text
freight-rate-prediction/
│
├── README.md
├── model.py
├── run.py
├── score.py
├── requirements.txt
├── validation_predictions.csv
├── cv_results.csv
│
├── data/
│   ├── README.md
│   └── december_chart_inputs.csv
│
├── scorer_results/
│   └── candidate_december.png
│
└── improved_model/
    ├── README.md
    ├── model.py
    ├── run.py
    └── requirements.txt
```

## Data Privacy

The original Spotter assessment datasets are not included in this public repository.

The following files must be supplied locally to reproduce the training and validation process:

- `train_test.csv`
- `validation.csv`
- `validation_predictions_template.csv`

These files are assessment materials and are intentionally kept private.

## Limitations

- November–December accuracy has not been measured because actual labels are unavailable.
- Extreme freight-rate observations are difficult to predict.
- Unseen cities and routes can reduce prediction accuracy.
- Market-level changes may affect future freight rates.

All reported validation metrics are based on earlier-month backtests. No November–December accuracy is claimed.

## Conclusion

This project demonstrates a hybrid machine learning approach to freight rate prediction, combining robust linear regression and gradient boosting.

The original Hybrid model is retained as the primary submission, while the improved ensemble is provided as an alternative for comparison and further experimentation.
