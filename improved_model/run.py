"""Train the improved ensemble, run rolling validation, write validation + December predictions.
From the repo root:  python improved_model/run.py
Never modifies data/ or any original file; outputs go to improved_model/outputs/ (or --out-dir)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model import FreightEnsemble, FreightHybrid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def metrics(y, p):
    e = p - y; ape = np.abs(e / y)
    return dict(MAE=np.abs(e).mean(), MAPE_pct=100 * ape.mean(), MdAPE_pct=100 * np.median(ape),
                RMSE=np.sqrt((e ** 2).mean()), WAPE_pct=100 * np.abs(e).sum() / y.sum())


def rolling_validation(train, months=(7, 8, 9, 10)):
    """Train on all months < k, test on month k. Same folds for the ensemble and the original architecture."""
    rows = []
    for name, make in (("improved_ensemble", FreightEnsemble), ("original_architecture", lambda: FreightHybrid("stable"))):
        for k in months:
            a, b = train[train.date.dt.month < k], train[train.date.dt.month == k]
            rows.append(dict(model=name, test_month=k, n_train=len(a), n_test=len(b), **metrics(b.posted_rate.to_numpy(), make().fit(a).predict(b))))
    cv = pd.DataFrame(rows)
    mean = cv.groupby("model").mean(numeric_only=True).reset_index().assign(test_month="MEAN")
    return pd.concat([cv, mean], ignore_index=True)


def december_frame(chart, train, validation):
    """Coordinates come from the training data; the date-level market_index comes from the validation INPUT column (no labels)."""
    d = chart.copy()
    for side in ("pickup", "delivery"):
        lat, lon = f"{side}_lat", f"{side}_lon"
        assert (train.groupby(side)[[lat, lon]].nunique() <= 1).all().all(), f"{side} coordinates not unique per city"
        coords = train.groupby(side)[[lat, lon]].first()
        unknown = set(d[side]) - set(coords.index)
        if unknown: raise ValueError(f"{side} cities not in training data: {unknown}")
        d[[lat, lon]] = coords.loc[d[side]].to_numpy()
    daily = validation.groupby("date")["market_index"].median()
    if not set(d["date"]).issubset(daily.index): raise ValueError("market_index unavailable for some December dates")
    d["market_index"] = d["date"].map(daily)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data")); ap.add_argument("--out-dir", default=str(HERE / "outputs"))
    ap.add_argument("--skip-cv", action="store_true", help="skip rolling validation (faster)")
    args = ap.parse_args(); data, out = Path(args.data_dir), Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data / "validation_predictions_template.csv")
    chart = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])

    if not args.skip_cv:
        cv = rolling_validation(train); print(cv.round(3).to_string(index=False)); cv.to_csv(out / "cv_results_run.csv", index=False)

    model = FreightEnsemble().fit(train)
    pred = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": model.predict(val).round(2)})
    sub = template[["load_id"]].merge(pred, on="load_id", how="left")
    assert len(sub) == len(template) and sub.predicted_rate.notna().all() and (sub.predicted_rate > 0).all()
    sub.to_csv(out / "validation_predictions.csv", index=False)

    dec = chart.copy(); dec["predicted_rate"] = model.predict(december_frame(chart, train, val)).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]].to_csv(out / "december_chart_inputs.csv", index=False)
    print(f"wrote {out}/validation_predictions.csv and december_chart_inputs.csv")


if __name__ == "__main__":
    main()
