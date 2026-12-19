"""Rolling-origin validation + final fit + predictions (audited version).
Run from the repo root:  python corrected/run.py
Never modifies the input files in data/ ; all outputs go to --out-dir (default corrected/outputs)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model import FreightModel

ROOT = Path(__file__).resolve().parent.parent


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    ape = np.abs(e / y)
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MAPE_pct=100 * ape.mean(),
                MdAPE_pct=100 * np.median(ape), WAPE_pct=100 * np.abs(e).sum() / y.sum())


def cross_validate(train: pd.DataFrame, months=(7, 8, 9, 10)) -> pd.DataFrame:
    """Train on all months < k, test on month k (no shuffling, no future data)."""
    rows = []
    for k in months:
        a, b = train[train.date.dt.month < k], train[train.date.dt.month == k]
        p = FreightModel().fit(a).predict(b)
        rows.append(dict(fold=f"m{k}", test_month=k, n_train=len(a), n_test=len(b), **metrics(b.posted_rate.to_numpy(), p)))
    cv = pd.DataFrame(rows)
    mean = cv.drop(columns="fold").mean().to_dict(); mean["fold"] = "MEAN"
    return pd.concat([cv, pd.DataFrame([mean])], ignore_index=True)


def december_frame(chart_inputs: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Attach city coordinates (looked up from training data) so the model can score the fixed lane."""
    d = chart_inputs.copy()
    for side in ("pickup", "delivery"):
        lat, lon = f"{side}_lat", f"{side}_lon"
        g = train.groupby(side)[[lat, lon]].nunique()
        assert (g <= 1).all().all(), f"{side} coordinates are not unique per city"
        coords = train.groupby(side)[[lat, lon]].first()
        unknown = set(d[side]) - set(coords.index)
        if unknown:
            raise ValueError(f"{side} cities not in training data: {unknown}")
        d[[lat, lon]] = coords.loc[d[side]].to_numpy()
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "outputs"))
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data / "validation_predictions_template.csv")
    dec_in = pd.read_csv(data / "december_chart_inputs.csv")
    dec_in["date"] = pd.to_datetime(dec_in["date"])

    cv = cross_validate(train)
    print(cv.round(3).to_string(index=False))
    cv.to_csv(out / "cv_results_corrected_model.csv", index=False)

    model = FreightModel().fit(train)
    val_pred = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": model.predict(val).round(2)})
    submission = template[["load_id"]].merge(val_pred, on="load_id", how="left")
    assert len(submission) == len(template) and submission.predicted_rate.notna().all() and (submission.predicted_rate > 0).all()
    submission.to_csv(out / "validation_predictions.csv", index=False)

    dec = dec_in.copy()
    dec["predicted_rate"] = model.predict(december_frame(dec_in, train)).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]].to_csv(out / "december_chart_inputs.csv", index=False)
    print(f"wrote outputs to {out}")


if __name__ == "__main__":
    main()
