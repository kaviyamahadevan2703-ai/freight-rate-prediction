"""Score the original hybrid and the improved ensemble on the SAME Nov-Dec records, once actual labels exist.
Inputs: a labels CSV with columns load_id,posted_rate (e.g. whatever Spotter returns). Nothing is estimated or invented:
if the labels file is missing or has no matching rows the script stops. Never modifies prediction files.
  python verification/score_nov_dec.py --labels path/to/nov_dec_actuals.csv
"""
import argparse, os, sys, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--original", default="validation_predictions.csv")
ap.add_argument("--improved", default="improved_model/outputs/validation_predictions.csv"); ap.add_argument("--dates-file", default="data/validation.csv")
ap.add_argument("--out-dir", default="verification/nov_dec_scores"); a = ap.parse_args()
if not os.path.isfile(a.labels): sys.exit("ERROR: no labels file -> accuracy cannot be calculated. Nothing was estimated.")
lab = pd.read_csv(a.labels); col = "posted_rate" if "posted_rate" in lab else ("actual_rate" if "actual_rate" in lab else None)
if col is None or "load_id" not in lab: sys.exit("ERROR: labels file needs columns load_id and posted_rate")
dates = pd.read_csv(a.dates_file, usecols=lambda c: c in ("load_id", "date", "pickup", "delivery", "equipment", "distance")); dates["date"] = pd.to_datetime(dates["date"])
o = pd.read_csv(a.original).rename(columns={"predicted_rate": "pred_original"}); n = pd.read_csv(a.improved).rename(columns={"predicted_rate": "pred_improved"})
d = lab[["load_id", col]].rename(columns={col: "actual"}).merge(o, on="load_id").merge(n, on="load_id").merge(dates, on="load_id"); d = d[d.actual.notna() & (d.actual > 0)]
if d.empty: sys.exit("ERROR: no labelled rows matched the prediction files -> accuracy cannot be calculated.")
d["month"] = d.date.dt.to_period("M").astype(str); d["date"] = d["date"].dt.strftime("%Y-%m-%d")
def M(y, p): e = p - y; ape = np.abs(e / y); return dict(MAE=np.abs(e).mean(), MAPE_pct=100 * ape.mean(), MdAPE_pct=100 * np.median(ape), RMSE=np.sqrt((e ** 2).mean()), mean_signed_error=e.mean())
rows = []
for m, g in list(d.groupby("month")) + [("ALL", d)]:
    for name, c in (("original_hybrid", "pred_original"), ("improved_ensemble", "pred_improved")): rows.append(dict(month=m, model=name, n=len(g), **M(g.actual.values, g[c].values)))
S = pd.DataFrame(rows); os.makedirs(a.out_dir, exist_ok=True); S.round(4).to_csv(f"{a.out_dir}/metrics_by_month.csv", index=False); pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
d["err_original"] = d.pred_original - d.actual; d["err_improved"] = d.pred_improved - d.actual; d.round(3).to_csv(f"{a.out_dir}/actual_vs_predicted.csv", index=False)
for c, nm in (("err_original", "original"), ("err_improved", "improved")):
    top = d.reindex(d[c].abs().sort_values(ascending=False).index).head(20); top.round(2).to_csv(f"{a.out_dir}/largest_errors_{nm}.csv", index=False)
print("\n20 largest errors of the improved model:"); print(d.reindex(d.err_improved.abs().sort_values(ascending=False).index).head(20)[["load_id", "date", "pickup", "delivery", "distance", "actual", "pred_original", "pred_improved", "err_improved"]].round(1).to_string(index=False))
dd = d.copy(); dd["win_improved"] = dd.err_improved.abs() < dd.err_original.abs(); print(f"\nimproved ensemble closer than original on {100*dd.win_improved.mean():.1f}% of the {len(dd)} rows")
