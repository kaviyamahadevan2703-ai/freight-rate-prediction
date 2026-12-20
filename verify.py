"""Items 5 and 7: time-based backtests that mimic Nov-Dec (train on earlier months, predict the next two), overfitting
and market_index leakage checks. Uses the UNMODIFIED original model (../model.py) and the improved ensemble (../improved_model/model.py).
Nothing here writes to the original files."""
import importlib.util, sys, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
from sklearn.model_selection import KFold
def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
R = "../"; orig_mod = load_mod(R + "model.py", "orig_model"); new_mod = load_mod(R + "improved_model/model.py", "new_model")
Original, Ensemble = orig_mod.FreightModel, new_mod.FreightEnsemble
tr = pd.read_csv(R + "data/train_test.csv", parse_dates=["date"]); mo = tr.date.dt.month.values
def M(y, p):
    e = p - y; ape = np.abs(e / y); return dict(MAE=np.abs(e).mean(), MAPE_pct=100 * ape.mean(), MdAPE_pct=100 * np.median(ape), RMSE=np.sqrt((e ** 2).mean()), mean_signed_error=e.mean())
def fit_all(a): return Original().fit(a), Ensemble().fit(a)
WINDOWS = {"W1: train Jan-Aug -> test Sep,Oct (same shape as Nov,Dec)": (8, (9, 10)), "W2: train Jan-Jun -> test Jul,Aug": (6, (7, 8)), "W3: train Jan-Apr -> test May,Jun": (4, (5, 6))}
rows, fitted = [], {}
for wname, (last, tests) in WINDOWS.items():
    a = tr[mo <= last]; o, e = fit_all(a); fitted[wname] = (o, e, a)
    for k in tests:
        b = tr[mo == k]; y = b.posted_rate.values; nomi = b.drop(columns=["market_index"])
        preds = {"original_hybrid": o.predict(b), "improved_ensemble": e.predict(b), "improved_ensemble (market_index NOT given for test month)": e.predict(nomi)}
        for n, p in preds.items(): rows.append(dict(window=wname, test_month=k, model=n, n=len(b), **M(y, p)))
        if wname.startswith("W1"): 
            if k == 9: det = []
            det.append(pd.DataFrame({"load_id": b.load_id, "date": b.date.dt.date, "month": k, "pickup": b.pickup, "delivery": b.delivery, "equipment": b.equipment, "distance": b.distance, "actual_rate": y,
                                     "pred_original": preds["original_hybrid"].round(2), "pred_ensemble": preds["improved_ensemble"].round(2)}))
BT = pd.DataFrame(rows); BT.to_csv("backtest_metrics.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("=== TIME-BASED BACKTESTS (same rows for every model) ==="); print(BT.round(3).to_string(index=False))
# window-level (both test months pooled)
print("\n=== both test months pooled per window ===")
pool = []
for wname, (last, tests) in WINDOWS.items():
    b = tr[np.isin(mo, tests)]; o, e, _ = fitted[wname]; y = b.posted_rate.values
    for n, p in (("original_hybrid", o.predict(b)), ("improved_ensemble", e.predict(b)), ("improved_ensemble (market_index withheld)", e.predict(b.drop(columns=["market_index"])))): pool.append(dict(window=wname, model=n, n=len(b), **M(y, p)))
P = pd.DataFrame(pool); P.to_csv("backtest_window_pooled.csv", index=False); print(P.round(3).to_string(index=False))
# ---- actual vs predicted detail for W1 (Sep, Oct) ----
D = pd.concat(det, ignore_index=True); D["err_original"] = D.pred_original - D.actual_rate; D["err_ensemble"] = D.pred_ensemble - D.actual_rate
D["APE_original_pct"] = 100 * D.err_original.abs() / D.actual_rate; D["APE_ensemble_pct"] = 100 * D.err_ensemble.abs() / D.actual_rate
D["rate_per_mile_actual"] = D.actual_rate / D.distance; D["label_outlier(rpm<1 or >4)"] = (D.rate_per_mile_actual < 1) | (D.rate_per_mile_actual > 4)
D.round(3).to_csv("backtest_W1_sep_oct_actual_vs_predicted.csv", index=False)
print("\n=== Actual vs predicted, first 12 backtest rows (Sep-Oct; all", len(D), "rows in CSV) ===")
print(D[["load_id", "date", "pickup", "delivery", "equipment", "distance", "actual_rate", "pred_original", "pred_ensemble", "APE_original_pct", "APE_ensemble_pct"]].head(12).round(2).to_string(index=False))
big = D.reindex(D.err_ensemble.abs().sort_values(ascending=False).index).head(15)
print("\n=== 15 LARGEST ensemble errors in the backtest ==="); print(big[["load_id", "date", "pickup", "delivery", "equipment", "distance", "actual_rate", "pred_original", "pred_ensemble", "err_ensemble", "rate_per_mile_actual"]].round(2).to_string(index=False))
big.round(3).to_csv("backtest_W1_largest_errors.csv", index=False)
for n, c in (("original", "err_original"), ("ensemble", "err_ensemble")):
    ae = D[c].abs().sort_values(ascending=False); tot = ae.sum()
    print(f"{n:9s}: top 1% of rows = {100*ae.head(int(.01*len(ae))).sum()/tot:.1f}% of total abs error | top 5% = {100*ae.head(int(.05*len(ae))).sum()/tot:.1f}% | label-outlier rows ({100*D['label_outlier(rpm<1 or >4)'].mean():.1f}% of rows) = {100*D.loc[D['label_outlier(rpm<1 or >4)'], c].abs().sum()/tot:.1f}% | MAE excluding outlier rows = {D.loc[~D['label_outlier(rpm<1 or >4)'], c].abs().mean():.1f}")
print("\nmean actual / mean predicted by month (bias check):")
print(D.groupby("month")[["actual_rate", "pred_original", "pred_ensemble"]].mean().round(1))
# ---- overfitting ----
print("\n=== OVERFITTING CHECKS ===")
o, e, a = fitted[list(WINDOWS)[0]]; b = tr[np.isin(mo, (9, 10))]
ov = []
for n, m in (("original_hybrid", o), ("improved_ensemble", e)):
    ins = M(a.posted_rate.values, m.predict(a)); out = M(b.posted_rate.values, m.predict(b)); ov.append(dict(model=n, in_sample_MAE=ins["MAE"], out_of_time_MAE=out["MAE"], gap_MAE_pct=100 * (out["MAE"] / ins["MAE"] - 1), in_sample_MAPE=ins["MAPE_pct"], out_of_time_MAPE=out["MAPE_pct"]))
print("(W1 models: in-sample = Jan-Aug rows they were trained on; out-of-time = Sep-Oct)"); print(pd.DataFrame(ov).round(3).to_string(index=False))
rk = []
for n, mk in (("original_hybrid", Original), ("improved_ensemble", Ensemble)):
    p = np.zeros(len(tr))
    for ta, te in KFold(5, shuffle=True, random_state=0).split(tr): p[te] = mk().fit(tr.iloc[ta]).predict(tr.iloc[te])
    rk.append(dict(model=n, **{"random_5fold_" + k: v for k, v in M(tr.posted_rate.values, p).items() if k in ("MAE", "MAPE_pct")}))
rk = pd.DataFrame(rk); rk["time_backtest_W1_MAE"] = [P[(P.window.str.startswith("W1")) & (P.model == m)].MAE.iloc[0] for m in rk.model]; print("\nrandom 5-fold CV (all months mixed) vs forward-in-time backtest:"); print(rk.round(2).to_string(index=False))
rk.to_csv("overfitting_random_vs_time.csv", index=False); pd.DataFrame(ov).to_csv("overfitting_in_vs_out_of_sample.csv", index=False)
# ---- market_index leakage checks ----
print("\n=== MARKET_INDEX LEAKAGE CHECKS (W1 models, test = Sep-Oct) ===")
y = b.posted_rate.values; base = M(y, e.predict(b))["MAE"]; L = [dict(test="real market_index (as shipped)", MAE=base)]
bs = b.copy(); bs["market_index"] = np.random.RandomState(0).permutation(bs.market_index.values); L.append(dict(test="market_index SHUFFLED across test rows", MAE=M(y, e.predict(bs))["MAE"]))
bd = b.copy(); bd["market_index"] = bd.groupby("date").market_index.transform("median"); L.append(dict(test="market_index replaced by its DATE median (no row-level part)", MAE=M(y, e.predict(bd))["MAE"]))
L.append(dict(test="market_index withheld for test month", MAE=M(y, e.predict(b.drop(columns=['market_index'])))["MAE"]))
L.append(dict(test="original hybrid (never uses market_index)", MAE=M(y, o.predict(b))["MAE"])); print(pd.DataFrame(L).round(2).to_string(index=False)); pd.DataFrame(L).to_csv("leakage_market_index_tests.csv", index=False)
inl = ((tr.posted_rate / tr.distance).between(1, 4)).values; t2 = tr.copy(); t2["mi_date"] = t2.groupby("date").market_index.transform("median"); t2["mi_dev"] = t2.market_index - t2.mi_date
t2["res"] = np.log(tr.posted_rate / tr.distance); t2["res"] = t2.res - t2.groupby([t2.equipment, pd.qcut(t2.distance, 20)]).res.transform("median")
print(f"\nrow-level market_index deviation from its date median vs label residual (inliers): corr = {t2.loc[inl, ['mi_dev', 'res']].corr().iloc[0, 1]:.4f}  (0 = row-level index carries no per-row label information)")
d = t2[inl].groupby("date").agg(res=("res", "median"), mi=("mi_date", "first")); out = []
for lag in (-21, -14, -7, -3, 0, 3, 7, 14, 21): out.append((lag, d.res.corr(d.mi.shift(lag))))
print("daily label level vs market index shifted by lag days (positive lag = index from the PAST):", ", ".join(f"{l:+d}d: {c:.2f}" for l, c in out))
