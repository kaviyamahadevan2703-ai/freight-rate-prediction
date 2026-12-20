import importlib.util, sys, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore"); sys.path.insert(0, "../improved_model/experiments")
def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
orig_mod = load_mod("../model.py", "orig_model"); new_mod = load_mod("../improved_model/model.py", "new_model"); Original, FH, Ens = orig_mod.FreightModel, new_mod.FreightHybrid, new_mod.FreightEnsemble
from sklearn.model_selection import KFold
tr = pd.read_csv("../data/train_test.csv", parse_dates=["date"]); va = pd.read_csv("../data/validation.csv", parse_dates=["date"]); mo = tr.date.dt.month.values
pd.set_option("display.width", 220)
print("=== A. Is the market-index mechanism even ACTIVE on the validation file? (hinge activates only above 1.1) ===")
for n, d in (("train Jan-Oct", tr), ("train Sep-Oct", tr[mo >= 9]), ("validation Nov-Dec", va)):
    print(f"{n:20s} market_index min {d.market_index.min():.3f} mean {d.market_index.mean():.3f} max {d.market_index.max():.3f} | rows > 1.1: {(d.market_index > 1.1).sum():6d} ({100*(d.market_index > 1.1).mean():.2f}%) | missing {d.market_index.isna().sum()}")
print("validation: date-level median index range", va.groupby('date').market_index.median().agg(['min', 'max']).round(3).tolist(), "| Nov mean", va[va.date.dt.month == 11].market_index.mean().round(3), "Dec mean", va[va.date.dt.month == 12].market_index.mean().round(3))
print("\n=== B. Row-level market_index vs labels, WITHIN each date (removes the date-level market component) ===")
t = tr.copy(); inl = (t.posted_rate / t.distance).between(1, 4); t["lr"] = np.log(t.posted_rate / t.distance)
t["lr"] = t.lr - t.groupby([t.equipment, pd.qcut(t.distance, 20)]).lr.transform("median"); t["mi_dev"] = t.market_index - t.groupby("date").market_index.transform("median")
t["lr_c"] = t.lr - t.groupby("date").lr.transform("median"); t["qs_dev"] = t.quote_signal - t.groupby("date").quote_signal.transform("median")
x = t[inl].dropna(subset=["mi_dev"]); print(f"within-date corr(market_index deviation, label residual) = {x[['mi_dev','lr_c']].corr().iloc[0,1]:+.4f}  (n={len(x)}; |r| < 0.02 means no per-row label information)")
print(f"within-date corr(quote_signal deviation, label residual) = {x[['qs_dev','lr_c']].corr().iloc[0,1]:+.4f}  (for reference; quote_signal is NOT used by either model)")
print("\n=== C. What drives the ensemble-vs-original difference on the calm Sep-Oct backtest? (train Jan-Aug, test Sep+Oct pooled) ===")
a, b = tr[mo <= 8], tr[mo >= 9]; y = b.posted_rate.values; ae = lambda p: (np.abs(p - y).mean(), 100 * np.abs(p / y - 1).mean())
rows = [("original hybrid (submitted)", Original().fit(a).predict(b)), ("stable member (original architecture, fixed rounds)", FH("stable").fit(a).predict(b)),
        ("market member as shipped (hinge + recency 45d + lane TE)", FH("market").fit(a).predict(b)),
        ("  ... without recency weighting", FH("market", decay_days=None).fit(a).predict(b)),
        ("  ... without lane target encoding", FH("market", lane_te=False).fit(a).predict(b)),
        ("  ... without market hinge", FH("market", market=None).fit(a).predict(b)),
        ("  ... recency 90 days instead of 45", FH("market", decay_days=90.0).fit(a).predict(b)),
        ("final ensemble", Ens().fit(a).predict(b))]
print(pd.DataFrame([dict(variant=n, MAE=ae(p)[0], MAPE_pct=ae(p)[1]) for n, p in rows]).round(3).to_string(index=False))
print("\n=== D. Overfitting, same rows: in-sample error vs out-of-fold error (final models fit on all Jan-Oct data) ===")
res = []
for n, mk in (("original_hybrid", Original), ("improved_ensemble", Ens)):
    m = mk().fit(tr); ins = m.predict(tr); oof = np.zeros(len(tr))
    for ta, te in KFold(5, shuffle=True, random_state=0).split(tr): oof[te] = mk().fit(tr.iloc[ta]).predict(tr.iloc[te])
    yy = tr.posted_rate.values; res.append(dict(model=n, in_sample_MAE=np.abs(ins - yy).mean(), out_of_fold_MAE=np.abs(oof - yy).mean(), in_sample_MAPE=100 * np.abs(ins / yy - 1).mean(), out_of_fold_MAPE=100 * np.abs(oof / yy - 1).mean()))
r = pd.DataFrame(res); r["MAE_gap_pct"] = 100 * (r.out_of_fold_MAE / r.in_sample_MAE - 1); print(r.round(2).to_string(index=False)); r.to_csv("overfitting_same_rows.csv", index=False)
print("(note: random folds mix months, which handicaps the recency-weighted ensemble; the forward-in-time backtests above are the fairer test)")
