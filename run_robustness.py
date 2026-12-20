import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from lib import *
tr, va = load(); mo = month(tr); rpm = tr.posted_rate / tr.distance
out = []
def say(*a): print(*a, flush=True)
# ---------- LEAKAGE ----------
say("=== LEAKAGE CHECKS ===")
a, b = tr[mo < 10], tr[mo == 10]
m = Hybrid("h", "auto").fit(a)
p_full = m.predict(b); p_part = m.predict(b.iloc[:50]); p_perm = m.predict(b.sample(frac=1, random_state=1)).reindex if False else None
perm = b.sample(frac=1, random_state=1); p_perm = pd.Series(m.predict(perm), index=perm.index).loc[b.index].values
say(f"L1 batch independence: max|pred(batch)-pred(first 50)| = {np.abs(p_full[:50]-p_part).max():.2e}; max|pred(shuffled order)-pred| = {np.abs(p_full-p_perm).max():.2e}  (0 => no transductive/test-set statistics)")
sh = a.copy(); sh["posted_rate"] = np.random.RandomState(0).permutation(sh.posted_rate.values)
ps = Hybrid("h", "auto").fit(sh).predict(b); ms = metrics(b.posted_rate.values, ps); mn = metrics(b.posted_rate.values, Naive().fit(a).predict(b)); mr = metrics(b.posted_rate.values, p_full)
say(f"L2 label-shuffle: MAE shuffled-labels={ms['MAE']:.1f}, naive={mn['MAE']:.1f}, real model={mr['MAE']:.1f}  (shuffled must be >= naive, else hidden leakage via features)")
say("L3 columns consumed by feature builder:", list(Prep().fit(a).transform(b.head(2)).columns), "-> no load_id, posted_rate, market_index, quote_signal; date used only as day-of-week")
say(f"L4 train/validation identical-feature rows: 0 (checked earlier); validation-only cities handled via coordinates; Prep median learned on train fold only: {Prep().fit(a).w_med:.0f}")
out.append(dict(check="L1_batch_independence", value=float(np.abs(p_full[:50]-p_part).max())))
out.append(dict(check="L2_shuffled_MAE_vs_naive_vs_real", value=f"{ms['MAE']:.1f}/{mn['MAE']:.1f}/{mr['MAE']:.1f}"))
# ---------- OUTLIERS ----------
say("\n=== OUTLIER EFFECT (folds Jul-Oct, mean) ===")
share = pd.DataFrame({"outlier_share_pct": 100 * (~is_inlier(tr)).astype(float)}).groupby(tr.date.dt.month.values).mean().round(2).T; say("label-outlier share (rpm outside [1,4]) by month:\n", share.to_string())
keep = lambda d: is_inlier(d)
mk = {"huber_linear": lambda c=None: Huber(clip_train=c), "gbm_alone": lambda c=None: TreeOnly("g", "hgb", clip_train=c), "hybrid_original": lambda c=None: Hybrid("h", "auto", clip_train=c)}
rows = []
for n, f in mk.items():
    for variant, c in (("train_all_rows", None), ("train_outliers_removed", keep)):
        for k in (7, 8, 9, 10):
            a, b = tr[mo < k], tr[mo == k]; p = f(c).fit(a).predict(b); inl = is_inlier(b)
            rows.append(dict(model=n, train=variant, month=k, MAE_all=np.abs(p-b.posted_rate).mean(), MAE_inlier=np.abs(p-b.posted_rate)[inl].mean(), MAPE_all=100*np.abs(p/b.posted_rate-1).mean(), MAPE_inlier=100*np.abs(p/b.posted_rate-1)[inl].mean(), MdAPE_all=100*np.median(np.abs(p/b.posted_rate-1))))
o = pd.DataFrame(rows); o.to_csv("rob_outliers.csv", index=False); say(o.groupby(["model", "train"]).mean(numeric_only=True).drop(columns="month").round(3))
# ---------- WEIGHT HANDLING / MISSING ----------
say("\n=== WEIGHT: sign flips & missing values (hybrid, folds Jul-Oct) ===")
rows = []
for k in (7, 8, 9, 10):
    a, b = tr[mo < k], tr[mo == k]
    for lab, prep in (("abs+median (original)", Prep(True, False)), ("raw weight (negatives kept)", Prep(False, False)), ("abs+median+missing_indicator", Prep(True, True))):
        m = Hybrid("h", "auto", prep=prep).fit(a); p = m.predict(b); e = np.abs(p - b.posted_rate).values
        for sub, msk in (("all", np.ones(len(b), bool)), ("negative_weight_rows", (b.weight < 0).values), ("missing_weight_rows", b.weight.isna().values), ("normal_weight_rows", ((b.weight > 0)).values)):
            rows.append(dict(variant=lab, month=k, subset=sub, n=int(msk.sum()), sumAE=e[msk].sum()))
w = pd.DataFrame(rows).groupby(["variant", "subset"]).agg(n=("n", "sum"), sumAE=("sumAE", "sum")); w["MAE"] = (w.sumAE / w.n).round(2); say(w[["n", "MAE"]].unstack(0)); w.to_csv("rob_weight.csv")
# stress test: extra random missing weights injected at TEST time only
say("\n=== STRESS TEST: inject extra missing weights into test rows (hybrid vs gbm_alone vs huber) ===")
rows = []; rng = np.random.RandomState(0)
for k in (7, 8, 9, 10):
    a, b = tr[mo < k], tr[mo == k]; models = {n: f().fit(a) for n, f in {"huber_linear": mk["huber_linear"], "gbm_alone": mk["gbm_alone"], "hybrid_original": mk["hybrid_original"]}.items()}
    for frac in (0.0, 0.1, 0.3, 1.0):
        bb = b.copy(); drop = rng.rand(len(bb)) < frac; bb.loc[drop, "weight"] = np.nan
        for n, m in models.items(): rows.append(dict(model=n, frac_missing=frac, month=k, MAE=np.abs(m.predict(bb) - b.posted_rate).mean()))
s = pd.DataFrame(rows).groupby(["model", "frac_missing"]).MAE.mean().unstack().round(2); say(s); s.to_csv("rob_stress_missing.csv")
# ---------- validation set input sanity ----------
say("\n=== VALIDATION-SET PREDICTION SANITY (original saved predictions) ===")
po = pd.read_csv("../backup_original/validation_predictions_original.csv").merge(va[["load_id", "distance", "equipment"]], on="load_id")
r = po.predicted_rate / po.distance
say("NaN:", po.predicted_rate.isna().sum(), "| min/max pred:", po.predicted_rate.min(), po.predicted_rate.max(), "| rpm pred quantiles:", r.quantile([0, .01, .5, .99, 1]).round(3).tolist(), "| train rpm quantiles (clean):", rpm[is_inlier(tr)].quantile([0, .01, .5, .99, 1]).round(3).tolist())
