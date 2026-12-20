import glob, pickle, numpy as np, pandas as pd
from lib import *
tr, va = load(); P = tr.posted_rate
res = pd.concat([pd.read_csv(f) for f in glob.glob("res_folds_*.csv")]); oof = {}
for f in glob.glob("oof_*.pkl"): oof.update(pickle.load(open(f, "rb")))
order = ["naive_median", "huber_linear", "gbm_alone", "random_forest", "extra_trees", "hybrid_original", "hybrid_fixed_iter"]
res["model"] = pd.Categorical(res.model, order, ordered=True); res = res.sort_values(["model", "test_month"])
res.to_csv("cv_results_per_fold_all_models.csv", index=False)
prim = res[res.test_month.between(7, 10)]; supp = res[res.test_month.between(4, 6)]
cols = ["MAE", "RMSE", "MAPE_pct", "MdAPE_pct", "WAPE_pct", "inlier_MAE", "inlier_MAPE_pct", "inlier_MdAPE_pct", "fit_s", "predict_s"]
sp = prim.groupby("model", observed=True)[cols].mean().round(3); ss = supp.groupby("model", observed=True)[["MAE", "MAPE_pct", "MdAPE_pct"]].mean().round(3)
pd.set_option("display.width", 250)
print("=== PRIMARY folds (Jul-Oct), mean of 4 monthly folds ==="); print(sp)
print("\n=== SUPPLEMENTARY folds (Apr-Jun; not used for any design choice) ==="); print(ss)
# pooled OOF over primary folds + cluster bootstrap by date
idx = tr.index[(tr.date.dt.month >= 7)]
pool = pd.DataFrame({m: pd.concat([oof[(m, k)] for k in (7, 8, 9, 10)]) for m in order}).loc[idx]
y = P.loc[idx]; d = tr.date.loc[idx]
ae = pool.sub(y, axis=0).abs(); ape = ae.div(y, axis=0)
byd_ae = ae.groupby(d).sum(); byd_ape = ape.groupby(d).sum(); cnt = ae.groupby(d).size().values
rng = np.random.default_rng(0); nd = len(cnt); B = 4000; draw = rng.integers(0, nd, (B, nd))
def boot(tab, a, b):
    ta, tb = tab[a].values, tab[b].values
    diff = np.array([(ta[i].sum() - tb[i].sum()) / cnt[i].sum() for i in draw])
    return diff.mean(), np.percentile(diff, 2.5), np.percentile(diff, 97.5), (diff < 0).mean()
print("\n=== Paired day-cluster bootstrap, pooled Jul-Oct (diff = A - B; negative => A better) ===")
rows = []
for a, b in [("hybrid_original", "gbm_alone"), ("hybrid_original", "huber_linear"), ("hybrid_original", "random_forest"), ("hybrid_original", "extra_trees"), ("hybrid_original", "hybrid_fixed_iter"), ("gbm_alone", "random_forest"), ("gbm_alone", "huber_linear")]:
    m1 = boot(byd_ae, a, b); m2 = boot(byd_ape, a, b)
    rows.append(dict(A=a, B=b, dMAE=m1[0], MAE_lo=m1[1], MAE_hi=m1[2], P_A_better_MAE=m1[3], dMAPE_pct=100 * m2[0], MAPE_lo=100 * m2[1], MAPE_hi=100 * m2[2], P_A_better_MAPE=m2[3]))
bt = pd.DataFrame(rows).round(3); print(bt.to_string(index=False)); bt.to_csv("bootstrap_pairs.csv", index=False)
# pooled metrics
pm = pd.DataFrame({m: metrics(y.values, pool[m].values) for m in order}).T.round(3); print("\n=== POOLED Jul-Oct ==="); print(pm)
# build the cv_results.csv deliverable: per-model mean over primary folds + per-fold rows
out = res[res.test_month.between(7, 10)][["model", "fold", "test_month", "n_train", "n_test", "MAE", "RMSE", "MAPE_pct", "MdAPE_pct", "WAPE_pct", "inlier_MAE", "inlier_MAPE_pct", "inlier_MdAPE_pct", "fit_s", "predict_s"]].copy()
mean = prim.groupby("model", observed=True)[["n_train", "n_test"] + cols].mean().reset_index(); mean["fold"] = "MEAN_Jul-Oct"; mean["test_month"] = np.nan
out = pd.concat([out, mean[out.columns]]); out.round(4).to_csv("cv_results_new.csv", index=False)
pickle.dump(pool, open("pool_primary.pkl", "wb"))
