import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from lib import *
tr, va = load(); mo = month(tr); P = tr.posted_rate.values
M = {k: all_models()[k] for k in ["huber_linear", "gbm_alone", "random_forest", "hybrid_original"]}
cities = sorted(set(tr.pickup) | set(tr.delivery)); print("n cities train:", len(cities), "| val-only cities:", sorted((set(va.pickup) | set(va.delivery)) - set(cities)))
rows = []
# 1) unseen cities: 6 random draws of 8 cities fully removed from training; test = loads touching them, months 9 and 10
for seed in range(6):
    ho = set(np.random.RandomState(seed).choice(cities, 8, replace=False)); touch = (tr.pickup.isin(ho) | tr.delivery.isin(ho)).values
    for k in (9, 10):
        a = tr[(mo < k) & ~touch]; b_un = tr[(mo == k) & touch]; b_se = tr[(mo == k) & ~touch]
        for n, mk in M.items():
            m = mk().fit(a)
            for kind, b in (("unseen_city", b_un), ("seen_city", b_se)):
                r = metrics(b.posted_rate.values, m.predict(b)); rows.append(dict(test="unseen_city_draws", seed=seed, month=k, model=n, subset=kind, n=len(b), **r))
g1 = pd.DataFrame(rows); g1.to_csv("gen_unseen_cities.csv", index=False)
print("\n== UNSEEN vs SEEN CITIES (6 draws x months 9,10; mean) =="); print(g1.groupby(["model", "subset"])[["MAE", "MAPE_pct", "MdAPE_pct"]].mean().round(3).unstack())
# 2) leave-one-month-out (unseen months incl. interpolation); also tests month-level shift
rows = []
for k in range(1, 11):
    a, b = tr[mo != k], tr[mo == k]
    for n, mk in M.items():
        rows.append(dict(month=k, model=n, **metrics(b.posted_rate.values, mk().fit(a).predict(b))))
g2 = pd.DataFrame(rows); g2.to_csv("gen_leave_one_month_out.csv", index=False)
print("\n== LEAVE-ONE-MONTH-OUT (mean over 10 months) =="); print(g2.groupby("model")[["MAE", "MAPE_pct", "MdAPE_pct"]].mean().round(3))
print(g2.pivot(index="month", columns="model", values="MAE").round(1))
# 3) forecast gap: train < k-g, test month k  (g=0 is the primary protocol; Nov-Dec validation is 1-2 months past the last training month)
rows = []
for g in (0, 1, 2):
    for k in (9, 10):
        a, b = tr[mo < k - g], tr[mo == k]
        for n, mk in M.items(): rows.append(dict(gap_months=g, month=k, model=n, **metrics(b.posted_rate.values, mk().fit(a).predict(b))))
g3 = pd.DataFrame(rows); g3.to_csv("gen_forecast_gap.csv", index=False)
print("\n== FORECAST GAP (months 9,10; mean MAE / MAPE) =="); print(g3.groupby(["gap_months", "model"])[["MAE", "MAPE_pct"]].mean().round(3).unstack())
