"""Primary comparison: identical rolling-origin folds for every model; saves OOF preds + timings."""
import sys, time, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from lib import *
tr, va = load(); mo = month(tr); P = tr.posted_rate.values
names = sys.argv[1].split(",")
FOLDS = {"primary_m7": (7,), "primary_m8": (8,), "primary_m9": (9,), "primary_m10": (10,),
         "supp_m4": (4,), "supp_m5": (5,), "supp_m6": (6)}
folds = [(f"m{k}", k) for k in [4, 5, 6, 7, 8, 9, 10]]
rows, oof = [], {}
for name in names:
    mk = all_models()[name]
    for fname, k in folds:
        a, b = tr[mo < k], tr[mo == k]
        t0 = time.perf_counter(); m = mk().fit(a); tf = time.perf_counter() - t0
        t0 = time.perf_counter(); p = m.predict(b); tp = time.perf_counter() - t0
        oof[(name, k)] = pd.Series(p, index=b.index)
        r = dict(model=name, fold=fname, test_month=k, n_train=len(a), n_test=len(b), fit_s=tf, predict_s=tp, **metrics(b.posted_rate.values, p))
        inl = is_inlier(b); r.update({f"inlier_{c}": v for c, v in metrics(b.posted_rate.values[inl], p[inl]).items() if c in ("MAE", "MAPE_pct", "MdAPE_pct")})
        rows.append(r); print(name, fname, round(r["MAE"], 2), round(r["MAPE_pct"], 3), round(r["MdAPE_pct"], 3), f"fit {tf:.1f}s", flush=True)
pd.DataFrame(rows).to_csv(f"res_folds_{'_'.join(names)[:40]}.csv", index=False)
pickle.dump(oof, open(f"oof_{'_'.join(names)[:40]}.pkl", "wb"))
