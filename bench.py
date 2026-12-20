import sys, time, pickle, resource, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from lib import *
name = sys.argv[1]; tr, va = load()
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # MB after loading data+libs
fits = []
for _ in range(3):
    t0 = time.perf_counter(); m = all_models()[name]().fit(tr); fits.append(time.perf_counter() - t0)
preds = []
for _ in range(5):
    t0 = time.perf_counter(); m.predict(va); preds.append(time.perf_counter() - t0)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
size = len(pickle.dumps(m)) / 1024
def cx(m):
    est = [getattr(m, a) for a in ("m", "gbm", "lin") if hasattr(m, a)]
    leaves, trees, coefs = 0, 0, 0
    for e in est:
        if hasattr(e, "estimators_"): trees += len(e.estimators_); leaves += sum(t.get_n_leaves() for t in e.estimators_)
        elif hasattr(e, "_predictors"): trees += len(e._predictors); leaves += sum(p[0].get_n_leaf_nodes() if hasattr(p[0], "get_n_leaf_nodes") else int((p[0].nodes["is_leaf"]).sum()) for p in e._predictors)
        elif hasattr(e, "coef_"): coefs += len(e.coef_) + 1
    return trees, leaves, coefs
t, l, c = cx(m)
print(f"{name},{min(fits):.3f},{min(preds):.4f},{peak-base:.1f},{peak:.0f},{size:.0f},{t},{l},{c}")
