"""Shared audit library: every candidate model exposes fit(train_df) / predict(df) -> dollars."""
from __future__ import annotations
import time, numpy as np, pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestRegressor,
                              ExtraTreesRegressor)
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import SplineTransformer

D = "../data/"
EQ = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

def load():
    tr = pd.read_csv(D + "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(D + "validation.csv", parse_dates=["date"])
    return tr, va

class Prep:
    """Stateless-except-for-train-median feature builder (median learned on TRAIN only)."""
    def __init__(self, abs_weight=True, w_indicator=False):
        self.abs_weight, self.w_indicator = abs_weight, w_indicator
    def fit(self, df):
        w = df.weight.abs() if self.abs_weight else df.weight
        self.w_med = float(w.median()); return self
    def transform(self, df):
        X = pd.DataFrame(index=df.index)
        X["logd"] = np.log(df.distance.astype(float))
        w = df.weight.abs() if self.abs_weight else df.weight
        X["w"] = w.fillna(self.w_med)
        if self.w_indicator: X["w_na"] = df.weight.isna().astype(int)
        eq = df.equipment.map(EQ)
        if eq.isna().any(): raise ValueError("unknown equipment category")
        X["eq"] = eq; X["dow"] = df.date.dt.dayofweek
        for c in GEO: X[c] = df[c]
        return X

def _target(df): return np.log(df.posted_rate / df.distance)
def _back(df, log_rpm): return np.exp(log_rpm) * df.distance.values

class Naive:
    """Median rate-per-mile by equipment x distance quintile (sanity floor)."""
    name = "naive_median"
    def fit(self, df):
        self.edges = np.quantile(df.distance, [0, .2, .4, .6, .8, 1.0]); self.edges[0] = 0; self.edges[-1] = 1e9
        k = self._k(df); self.t = (df.posted_rate / df.distance).groupby([df.equipment, k]).median(); return self
    def _k(self, df): return pd.cut(df.distance, self.edges, labels=False)
    def predict(self, df):
        idx = pd.MultiIndex.from_arrays([df.equipment, self._k(df)])
        return self.t.reindex(idx).values * df.distance.values

class LinearDesign:
    def __init__(self, n_knots=8): self.n_knots = n_knots
    def fit(self, X):
        self.sp = SplineTransformer(n_knots=self.n_knots, degree=3, include_bias=False).fit(X[["logd"]])
        self.wm = float(X.w.median()); return self
    def __call__(self, X):
        eq = pd.get_dummies(X["eq"]).reindex(columns=[0, 1, 2], fill_value=0).values[:, 1:]
        dow = pd.get_dummies(X["dow"]).reindex(columns=range(7), fill_value=0).values[:, 1:]
        cols = [self.sp.transform(X[["logd"]]), eq, ((X.w - self.wm) / 8000).values[:, None], dow]
        if "w_na" in X: cols.append(X[["w_na"]].values)
        return np.hstack(cols).astype(float)

class Huber:
    name = "huber_linear"
    def __init__(self, prep=None, clip_train=None): self.prep = prep or Prep(); self.clip_train = clip_train
    def fit(self, df):
        if self.clip_train is not None: df = df[self.clip_train(df)]
        self.prep.fit(df); X = self.prep.transform(df); self.des = LinearDesign().fit(X)
        self.m = HuberRegressor(epsilon=1.2, alpha=0, max_iter=1000).fit(self.des(X), _target(df)); return self
    def predict(self, df): return _back(df, self.m.predict(self.des(self.prep.transform(df))))

def _hgb(early_stopping, leaf=31, it=300):
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=it, learning_rate=0.05,
        max_leaf_nodes=leaf, min_samples_leaf=100, l2_regularization=5.0, early_stopping=early_stopping, random_state=0)

class Hybrid:
    """Huber linear base + HGB on residual (geo + weight). early_stopping='auto' reproduces the ORIGINAL model."""
    def __init__(self, name="hybrid_original", early_stopping="auto", prep=None, clip_train=None):
        self.name, self.es, self.prep, self.clip_train = name, early_stopping, prep or Prep(), clip_train
    def fit(self, df):
        if self.clip_train is not None: df = df[self.clip_train(df)]
        self.prep.fit(df); X = self.prep.transform(df); self.des = LinearDesign().fit(X)
        Dm = self.des(X); y = _target(df)
        self.lin = HuberRegressor(epsilon=1.2, alpha=0, max_iter=1000).fit(Dm, y)
        self.cols = GEO + ["w"]; self.gbm = _hgb(self.es).fit(X[self.cols], y - self.lin.predict(Dm)); return self
    def predict(self, df):
        X = self.prep.transform(df)
        return _back(df, self.lin.predict(self.des(X)) + self.gbm.predict(X[self.cols]))

class TreeOnly:
    """Single tree-ensemble on raw features (no linear stage)."""
    FEATS = ["logd", "w", "eq", "dow"] + GEO
    def __init__(self, name, kind, clip_train=None, prep=None):
        self.name, self.kind, self.clip_train, self.prep = name, kind, clip_train, prep or Prep()
    def _model(self):
        if self.kind == "hgb": return _hgb(False)
        if self.kind == "rf": return RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.6, n_jobs=1, random_state=0)
        if self.kind == "et": return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.8, n_jobs=1, random_state=0)
    def fit(self, df):
        if self.clip_train is not None: df = df[self.clip_train(df)]
        self.prep.fit(df); X = self.prep.transform(df)
        self.m = self._model().fit(X[self.FEATS], _target(df)); return self
    def predict(self, df): return _back(df, self.m.predict(self.prep.transform(df)[self.FEATS]))

def all_models():
    return {
        "naive_median": lambda: Naive(),
        "huber_linear": lambda: Huber(),
        "gbm_alone": lambda: TreeOnly("gbm_alone", "hgb"),
        "random_forest": lambda: TreeOnly("random_forest", "rf"),
        "extra_trees": lambda: TreeOnly("extra_trees", "et"),
        "hybrid_original": lambda: Hybrid("hybrid_original", "auto"),
        "hybrid_fixed_iter": lambda: Hybrid("hybrid_fixed_iter", False),
    }

def metrics(y, p):
    e = p - y; ape = np.abs(e / y)
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MAPE_pct=100 * ape.mean(),
                MdAPE_pct=100 * np.median(ape), WAPE_pct=100 * np.abs(e).sum() / y.sum())

def is_inlier(df): r = df.posted_rate / df.distance; return ((r >= 1) & (r <= 4)).values

def month(df): return df.date.dt.month.values
