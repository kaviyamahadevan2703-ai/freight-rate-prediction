"""Improved freight-rate model = geometric-mean ensemble of two hybrid members.

Both members predict log(rate per mile) with a Huber linear stage followed by a gradient-boosted residual stage.
  * "stable"  member: the original architecture (no market information, all history equally weighted, fixed boosting rounds).
  * "market"  member: (1) market_index enters the linear stage as a HINGE max(index - 1.1, 0) (the index only moves rates
                      when the market is hot, see README), (2) recency weighting exp(-age/45 days) so the price level follows
                      the most recent regime, (3) shrunken out-of-fold target encoding of the pickup>delivery lane.
The ensemble hedges month-level price-level uncertainty: the two members tend to make opposite-signed level errors.
No labels from validation/test data are ever used. The market member reads the `market_index` input column of the batch
passed to predict() to build a date-level series; missing values fall back to the date median / interpolation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer

EQUIPMENT = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
INPUT_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date"] + GEO

PROFILES = {
    "stable": dict(market=None, decay_days=None, lane_te=False, gbm_cols=GEO + ["w"],
                   gbm=dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5.0)),
    "market": dict(market="hinge", decay_days=45.0, lane_te=True, gbm_cols=GEO + ["w", "logd", "eq", "dow"],
                   gbm=dict(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0)),
    # experiment-only variant (linear market term) kept for the comparison tables
    "market_linear": dict(market="linear", decay_days=45.0, lane_te=True, gbm_cols=GEO + ["w", "logd", "eq", "dow"],
                          gbm=dict(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0)),
}


class FreightHybrid:
    def __init__(self, profile="market", hinge_at=1.1, te_k=20.0, n_knots=8, huber_epsilon=1.2, seed=0, **overrides):
        self.profile, self.hinge_at, self.te_k, self.n_knots, self.huber_epsilon, self.seed = profile, hinge_at, te_k, n_knots, huber_epsilon, seed
        self.cfg = {**PROFILES[profile], **overrides}

    # ------------------------------------------------------------ inputs / features
    @staticmethod
    def _check(df):
        missing = [c for c in INPUT_COLUMNS if c not in df.columns]
        if missing: raise ValueError(f"missing input columns: {missing}")
        if not (df["distance"] > 0).all(): raise ValueError("distance must be positive and non-null")
        if df["date"].isna().any(): raise ValueError("date contains missing/invalid values")
        if df[GEO].isna().any().any(): raise ValueError("coordinates contain missing values")
        bad = set(df["equipment"].dropna().unique()) - set(EQUIPMENT)
        if bad or df["equipment"].isna().any(): raise ValueError(f"unknown or missing equipment: {bad or 'NaN'}")

    def _market(self, df):
        """Row-level market index: own value, else date-level median (batch + training history), else interpolation."""
        own = df.groupby("date")["market_index"].median().dropna() if "market_index" in df else pd.Series(dtype=float)
        hist = self.market_hist_[~self.market_hist_.index.isin(own.index)]
        series = pd.concat([hist, own]).sort_index()
        idx = pd.date_range(min(series.index.min(), df["date"].min()), max(series.index.max(), df["date"].max()))
        date_level = df["date"].map(series.reindex(idx).interpolate(limit_direction="both"))
        row = df["market_index"].fillna(date_level) if "market_index" in df else date_level
        return row.fillna(self.market_median_).to_numpy()

    def _frame(self, df):
        self._check(df)
        X = pd.DataFrame(index=df.index)
        X["logd"] = np.log(df["distance"].astype(float))
        X["w"] = df["weight"].abs().fillna(self.w_median_)          # sign-flipped weights -> abs (validated)
        X["eq"] = df["equipment"].map(EQUIPMENT).astype(float)
        X["dow"] = df["date"].dt.dayofweek
        for c in GEO: X[c] = df[c]
        if self.cfg["market"]: X["mi"] = self._market(df)
        return X

    def _design(self, X):
        eq = pd.get_dummies(X["eq"]).reindex(columns=[0.0, 1.0, 2.0], fill_value=0).to_numpy()[:, 1:]
        dow = pd.get_dummies(X["dow"]).reindex(columns=range(7), fill_value=0).to_numpy()[:, 1:]
        cols = [self.spline_.transform(X[["logd"]]), eq, ((X["w"] - self.w_median_) / 8000.0).to_numpy()[:, None], dow]
        if self.cfg["market"] == "hinge": cols.append(np.maximum(X["mi"].to_numpy() - self.hinge_at, 0.0)[:, None])
        if self.cfg["market"] == "linear": cols.append((X["mi"].to_numpy() - 1.0)[:, None])
        return np.hstack(cols).astype(float)

    @staticmethod
    def _lane(df): return df["pickup"] + ">" + df["delivery"]

    def _te(self, lane, resid):
        g = pd.DataFrame({"k": lane.to_numpy(), "r": resid}).groupby("k")["r"].agg(["sum", "size"])
        return g["sum"] / (g["size"] + self.te_k)

    # ------------------------------------------------------------ fit / predict
    def fit(self, train):
        train = train.assign(date=pd.to_datetime(train["date"]))
        self.w_median_ = float(train["weight"].abs().median())
        if self.cfg["market"]:
            self.market_hist_ = train.groupby("date")["market_index"].median().dropna()
            self.market_median_ = float(train["market_index"].median())
        X = self._frame(train); y = np.log(train["posted_rate"] / train["distance"]).to_numpy()
        sw = np.ones(len(train))
        if self.cfg["decay_days"]:
            sw = np.exp(-(train["date"].max() - train["date"]).dt.days.to_numpy() / self.cfg["decay_days"]); sw = sw / sw.mean()
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=3, include_bias=False).fit(X[["logd"]])
        D = self._design(X)
        self.linear_ = HuberRegressor(epsilon=self.huber_epsilon, alpha=0, max_iter=1000).fit(D, y, sample_weight=sw)
        resid = y - self.linear_.predict(D)
        G = X[self.cfg["gbm_cols"]].copy()
        if self.cfg["lane_te"]:
            lane = self._lane(train); self.lane_te_ = self._te(lane, resid); oof = np.zeros(len(train))
            for a, b in KFold(5, shuffle=True, random_state=self.seed).split(train):   # out-of-fold encoding for training rows
                oof[b] = lane.iloc[b].map(self._te(lane.iloc[a], resid[a])).fillna(0.0).to_numpy()
            G["te_lane"] = oof
        self.gbm_ = HistGradientBoostingRegressor(loss="absolute_error", early_stopping=False, random_state=self.seed,
                                                  **self.cfg["gbm"]).fit(G, resid, sample_weight=sw)
        return self

    def predict(self, df):
        df = df.assign(date=pd.to_datetime(df["date"]))
        X = self._frame(df); G = X[self.cfg["gbm_cols"]].copy()
        if self.cfg["lane_te"]: G["te_lane"] = self._lane(df).map(self.lane_te_).fillna(0.0).to_numpy()
        return np.exp(self.linear_.predict(self._design(X)) + self.gbm_.predict(G)) * df["distance"].to_numpy(dtype=float)


class FreightEnsemble:
    """Geometric mean of the stable and market members (equal weights; no weight tuning)."""
    def __init__(self, profiles=("stable", "market")): self.members = [FreightHybrid(p) for p in profiles]
    def fit(self, train): [m.fit(train) for m in self.members]; return self
    def predict(self, df): return np.exp(np.mean([np.log(m.predict(df)) for m in self.members], axis=0))
