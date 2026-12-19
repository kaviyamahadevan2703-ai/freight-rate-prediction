"""Freight rate model (audited version).

Two stages, both trained on log(rate per mile):
  1. Huber-robust linear model: cubic spline of log(distance), equipment, weight, day of week.
  2. Gradient-boosted trees (absolute-error loss) fitted to the stage-1 residual, using
     pickup/delivery coordinates and weight.

Changes vs. the original model.py (see README "Audit"):
  * early stopping is explicitly OFF with a fixed number of boosting rounds. The original relied on
    scikit-learn's early_stopping="auto", which silently held out a random 10% of the training rows.
  * the weight-imputation median is learned from the training data instead of a hard-coded 31,000.
  * input validation (unknown equipment, bad dates/distances, missing columns) fails loudly.
  * misleading function name `haversine_free_features` replaced by a class with explicit fit/transform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import SplineTransformer

EQUIPMENT = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
INPUT_COLUMNS = ["distance", "equipment", "weight", "date"] + GEO


class FreightModel:
    def __init__(self, n_knots=8, huber_epsilon=1.2, gbm_iter=300, gbm_lr=0.05,
                 gbm_leaves=31, gbm_min_leaf=100, gbm_l2=5.0, seed=0):
        self.n_knots, self.huber_epsilon = n_knots, huber_epsilon
        self.gbm_params = dict(max_iter=gbm_iter, learning_rate=gbm_lr, max_leaf_nodes=gbm_leaves,
                               min_samples_leaf=gbm_min_leaf, l2_regularization=gbm_l2)
        self.seed = seed

    # ---------- features ----------
    @staticmethod
    def _check(df: pd.DataFrame) -> None:
        missing = [c for c in INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        if not (df["distance"] > 0).all():
            raise ValueError("distance must be positive and non-null")
        if df["date"].isna().any():
            raise ValueError("date contains missing/invalid values")
        if df[GEO].isna().any().any():
            raise ValueError("coordinates contain missing values")
        unknown = set(df["equipment"].dropna().unique()) - set(EQUIPMENT)
        if unknown or df["equipment"].isna().any():
            raise ValueError(f"unknown or missing equipment: {unknown or 'NaN'}")

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check(df)
        X = pd.DataFrame(index=df.index)
        X["logd"] = np.log(df["distance"].astype(float))
        # ~0.6% of weights are sign-flipped (validated: |w| scores far better than raw w on those rows)
        X["w"] = df["weight"].abs().fillna(self.w_median_)
        X["eq"] = df["equipment"].map(EQUIPMENT)
        X["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
        for c in GEO:
            X[c] = df[c]
        return X

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        eq = pd.get_dummies(X["eq"]).reindex(columns=[0, 1, 2], fill_value=0).to_numpy()[:, 1:]
        dow = pd.get_dummies(X["dow"]).reindex(columns=range(7), fill_value=0).to_numpy()[:, 1:]
        w = ((X["w"] - self.w_median_) / 8000.0).to_numpy()[:, None]
        return np.hstack([self.spline_.transform(X[["logd"]]), eq, w, dow]).astype(float)

    # ---------- fit / predict ----------
    def fit(self, train: pd.DataFrame) -> "FreightModel":
        train = train.assign(date=pd.to_datetime(train["date"]))
        self.w_median_ = float(train["weight"].abs().median())   # learned on training data only
        X = self._features(train)
        y = np.log(train["posted_rate"] / train["distance"])
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=3, include_bias=False).fit(X[["logd"]])
        D = self._design(X)
        self.linear_ = HuberRegressor(epsilon=self.huber_epsilon, alpha=0, max_iter=1000).fit(D, y)
        self.gbm_cols_ = GEO + ["w"]
        self.gbm_ = HistGradientBoostingRegressor(
            loss="absolute_error", early_stopping=False, random_state=self.seed, **self.gbm_params
        ).fit(X[self.gbm_cols_], y - self.linear_.predict(D))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = df.assign(date=pd.to_datetime(df["date"]))
        X = self._features(df)
        log_rpm = self.linear_.predict(self._design(X)) + self.gbm_.predict(X[self.gbm_cols_])
        return np.exp(log_rpm) * df["distance"].to_numpy(dtype=float)
