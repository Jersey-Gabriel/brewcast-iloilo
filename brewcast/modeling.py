"""Preprocessing + the model zoo compared in BrewCast.

Every candidate is ONE scikit-learn estimator that takes the raw engineered
feature table and returns predictions in CUPS. Preprocessing lives inside the
estimator, so the saved model file already contains the exact transformations
the web app must apply (requirement 4.1 "Model persistence").

Candidates
----------
mlr         Multiple Linear Regression, raw target                (BASELINE)
mlr_log     Multiple Linear Regression, log target                (baseline variant)
rf          Random Forest Regression                              (ensemble)
gb          Gradient Boosting Regression                          (ensemble)
hybrid_rf   Linear log-trend + Random Forest on the residual      (HYBRID)
hybrid_gb   Linear log-trend + Gradient Boosting on the residual  (HYBRID)

WHY THE HYBRIDS EXIST: sales grow every year. Tree models predict by averaging
values they saw in training, so on a future (higher) year they under-predict.
The hybrid lets a tiny linear model carry the growth trend and lets the tree
model learn everything else - see the diagram in docs/HYBRID_MODEL.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


# ----------------------------------------------------------------- preprocessing
def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """One-hot encode categoricals, scale continuous numerics, pass binaries.

    * OneHotEncoder(drop="first") avoids the dummy-variable trap for the linear
      models (the dropped level becomes the reference: City Proper / Monday).
    * Levels are fixed in config, and unknown levels raise an error instead of
      silently producing a wrong forecast.
    * StandardScaler is fitted on TRAINING data only (inside the Pipeline), so
      no information from validation/test folds leaks into the scaling.
    """
    cat = [c for c in C.CATEGORICAL if c in feature_columns]
    num = [c for c in C.SCALED if c in feature_columns]
    binary = [c for c in feature_columns if c not in cat and c not in num]
    transformers = []
    if cat:
        transformers.append((
            "cat",
            OneHotEncoder(categories=[C.CATEGORY_LEVELS[c] for c in cat],
                          drop="first", handle_unknown="error", sparse_output=False),
            cat,
        ))
    if num:
        transformers.append(("num", StandardScaler(), num))
    if binary:
        transformers.append(("bin", "passthrough", binary))
    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")


def _pipeline(feature_columns, estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feature_columns)), ("model", estimator)])


def _log_target(regressor) -> TransformedTargetRegressor:
    """Fit on log(cups), predict back in cups. Sales behave multiplicatively
    (a promo adds ~16%, not +N cups), which a log target models naturally."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log,
                                      inverse_func=np.exp, check_inverse=False)


# -------------------------------------------------------------------- the hybrid
class TrendResidualRegressor(RegressorMixin, BaseEstimator):
    """Hybrid model: linear log-trend per branch + a residual model.

    Stage 1  log(cups) ~ branch + days_since_start        (LinearRegression)
    Stage 2  residual model learns  log(cups) - stage-1 prediction  from every
             OTHER feature (weather, events, calendar...). It never sees the
             trend column, so it cannot be hurt by "future" values it has not seen.
    Prediction = exp(stage-1 + stage-2).
    """

    def __init__(self, residual_model=None):
        self.residual_model = residual_model

    def _trend_pipeline(self):
        prep = ColumnTransformer(
            [("branch", OneHotEncoder(categories=[C.BRANCHES], drop="first", sparse_output=False), ["branch"]),
             ("t", "passthrough", ["days_since_start"])]
        )
        return Pipeline([("prep", prep), ("lr", LinearRegression())])

    def fit(self, X: pd.DataFrame, y):
        log_y = np.log(np.asarray(y, dtype=float))
        self.trend_ = self._trend_pipeline().fit(X, log_y)
        resid = log_y - self.trend_.predict(X)
        self.residual_model_ = clone(self.residual_model).fit(X.drop(columns="days_since_start"), resid)
        return self

    def predict(self, X: pd.DataFrame):
        log_pred = self.trend_.predict(X) + self.residual_model_.predict(X.drop(columns="days_since_start"))
        return np.exp(log_pred)


# ------------------------------------------------------------------- model zoo
@dataclass
class Candidate:
    key: str
    label: str
    family: str                       # baseline | ensemble | hybrid
    build: Callable[[list[str]], BaseEstimator]
    search_space: dict = field(default_factory=dict)  # empty => nothing to tune
    notes: str = ""


_RF_SPACE = {
    "n_estimators": [200, 400],
    "max_depth": [None, 8, 16],
    "min_samples_leaf": [1, 3, 5, 10],
    "max_features": [0.5, 0.8, 1.0],
}
_GB_SPACE = {
    "n_estimators": [150, 300, 500],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.7, 0.85, 1.0],
    "min_samples_leaf": [1, 5, 10],
}


def _prefixed(space: dict, prefix: str) -> dict:
    return {f"{prefix}{k}": v for k, v in space.items()}


def _rf():
    return RandomForestRegressor(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=1)


def _gb():
    return GradientBoostingRegressor(random_state=C.RANDOM_STATE)


def _resid_cols(cols):
    return [c for c in cols if c != "days_since_start"]


def get_candidates() -> dict[str, Candidate]:
    cands = [
        Candidate("mlr", "Multiple Linear Regression (baseline)", "baseline",
                  lambda cols: _pipeline(cols, LinearRegression()),
                  notes="Raw-target OLS. The required simple baseline."),
        Candidate("mlr_log", "Multiple Linear Regression (log target)", "baseline",
                  lambda cols: _log_target(_pipeline(cols, LinearRegression())),
                  notes="Same OLS, but fitted on log(cups) so effects are multiplicative."),
        Candidate("rf", "Random Forest", "ensemble",
                  lambda cols: _pipeline(cols, _rf()),
                  _prefixed(_RF_SPACE, "model__")),
        Candidate("gb", "Gradient Boosting", "ensemble",
                  lambda cols: _pipeline(cols, _gb()),
                  _prefixed(_GB_SPACE, "model__")),
        Candidate("hybrid_rf", "Hybrid: Log-Trend + Random Forest", "hybrid",
                  lambda cols: TrendResidualRegressor(_pipeline(_resid_cols(cols), _rf())),
                  _prefixed(_RF_SPACE, "residual_model__model__")),
        Candidate("hybrid_gb", "Hybrid: Log-Trend + Gradient Boosting", "hybrid",
                  lambda cols: TrendResidualRegressor(_pipeline(_resid_cols(cols), _gb())),
                  _prefixed(_GB_SPACE, "residual_model__model__")),
    ]
    return {c.key: c for c in cands}
