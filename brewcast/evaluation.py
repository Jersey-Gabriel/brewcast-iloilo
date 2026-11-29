"""Metrics, time-series cross-validation, and prediction-interval helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error


def regression_metrics(y_true, y_pred) -> dict:
    """Required regression metrics (MAE, RMSE, R2) + optional MAPE, all in cups."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "Bias": float(np.mean(y_pred - y_true)),  # +ve = over-forecast
    }


def cross_validate(estimator, X: pd.DataFrame, y: pd.Series, splits) -> tuple[dict, pd.Series]:
    """Run expanding-window CV. Returns (summary, out-of-fold predictions).

    A FRESH clone is fitted on each fold's training window, so the scaler and the
    model never see the validation window. Metrics are on the original (cups) scale.
    """
    fold_rows, oof = [], pd.Series(np.nan, index=X.index, name="oof_pred")
    for k, (tr, va) in enumerate(splits, start=1):
        model = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[va])
        oof.iloc[va] = pred
        fold_rows.append({"fold": k, **regression_metrics(y.iloc[va], pred)})
    folds = pd.DataFrame(fold_rows)
    summary = {
        "cv_MAE": folds["MAE"].mean(), "cv_MAE_std": folds["MAE"].std(),
        "cv_RMSE": folds["RMSE"].mean(), "cv_R2": folds["R2"].mean(),
        "cv_MAPE_%": folds["MAPE_%"].mean(), "cv_Bias": folds["Bias"].mean(),
    }
    return summary, oof


def interval_log_factors(y_true, y_pred, lower_q: float = 0.10, upper_q: float = 0.90):
    """Empirical prediction-interval factors on the log scale.

    Sales errors are proportional, so we take quantiles of log(actual / predicted)
    from out-of-fold predictions. An 80% interval is then
    [pred * exp(lo), pred * exp(hi)].
    """
    ratio = np.log(np.asarray(y_true, float) / np.asarray(y_pred, float))
    ratio = ratio[~np.isnan(ratio)]
    return float(np.quantile(ratio, lower_q)), float(np.quantile(ratio, upper_q))


def interval_coverage(y_true, y_pred, lo: float, hi: float) -> float:
    """Share of actual values that fall inside [pred*exp(lo), pred*exp(hi)]."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_true >= y_pred * np.exp(lo)) & (y_true <= y_pred * np.exp(hi))))
