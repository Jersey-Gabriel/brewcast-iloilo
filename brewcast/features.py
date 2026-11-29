"""Feature engineering shared by training, the notebook and the web app.

The single entry point is `engineer_features`. It turns a table that has at
least: date, branch, rainfall_mm, avg_temp_c, promo_running, nearby_event
(+ optionally is_holiday / dinagyang_period / school_in_session) into the model
input table. Calendar columns that are missing are derived from the date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- calendar rules
def is_holiday_date(ts: pd.Timestamp) -> bool:
    return (ts.month, ts.day) in C.HOLIDAYS


def holiday_name(ts: pd.Timestamp) -> str | None:
    return C.HOLIDAYS.get((ts.month, ts.day))


def is_dinagyang_date(ts: pd.Timestamp) -> bool:
    return C.DINAGYANG_START <= (ts.month, ts.day) <= C.DINAGYANG_END


def is_school_in_session(ts: pd.Timestamp) -> bool:
    md = (ts.month, ts.day)
    return not any(start <= md <= end for start, end in C.SCHOOL_BREAKS)


def calendar_flags(ts) -> dict:
    """Calendar facts for a single date (used by the app to pre-fill the form)."""
    ts = pd.Timestamp(ts)
    return {
        "day_of_week": ts.day_name(),
        "is_weekend": int(ts.dayofweek >= 5),
        "is_holiday": int(is_holiday_date(ts)),
        "holiday_name": holiday_name(ts),
        "dinagyang_period": int(is_dinagyang_date(ts)),
        "school_in_session": int(is_school_in_session(ts)),
    }


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive every calendar flag from `date` (returns a copy)."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["day_of_week"] = dates.dt.day_name()
    out["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    out["is_holiday"] = dates.map(is_holiday_date).astype(int)
    out["dinagyang_period"] = dates.map(is_dinagyang_date).astype(int)
    out["school_in_session"] = dates.map(is_school_in_session).astype(int)
    return out


# ------------------------------------------------------------ feature engineering
def engineer_features(df: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    """Build the model input table.

    Engineered features and WHY they exist
    --------------------------------------
    days_since_start : trend. Sales grow ~7-8% per year, and linear models can
                       extrapolate it; tree models cannot (see notebook Sec. 5).
    doy_sin/doy_cos  : smooth yearly seasonality (candidate, tested by ablation).
    is_payday        : 15th / end-of-month "kinsenas/katapusan" payday effect
                       (candidate, tested by ablation).

    `revenue_php` and `cups_sold` are never part of the output (no leakage).
    """
    feature_columns = feature_columns or C.FEATURE_SETS[C.FEATURE_SET]
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    # Fill any calendar column the caller did not supply.
    derived = add_calendar_features(d)
    for col in ["day_of_week", "is_weekend", "is_holiday", "dinagyang_period", "school_in_session"]:
        if col not in d.columns:
            d[col] = derived[col]
    # day_of_week / is_weekend always follow the date so they can never disagree.
    d["day_of_week"] = derived["day_of_week"]
    d["is_weekend"] = derived["is_weekend"]

    X = pd.DataFrame(index=d.index)
    X["branch"] = d["branch"].astype(str)
    X["day_of_week"] = d["day_of_week"].astype(str)
    for col in ["is_weekend", "is_holiday", "dinagyang_period",
                "school_in_session", "promo_running", "nearby_event"]:
        X[col] = d[col].astype(int)
    X["rainfall_mm"] = d["rainfall_mm"].astype(float)
    X["avg_temp_c"] = d["avg_temp_c"].astype(float)
    X["days_since_start"] = (d["date"] - pd.Timestamp(C.SERIES_START)).dt.days.astype(float)
    doy = d["date"].dt.dayofyear.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["is_payday"] = ((d["date"].dt.day == 15) | d["date"].dt.is_month_end).astype(int)
    return X[feature_columns]


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Past-sales features per branch: yesterday, same weekday last week, and the
    mean of the previous 7 days. `shift` guarantees only PAST values are used.

    These are used ONLY in the notebook's ablation study. The deployed app does not
    use them because a manager forecasting next week does not know next week's
    "yesterday" - and the ablation shows they add almost no accuracy anyway."""
    d = df.sort_values(["branch", "date"]).copy()
    g = d.groupby("branch")["cups_sold"]
    d["lag_1"] = g.shift(1)
    d["lag_7"] = g.shift(7)
    d["roll_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    return d.sort_values(["date", "branch"]).reset_index(drop=True)
