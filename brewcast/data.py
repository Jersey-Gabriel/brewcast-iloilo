"""Loading, validating and splitting the S4 coffee-shop dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

REQUIRED_COLUMNS = [
    "date", "branch", "day_of_week", "is_weekend", "is_holiday", "dinagyang_period",
    "school_in_session", "rainfall_mm", "avg_temp_c", "promo_running",
    "nearby_event", "cups_sold", "revenue_php",
]


def validate_raw(df: pd.DataFrame) -> None:
    """Fail loudly if the CSV is not what the pipeline expects."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.duplicated(["date", "branch"]).any():
        raise ValueError("Dataset has duplicated (date, branch) rows.")
    unknown = set(df["branch"].unique()) - set(C.BRANCHES)
    if unknown:
        raise ValueError(f"Unknown branches found: {sorted(unknown)}")
    if df[C.TARGET].lt(0).any():
        raise ValueError("Negative cups_sold values found.")


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """Read the CSV, parse dates and sort chronologically (date, then branch)."""
    df = pd.read_csv(path, parse_dates=["date"])
    validate_raw(df)
    return df.sort_values(["date", "branch"]).reset_index(drop=True)


def time_split(df: pd.DataFrame, test_start: str = C.TEST_START):
    """Chronological train/test split. Everything before `test_start` is
    train+validation; everything from `test_start` on is the held-out test set.
    No shuffling - future rows can never leak into training."""
    cut = pd.Timestamp(test_start)
    return df[df["date"] < cut].copy(), df[df["date"] >= cut].copy()


def make_time_splits(dates, n_splits: int = C.N_CV_SPLITS, val_days: int = C.CV_VAL_DAYS):
    """Expanding-window time-series cross-validation, split by CALENDAR DATE.

    Why not sklearn's TimeSeriesSplit? It splits by row. Our table has 4 rows per
    day (one per branch), so a row-based cut can put branch A of a date in
    training and branch B of the *same* date in validation. Splitting by date
    keeps all branches of a day together.

    Fold k trains on every date before its validation window and validates on the
    next `val_days` days. With 5 folds x 60 days the validation windows cover the
    last 300 days of the training period.

    Returns a list of (train_positions, val_positions) usable as `cv=` in sklearn.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize().to_numpy()
    unique = np.sort(np.unique(d))
    n_days = len(unique)
    if n_days < (n_splits + 1) * 30:
        raise ValueError("Not enough days for the requested number of CV folds.")
    splits = []
    for i in range(n_splits):
        val_start = unique[n_days - (n_splits - i) * val_days]
        val_end = unique[n_days - (n_splits - i - 1) * val_days] if i < n_splits - 1 else None
        train_idx = np.where(d < val_start)[0]
        val_mask = d >= val_start if val_end is None else (d >= val_start) & (d < val_end)
        splits.append((train_idx, np.where(val_mask)[0]))
    return splits
