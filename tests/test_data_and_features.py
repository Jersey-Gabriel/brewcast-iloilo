"""Tests for data loading, chronological splitting and feature engineering."""
import numpy as np
import pandas as pd
import pytest

from brewcast import config as C
from brewcast.data import load_raw, make_time_splits, time_split
from brewcast.features import add_calendar_features, engineer_features


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_dataset_shape_and_no_missing(df):
    assert df.shape == (4384, 13)
    assert df.isna().sum().sum() == 0
    assert set(df["branch"]) == set(C.BRANCHES)


def test_calendar_rules_reproduce_dataset_flags(df):
    """The app auto-fills flags from the date, so the rules must match the data exactly."""
    derived = add_calendar_features(df)
    for col in ["day_of_week", "is_weekend", "is_holiday", "dinagyang_period", "school_in_session"]:
        assert (derived[col] == df[col]).all(), col


def test_time_split_has_no_overlap(df):
    train, test = time_split(df)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(df)


def test_cv_folds_are_chronological_and_keep_dates_together(df):
    train, _ = time_split(df)
    splits = make_time_splits(train["date"])
    assert len(splits) >= 5                                    # requirement: k >= 5
    for tr, va in splits:
        assert train["date"].iloc[tr].max() < train["date"].iloc[va].min()   # no future leakage
        assert not set(train["date"].iloc[tr]) & set(train["date"].iloc[va])  # a date is never split


def test_no_leakage_columns_in_features(df):
    for name, cols in C.FEATURE_SETS.items():
        X = engineer_features(df, cols)
        assert not set(C.LEAKAGE_COLUMNS + [C.TARGET]) & set(X.columns), name


def test_engineered_features_have_expected_values():
    raw = pd.DataFrame({"date": ["2023-01-01", "2024-01-01"], "branch": ["Jaro", "Molo"],
                        "rainfall_mm": [0.0, 5.0], "avg_temp_c": [27.0, 28.0],
                        "promo_running": [0, 1], "nearby_event": [0, 0]})
    X = engineer_features(raw, C.FEATURE_SETS["all"])
    assert X["days_since_start"].tolist() == [0.0, 365.0]
    assert X["is_holiday"].tolist() == [1, 1]                  # New Year's Day, derived
    assert X["is_payday"].tolist() == [0, 0]
    assert X["day_of_week"].tolist() == ["Sunday", "Monday"]
