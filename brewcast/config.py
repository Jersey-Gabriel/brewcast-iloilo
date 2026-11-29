"""Central configuration for BrewCast.

NOTE FOR THE TEAM
-----------------
Every "magic number" used by more than one file lives here: file paths, the
train/test cut-off, calendar rules, feature lists, and input limits. If you
need to change something (e.g. the test period), change it here ONLY.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root so the project runs on any PC)
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "S4_iloilo_coffee_shop_daily_sales.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODEL_PATH = MODELS_DIR / "brewcast_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# --------------------------------------------------------------------------- #
# Problem definition
# --------------------------------------------------------------------------- #
TARGET = "cups_sold"
# revenue_php is only known AFTER the day's sales happen (and is ~98.7% correlated
# with cups_sold), so using it as an input would be data leakage. It is dropped.
LEAKAGE_COLUMNS = ["revenue_php"]

BRANCHES = ["City Proper", "Jaro", "Mandurriao", "Molo"]
DAYS_OF_WEEK = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]
CATEGORY_LEVELS = {"branch": BRANCHES, "day_of_week": DAYS_OF_WEEK}

# --------------------------------------------------------------------------- #
# Chronological split (time-ordered data => NO random shuffling)
# --------------------------------------------------------------------------- #
SERIES_START = "2023-01-01"   # first date in the data; "days_since_start" = 0
TRAIN_END = "2024-12-31"      # train + validation (cross-validation) period
TEST_START = "2025-01-01"     # held-out test period (never used for tuning)
N_CV_SPLITS = 5               # expanding-window folds (requirement: k >= 5)
CV_VAL_DAYS = 60              # length of each validation window, in days
RANDOM_STATE = 42
N_ITER_SEARCH = 12            # random-search budget per tunable model

# --------------------------------------------------------------------------- #
# Calendar rules discovered during EDA. They reproduce the dataset's own flags
# with 100% agreement (checked in tests/test_features.py), which lets the app
# auto-fill the flags from the date a user picks.
# --------------------------------------------------------------------------- #
HOLIDAYS = {  # (month, day): name
    (1, 1): "New Year's Day",
    (4, 9): "Araw ng Kagitingan",
    (5, 1): "Labor Day",
    (6, 12): "Independence Day",
    (8, 21): "Ninoy Aquino Day",
    (11, 1): "All Saints' Day",
    (11, 30): "Bonifacio Day",
    (12, 8): "Feast of the Immaculate Conception",
    (12, 25): "Christmas Day",
    (12, 30): "Rizal Day",
}
DINAGYANG_START = (1, 15)
DINAGYANG_END = (1, 28)
SCHOOL_BREAKS = [((6, 1), (7, 31)), ((12, 21), (12, 31))]  # school NOT in session

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
CATEGORICAL = ["branch", "day_of_week"]
BINARY = [
    "is_weekend", "is_holiday", "dinagyang_period",
    "school_in_session", "promo_running", "nearby_event",
]
NUMERIC_CORE = ["rainfall_mm", "avg_temp_c", "days_since_start"]
SEASONAL = ["doy_sin", "doy_cos"]
PAYDAY = ["is_payday"]
LAGS = ["lag_1", "lag_7", "roll_7"]   # ablation only: NOT used by the app (see notebook Sec. 4)

_CORE = ["branch"] + BINARY + NUMERIC_CORE
FEATURE_SETS = {
    "core": _CORE,
    "core+day_of_week": _CORE + ["day_of_week"],
    "core+seasonal": _CORE + SEASONAL,
    "core+payday": _CORE + PAYDAY,
    "all": _CORE + ["day_of_week"] + SEASONAL + PAYDAY,
}
# Chosen after the feature ablation in the notebook (Section 4): the extra
# features (day_of_week, seasonality, payday) did not improve cross-validated
# error, so the simpler and more interpretable set is kept.
FEATURE_SET = "core"
# Columns that are scaled with StandardScaler (everything numeric & continuous).
SCALED = NUMERIC_CORE + SEASONAL + LAGS

# --------------------------------------------------------------------------- #
# Input limits used by the app's validation
# --------------------------------------------------------------------------- #
INPUT_LIMITS = {
    "rainfall_mm": (0.0, 300.0),   # data range 0-86.9 mm; typhoon days can be higher
    "avg_temp_c": (15.0, 40.0),    # data range 23.1-33.0 C
}
FORECAST_MIN_DATE = "2023-01-01"
FORECAST_MAX_DATE = "2027-12-31"
MAX_BATCH_ROWS = 5000

# "Neutral" reference values used to explain a prediction (see explain.py)
NEUTRAL_RAINFALL_MM = 1.3   # median daily rainfall in the data
NEUTRAL_TEMP_C = 28.0       # mean temperature in the data
AVG_PRICE_PER_CUP_PHP = 135.1  # mean revenue / cups in the data (informational only)
