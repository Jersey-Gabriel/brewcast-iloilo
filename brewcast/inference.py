"""Inference layer used by the Streamlit app (and testable without Streamlit).

Responsibilities
----------------
* load the saved model + metadata
* VALIDATE user input (required fields, data types, ranges, allowed values)
  and raise friendly `InputValidationError`s - never raw stack traces
* turn validated input into forecasts with an 80% likely range
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .explain import explain_prediction
from .features import calendar_flags, engineer_features

BATCH_REQUIRED = ["date", "branch", "rainfall_mm", "avg_temp_c", "promo_running", "nearby_event"]
BATCH_OPTIONAL = ["is_holiday", "dinagyang_period", "school_in_session"]
_BOOL_WORDS = {"1": 1, "0": 0, "yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0}


class ModelNotFoundError(FileNotFoundError):
    """The saved model / metadata is missing."""


class InputValidationError(ValueError):
    """User input is invalid. `.problems` holds plain-language messages."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass
class Artifacts:
    model: object
    metadata: dict


def load_artifacts(model_path=C.MODEL_PATH, metadata_path=C.METADATA_PATH) -> Artifacts:
    if not model_path.exists() or not metadata_path.exists():
        raise ModelNotFoundError(
            "The trained model files were not found. Run `python scripts/train.py` once to create them.")
    return Artifacts(joblib.load(model_path), json.loads(metadata_path.read_text()))


# ------------------------------------------------------------------ validation
def _to_binary(value, name: str, problems: list[str], row: str = ""):
    key = str(value).strip().lower()
    if key in _BOOL_WORDS:
        return _BOOL_WORDS[key]
    problems.append(f"{row}{name} must be 1/0 or yes/no (got '{value}').")
    return None


def _check_date(ts, problems: list[str], row: str = ""):
    lo, hi = pd.Timestamp(C.FORECAST_MIN_DATE), pd.Timestamp(C.FORECAST_MAX_DATE)
    if pd.isna(ts):
        problems.append(f"{row}date is missing or not a valid date (use YYYY-MM-DD).")
    elif not lo <= ts <= hi:
        problems.append(f"{row}date must be between {lo.date()} and {hi.date()}.")


def _check_number(value, name: str, problems: list[str], row: str = ""):
    lo, hi = C.INPUT_LIMITS[name]
    try:
        num = float(value)
    except (TypeError, ValueError):
        problems.append(f"{row}{name} must be a number.")
        return None
    if np.isnan(num) or not lo <= num <= hi:
        problems.append(f"{row}{name} must be between {lo:g} and {hi:g}.")
        return None
    return num


def build_single_input(branch, date, rainfall_mm, avg_temp_c, promo_running, nearby_event,
                       is_holiday=None, dinagyang_period=None, school_in_session=None) -> pd.DataFrame:
    """Validate one form submission and return a 1-row raw table.
    Calendar flags left as None are derived from the date."""
    problems: list[str] = []
    ts = pd.to_datetime(date, errors="coerce")
    _check_date(ts, problems)
    if branch not in C.BRANCHES:
        problems.append(f"branch must be one of: {', '.join(C.BRANCHES)}.")
    rain = _check_number(rainfall_mm, "rainfall_mm", problems)
    temp = _check_number(avg_temp_c, "avg_temp_c", problems)
    promo = _to_binary(promo_running, "promo_running", problems)
    event = _to_binary(nearby_event, "nearby_event", problems)
    if problems:
        raise InputValidationError(problems)
    flags = calendar_flags(ts)
    row = {
        "date": ts, "branch": branch, "rainfall_mm": rain, "avg_temp_c": temp,
        "promo_running": promo, "nearby_event": event,
        "is_holiday": flags["is_holiday"] if is_holiday is None else int(is_holiday),
        "dinagyang_period": flags["dinagyang_period"] if dinagyang_period is None else int(dinagyang_period),
        "school_in_session": flags["school_in_session"] if school_in_session is None else int(school_in_session),
    }
    return pd.DataFrame([row])


def validate_batch(df: pd.DataFrame, max_problems: int = 15) -> pd.DataFrame:
    """Validate an uploaded CSV. Raises InputValidationError listing row-level problems."""
    problems: list[str] = []
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in BATCH_REQUIRED if c not in df.columns]
    if missing:
        raise InputValidationError([f"Missing required column(s): {', '.join(missing)}."])
    if df.empty:
        raise InputValidationError(["The file has no rows."])
    if len(df) > C.MAX_BATCH_ROWS:
        raise InputValidationError([f"Too many rows ({len(df)}). The limit is {C.MAX_BATCH_ROWS}."])

    out = pd.DataFrame(index=df.index)
    out["date"] = pd.to_datetime(df["date"], errors="coerce")
    lookup = {b.lower(): b for b in C.BRANCHES}
    out["branch"] = df["branch"].astype(str).str.strip().str.lower().map(lookup)
    for idx in df.index:
        r = f"Row {idx + 2}: "                      # +2 = header row + 1-based numbering
        _check_date(out.at[idx, "date"], problems, r)
        if pd.isna(out.at[idx, "branch"]):
            problems.append(f"{r}branch '{df.at[idx, 'branch']}' is not one of {', '.join(C.BRANCHES)}.")
    for col in ["rainfall_mm", "avg_temp_c"]:
        out[col] = [_check_number(v, col, problems, f"Row {i + 2}: ") for i, v in df[col].items()]
    for col in ["promo_running", "nearby_event"]:
        out[col] = [_to_binary(v, col, problems, f"Row {i + 2}: ") for i, v in df[col].items()]
    for col in BATCH_OPTIONAL:
        if col in df.columns:
            out[col] = [_to_binary(v, col, problems, f"Row {i + 2}: ") if str(v).strip() != "" and not pd.isna(v) else np.nan
                        for i, v in df[col].items()]
    if problems:
        shown = problems[:max_problems]
        if len(problems) > max_problems:
            shown.append(f"... and {len(problems) - max_problems} more problem(s).")
        raise InputValidationError(shown)
    # fill optional calendar flags from the date where the user left them blank
    flags = pd.DataFrame([calendar_flags(d) for d in out["date"]], index=out.index)
    for col in BATCH_OPTIONAL:
        out[col] = out[col].fillna(flags[col]) if col in out.columns else flags[col]
        out[col] = out[col].astype(int)
    for col in ["promo_running", "nearby_event"]:
        out[col] = out[col].astype(int)
    return out.reset_index(drop=True)


# ------------------------------------------------------------------- forecasting
def forecast(artifacts: Artifacts, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validated raw table -> (forecast table, engineered features).

    The forecast table has predicted_cups and an 80% likely range (low_80, high_80),
    calibrated from out-of-fold validation errors of the final model."""
    meta = artifacts.metadata
    X = engineer_features(raw, meta["feature_columns"])
    pred = np.clip(artifacts.model.predict(X), 0, None)
    lo, hi = meta["interval"]["log_lower"], meta["interval"]["log_upper"]
    out = raw[["date", "branch"]].copy().reset_index(drop=True)
    out["predicted_cups"] = np.rint(pred).astype(int)
    out["low_80"] = np.floor(pred * np.exp(lo)).astype(int)
    out["high_80"] = np.ceil(pred * np.exp(hi)).astype(int)
    out["estimated_revenue_php"] = np.rint(pred * C.AVG_PRICE_PER_CUP_PHP).astype(int)
    return out, X.reset_index(drop=True)


def date_notes(ts, metadata: dict) -> list[str]:
    """Plain-language caveats about the chosen date (shown under the forecast)."""
    ts = pd.Timestamp(ts)
    last = pd.Timestamp(metadata["data"]["date_max"])
    notes = []
    if ts <= last:
        notes.append("This date falls inside the historical data the model learned from, so treat it as a "
                     "what-if, not a true forecast.")
    elif (ts - last).days > 365:
        notes.append("This date is more than a year beyond the training data. The model continues the "
                     "historical growth trend, which becomes less certain the further ahead you look.")
    return notes


def single_forecast(artifacts: Artifacts, raw_row: pd.DataFrame) -> dict:
    """Everything the app needs to explain one forecast."""
    table, X = forecast(artifacts, raw_row)
    exp = explain_prediction(artifacts.model, X)
    r = table.iloc[0]
    typical = exp["typical_day"]
    return {
        "row": r, "features": X, "factors": exp["factors"],
        "typical_day": typical,
        "pct_vs_typical": 100 * (r["predicted_cups"] / typical - 1) if typical > 0 else 0.0,
        "notes": date_notes(r["date"], artifacts.metadata),
    }
