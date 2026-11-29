"""Model interpretation: global importance + per-prediction explanations.

Two complementary tools are provided:

1. GLOBAL   - `permutation_importance_table` (works for ANY model) and
              `linear_effects` (exact multiplicative effects of the linear model).
2. LOCAL    - `explain_prediction` answers "what is driving THIS forecast?" by
              switching one factor at a time back to a neutral value and
              measuring how many cups the forecast changes. It is model-agnostic,
              so it keeps working even if you later swap in a different model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C

FEATURE_LABELS = {
    "branch": "Branch", "day_of_week": "Day of week", "is_weekend": "Weekend",
    "is_holiday": "Holiday", "dinagyang_period": "Dinagyang festival",
    "school_in_session": "School in session", "promo_running": "Promotion running",
    "nearby_event": "Nearby event", "rainfall_mm": "Rainfall", "avg_temp_c": "Temperature",
    "days_since_start": "Long-term growth trend", "doy_sin": "Season (sin)",
    "doy_cos": "Season (cos)", "is_payday": "Payday (15th / month-end)",
}


# ---------------------------------------------------------------- global views
def permutation_importance_table(model, X: pd.DataFrame, y, n_repeats: int = 10) -> pd.DataFrame:
    """How much does MAE (in cups) get worse when one input column is shuffled?

    The model is a full pipeline, so shuffling a RAW column is exactly what we
    want: the importance is attributed to the original feature, not to its
    one-hot pieces. `is_weekend` and `day_of_week` carry overlapping information,
    so their importances partly share the same signal."""
    res = permutation_importance(model, X, y, scoring="neg_mean_absolute_error",
                                 n_repeats=n_repeats, random_state=C.RANDOM_STATE, n_jobs=1)
    out = pd.DataFrame({"feature": X.columns, "importance_mean": res.importances_mean,
                        "importance_std": res.importances_std})
    out["label"] = out["feature"].map(FEATURE_LABELS)
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def linear_effects(model) -> pd.DataFrame:
    """Multiplicative effects of a log-target linear model, in plain percentages.

    exp(coefficient) - 1 is the % change in expected cups when the factor switches
    on (binary) or moves by one unit (numeric), holding the others fixed.
    Reference levels (dropped by the encoder): branch = City Proper, day = Monday.
    Only valid for TransformedTargetRegressor(Pipeline(prep, LinearRegression)).
    """
    pipe = model.regressor_
    prep, lr = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = list(prep.get_feature_names_out())
    coefs = dict(zip(names, lr.coef_))
    scaler = prep.named_transformers_.get("num")
    scale = dict(zip(scaler.feature_names_in_, scaler.scale_)) if scaler is not None else {}
    unit_notes = {"rainfall_mm": "per +1 mm", "avg_temp_c": "per +1 °C", "days_since_start": "per +365 days"}
    rows = []
    for name, coef in coefs.items():
        if name in scale:                       # undo StandardScaler -> per original unit
            coef = coef / scale[name]
            if name == "days_since_start":
                coef *= 365                      # easier to read as a yearly growth rate
        label = FEATURE_LABELS.get(name)
        if label is None:
            base, _, level = name.rpartition("_")
            if name.startswith("branch_"):
                label = f"Branch: {name[len('branch_'):]} (vs City Proper)"
            elif name.startswith("day_of_week_"):
                label = f"Day: {name[len('day_of_week_'):]} (vs Monday)"
            else:
                label = name
        rows.append({"term": name, "label": label, "coef_log": coef,
                     "pct_effect": 100 * (np.exp(coef) - 1), "unit": unit_notes.get(name, "if ON / vs reference")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- local explanation
def _neutral_changes(row: pd.Series) -> list[tuple[str, str, dict]]:
    """(label, explanation, {column: neutral_value}) for every factor that is currently ACTIVE."""
    items = []
    if row["dinagyang_period"] == 1:
        items.append(("Dinagyang festival", "Festival crowds", {"dinagyang_period": 0}))
    if row["is_holiday"] == 1:
        items.append(("Holiday", "Public holiday", {"is_holiday": 0}))
    if row["promo_running"] == 1:
        items.append(("Promotion running", "Promo drives extra orders", {"promo_running": 0}))
    if row["nearby_event"] == 1:
        items.append(("Nearby event", "Event traffic near the branch", {"nearby_event": 0}))
    if row["is_weekend"] == 1:
        items.append(("Weekend", "Saturday/Sunday traffic", {"is_weekend": 0, "day_of_week": "Wednesday"}))
    if row["school_in_session"] == 0:
        items.append(("School break", "Students are away", {"school_in_session": 1}))
    if row["rainfall_mm"] > C.NEUTRAL_RAINFALL_MM + 0.05:
        items.append((f"Rainfall ({row['rainfall_mm']:.1f} mm)", "Wetter than a typical day",
                      {"rainfall_mm": C.NEUTRAL_RAINFALL_MM}))
    if abs(row["avg_temp_c"] - C.NEUTRAL_TEMP_C) >= 0.05:
        items.append((f"Temperature ({row['avg_temp_c']:.1f} °C)", "Compared with the 28 °C average",
                      {"avg_temp_c": C.NEUTRAL_TEMP_C}))
    return items


def _with(frame: pd.DataFrame, changes: dict) -> pd.DataFrame:
    """Copy of a 1-row frame with some columns replaced."""
    out = frame.copy()
    for col, val in changes.items():
        if col in out.columns:          # e.g. day_of_week may not be a model feature
            out[col] = val
    return out


def explain_prediction(model, X_row: pd.DataFrame) -> dict:
    """Explain ONE forecast (X_row is a 1-row engineered feature table).

    Returns {"prediction", "typical_day", "factors": DataFrame}.
    * typical_day = forecast for the same branch & date with every factor neutral
      (weekday, no event/holiday/promo, school in session, 28 C, light rain).
    * factors     = cups added/removed by each ACTIVE factor on its own. Factors
      act multiplicatively, so the bars need not add up exactly to the gap.
    """
    base = X_row.iloc[[0]].copy()
    pred = float(model.predict(base)[0])
    items = _neutral_changes(base.iloc[0])

    all_neutral = {col: val for _, _, changes in items for col, val in changes.items()}
    typical_pred = float(model.predict(_with(base, all_neutral))[0])

    rows = [{"factor": label, "note": note,
             "cups_effect": pred - float(model.predict(_with(base, changes))[0])}
            for label, note, changes in items]
    factors = pd.DataFrame(rows, columns=["factor", "note", "cups_effect"])
    if len(factors):
        order = factors["cups_effect"].abs().sort_values(ascending=False).index
        factors = factors.loc[order].reset_index(drop=True)
    return {"prediction": pred, "typical_day": typical_pred, "factors": factors}
