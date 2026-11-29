"""Tests for the saved model, input validation and forecasting. Requires models/ to exist
(run `python scripts/train.py` first)."""
import pandas as pd
import pytest

from brewcast import config as C
from brewcast.inference import (InputValidationError, build_single_input, forecast, load_artifacts,
                                single_forecast, validate_batch)

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained yet")


@pytest.fixture(scope="module")
def art():
    return load_artifacts()


def good(**over):
    base = dict(branch="Jaro", date="2026-06-15", rainfall_mm=5.0, avg_temp_c=28.0, promo_running=0, nearby_event=0)
    return {**base, **over}


def test_forecast_is_positive_and_range_brackets_prediction(art):
    row = single_forecast(art, build_single_input(**good()))["row"]
    assert row["predicted_cups"] > 0
    assert row["low_80"] <= row["predicted_cups"] <= row["high_80"]


def test_promo_and_dinagyang_raise_the_forecast(art):
    base = forecast(art, build_single_input(**good(date="2026-01-20")))[0]["predicted_cups"][0]
    promo = forecast(art, build_single_input(**good(date="2026-01-20", promo_running=1)))[0]["predicted_cups"][0]
    off = forecast(art, build_single_input(**good(date="2026-01-20"), dinagyang_period=0))[0]["predicted_cups"][0]
    assert promo > base > off


def test_busiest_branch_is_mandurriao(art):
    preds = {b: forecast(art, build_single_input(**good(branch=b)))[0]["predicted_cups"][0] for b in C.BRANCHES}
    assert max(preds, key=preds.get) == "Mandurriao" and min(preds, key=preds.get) == "Molo"


@pytest.mark.parametrize("bad", [
    good(branch="Nowhere"), good(rainfall_mm=-1), good(rainfall_mm="lots"), good(avg_temp_c=99),
    good(date="1999-01-01"), good(date="not a date"), good(promo_running="maybe"),
])
def test_invalid_single_inputs_raise_friendly_errors(bad):
    with pytest.raises(InputValidationError) as exc:
        build_single_input(**bad)
    assert exc.value.problems and all(isinstance(p, str) for p in exc.value.problems)


def test_batch_validation_reports_row_numbers_and_missing_columns():
    with pytest.raises(InputValidationError, match="Missing required"):
        validate_batch(pd.DataFrame({"date": ["2026-01-01"]}))
    bad = pd.DataFrame({"date": ["2026-01-01", "oops"], "branch": ["Jaro", "Jaro"], "rainfall_mm": [1, 1],
                        "avg_temp_c": [27, 27], "promo_running": [0, 0], "nearby_event": [0, 0]})
    with pytest.raises(InputValidationError) as exc:
        validate_batch(bad)
    assert any("Row 3" in p for p in exc.value.problems)


def test_batch_forecast_roundtrip(art):
    ok = pd.DataFrame({"Date": ["2026-03-02", "2026-03-03"], "Branch": ["molo", "JARO"], "rainfall_mm": [0, 3],
                       "avg_temp_c": [28, 29], "promo_running": ["yes", "no"], "nearby_event": [0, 1]})
    table, _ = forecast(art, validate_batch(ok))
    assert len(table) == 2 and (table["predicted_cups"] > 0).all()


def test_metadata_is_consistent(art):
    m = art.metadata
    assert m["target"] == "cups_sold" and "revenue_php" not in m["feature_columns"]
    assert m["test_metrics"]["R2"] > 0.8
    assert 0.7 < m["interval"]["test_coverage"] < 0.9
