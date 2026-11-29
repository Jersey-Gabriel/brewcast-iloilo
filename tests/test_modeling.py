"""Tests for the model zoo (fast: tiny data, no tuning)."""
import numpy as np
import pytest

from brewcast import config as C
from brewcast.data import load_raw, time_split
from brewcast.features import engineer_features
from brewcast.modeling import TrendResidualRegressor, get_candidates


@pytest.fixture(scope="module")
def xy():
    df = load_raw()
    train, test = time_split(df)
    cols = C.FEATURE_SETS[C.FEATURE_SET]
    return engineer_features(train, cols), train[C.TARGET], engineer_features(test, cols), test[C.TARGET], cols


def test_at_least_three_algorithms_including_a_baseline():
    c = get_candidates()
    assert len(c) >= 3 and any(x.family == "baseline" for x in c.values())


@pytest.mark.parametrize("key", ["mlr", "mlr_log", "hybrid_gb"])
def test_models_fit_and_predict_in_cups(xy, key):
    Xtr, ytr, Xte, yte, cols = xy
    cand = get_candidates()[key]
    est = cand.build(cols)
    if key == "hybrid_gb":                       # keep the test quick
        est.set_params(residual_model__model__n_estimators=30)
    pred = est.fit(Xtr, ytr).predict(Xte)
    assert pred.shape == (len(Xte),) and np.all(pred > 0)
    assert np.mean(np.abs(pred - yte)) < 40      # sanity: far better than guessing the mean (~50)


def test_hybrid_never_sees_trend_column_in_residual_model(xy):
    Xtr, ytr, _, _, cols = xy
    cand = get_candidates()["hybrid_gb"].build(cols)
    cand.set_params(residual_model__model__n_estimators=20).fit(Xtr, ytr)
    assert isinstance(cand, TrendResidualRegressor)
    assert "days_since_start" not in cand.residual_model_.named_steps["prep"].feature_names_in_
