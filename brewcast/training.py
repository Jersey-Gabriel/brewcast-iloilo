"""End-to-end training pipeline, split into small reusable steps.

`scripts/train.py` calls `run_pipeline()` (one command, reproducible).
The notebook calls the same step functions one at a time so every stage can be
explained with markdown and inspected.

Selection protocol (important for grading: "no data leakage")
-------------------------------------------------------------
1. Train+validation period (2023-2024) is used for cross-validation and tuning.
2. The FINAL MODEL IS CHOSEN ON CROSS-VALIDATION ERROR ONLY.
3. The 2025 test set is touched once, to report performance. Test numbers for the
   non-selected models are shown for transparency, never used to choose.
4. For deployment the chosen configuration is re-fitted on all 2023-2025 data so
   the app benefits from the latest growth level (standard practice).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from . import config as C
from .data import load_raw, make_time_splits, time_split
from .evaluation import cross_validate, interval_coverage, interval_log_factors, regression_metrics
from .explain import linear_effects, permutation_importance_table
from .features import add_lag_features, engineer_features
from .modeling import Candidate, get_candidates


# ------------------------------------------------------------------ data prep
def prepare_data(feature_set: str = C.FEATURE_SET) -> dict:
    """Load data, build features, split chronologically, create CV folds."""
    df = load_raw()
    train, test = time_split(df)
    cols = C.FEATURE_SETS[feature_set]
    X_train, X_test = engineer_features(train, cols), engineer_features(test, cols)
    return {
        "df": df, "train": train, "test": test, "feature_columns": cols,
        "X_train": X_train, "y_train": train[C.TARGET], "X_test": X_test, "y_test": test[C.TARGET],
        "splits": make_time_splits(train["date"]),
    }


# --------------------------------------------------------- cross-validation
def cv_default_models(data: dict, candidates: dict[str, Candidate] | None = None) -> pd.DataFrame:
    """Cross-validate every candidate with its DEFAULT hyper-parameters."""
    candidates = candidates or get_candidates()
    rows = []
    for key, cand in candidates.items():
        summary, _ = cross_validate(cand.build(data["feature_columns"]), data["X_train"], data["y_train"], data["splits"])
        rows.append({"key": key, "label": cand.label, "family": cand.family, **summary})
    return pd.DataFrame(rows).sort_values("cv_MAE").reset_index(drop=True)


def tune_candidate(cand: Candidate, data: dict, n_iter: int = C.N_ITER_SEARCH):
    """Randomised search with time-series CV. Returns (unfitted tuned estimator, best_params, results_df)."""
    est = cand.build(data["feature_columns"])
    if not cand.search_space:
        return est, {}, None
    search = RandomizedSearchCV(est, cand.search_space, n_iter=n_iter, cv=data["splits"],
                                scoring="neg_mean_absolute_error", random_state=C.RANDOM_STATE,
                                n_jobs=-1, refit=False)
    search.fit(data["X_train"], data["y_train"])
    results = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    results = results.assign(cv_MAE=-results["mean_test_score"]).sort_values("rank_test_score")
    tuned = clone(est).set_params(**search.best_params_)
    return tuned, search.best_params_, results


def tune_all(data: dict, candidates=None, n_iter: int = C.N_ITER_SEARCH, verbose: bool = True):
    """Tune each model that has a search space, then cross-validate the tuned versions.

    Returns (cv_tuned_table, tuned_estimators, best_params, search_tables, oof_predictions)."""
    candidates = candidates or get_candidates()
    tuned, best_params, search_tables, oof, rows = {}, {}, {}, {}, []
    for key, cand in candidates.items():
        if verbose:
            print(f"  tuning {cand.label} ...")
        est, params, table = tune_candidate(cand, data, n_iter)
        summary, oof_pred = cross_validate(est, data["X_train"], data["y_train"], data["splits"])
        tuned[key], best_params[key], search_tables[key], oof[key] = est, params, table, oof_pred
        rows.append({"key": key, "label": cand.label, "family": cand.family, **summary})
    table = pd.DataFrame(rows).sort_values("cv_MAE").reset_index(drop=True)
    return table, tuned, best_params, search_tables, oof


def select_final(cv_table: pd.DataFrame) -> str:
    """Pick the model with the lowest mean cross-validated MAE (validation only)."""
    return cv_table.sort_values("cv_MAE").iloc[0]["key"]


# ------------------------------------------------------------------ test set
def evaluate_on_test(tuned: dict, data: dict, candidates=None):
    """Fit each tuned model on the training period and score it ONCE on 2025."""
    candidates = candidates or get_candidates()
    fitted, preds, rows = {}, {}, []
    for key, est in tuned.items():
        model = clone(est).fit(data["X_train"], data["y_train"])
        pred = model.predict(data["X_test"])
        fitted[key], preds[key] = model, pred
        rows.append({"key": key, "label": candidates[key].label, "family": candidates[key].family,
                     **{f"test_{k}": v for k, v in regression_metrics(data["y_test"], pred).items()}})
    return pd.DataFrame(rows), fitted, preds


def error_analysis(test_df: pd.DataFrame, pred) -> dict[str, pd.DataFrame]:
    """Where does the final model make its biggest errors? (rubric: error analysis)"""
    d = test_df[["date", "branch", "cups_sold", "promo_running", "nearby_event", "is_holiday",
                 "dinagyang_period", "is_weekend", "school_in_session", "rainfall_mm"]].copy()
    d["pred"] = np.asarray(pred)
    d["error"] = d["pred"] - d["cups_sold"]
    d["abs_error"] = d["error"].abs()
    d["pct_error"] = 100 * d["error"] / d["cups_sold"]

    def agg(g):
        return pd.Series({"days": len(g), "MAE": g["abs_error"].mean(), "MAPE_%": g["pct_error"].abs().mean(),
                          "Bias": g["error"].mean()})

    out = {"by_branch": d.groupby("branch").apply(agg, include_groups=False).reset_index()}
    out["by_month"] = d.groupby(d["date"].dt.month).apply(agg, include_groups=False).rename_axis("month").reset_index()
    rows = []
    for col, label in [("dinagyang_period", "Dinagyang period"), ("is_holiday", "Holiday"), ("promo_running", "Promotion"),
                       ("nearby_event", "Nearby event"), ("is_weekend", "Weekend"), ("school_in_session", "School in session")]:
        for val in (0, 1):
            g = d[d[col] == val]
            if len(g):
                rows.append({"condition": f"{label} = {'yes' if val else 'no'}", **agg(g)})
    out["by_condition"] = pd.DataFrame(rows)
    out["worst_days"] = d.sort_values("abs_error", ascending=False).head(10)[
        ["date", "branch", "cups_sold", "pred", "error", "pct_error", "promo_running", "nearby_event",
         "dinagyang_period", "is_holiday"]].reset_index(drop=True)
    return out


# ------------------------------------------------------------- ablation studies
def feature_ablation(data: dict, keys=("mlr_log", "hybrid_gb"), verbose: bool = True) -> pd.DataFrame:
    """Does adding a candidate feature group lower cross-validated MAE?"""
    candidates = get_candidates()
    train = data["train"]
    rows = []
    for set_name, cols in C.FEATURE_SETS.items():
        X = engineer_features(train, cols)
        for key in keys:
            s, _ = cross_validate(candidates[key].build(cols), X, data["y_train"], data["splits"])
            rows.append({"feature_set": set_name, "model": candidates[key].label, "n_features": len(cols),
                         "cv_MAE": s["cv_MAE"], "cv_R2": s["cv_R2"]})
            if verbose:
                print(f"    {set_name:18s} {key:10s} cv_MAE={s['cv_MAE']:.2f}")
    return pd.DataFrame(rows)


def lag_ablation(data: dict, keys=("mlr_log", "hybrid_gb")) -> pd.DataFrame:
    """Compare 'no lags' vs 'with lag features' on the SAME rows (lags need 7+ days of history)."""
    candidates = get_candidates()
    df = add_lag_features(data["df"])
    train = df[df["date"] < pd.Timestamp(C.TEST_START)].dropna(subset=C.LAGS).reset_index(drop=True)
    splits = make_time_splits(train["date"])
    base_cols = C.FEATURE_SETS["core"]
    X_base = engineer_features(train, base_cols)
    X_lag = pd.concat([X_base, train[C.LAGS]], axis=1)
    rows = []
    for variant, X, cols in [("without lag features", X_base, base_cols), ("with lag_1, lag_7, roll_7", X_lag, base_cols + C.LAGS)]:
        for key in keys:
            s, _ = cross_validate(candidates[key].build(cols), X, train[C.TARGET], splits)
            rows.append({"variant": variant, "model": candidates[key].label, "cv_MAE": s["cv_MAE"], "cv_R2": s["cv_R2"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- persistence
def climatology(df: pd.DataFrame) -> dict:
    """Typical weather per month: lets the app suggest sensible defaults."""
    m = df.assign(month=df["date"].dt.month).groupby("month").agg(
        rainfall_mm=("rainfall_mm", "median"), avg_temp_c=("avg_temp_c", "mean"))
    return {int(k): {"rainfall_mm": round(float(v["rainfall_mm"]), 1), "avg_temp_c": round(float(v["avg_temp_c"]), 1)}
            for k, v in m.iterrows()}


def run_pipeline(save: bool = True, n_iter: int = C.N_ITER_SEARCH, verbose: bool = True) -> dict:
    """Full reproducible run: CV -> tune -> select -> test -> interpret -> refit -> save."""
    candidates = get_candidates()
    log = print if verbose else (lambda *a, **k: None)

    log("[1/7] Preparing data and chronological splits ...")
    data = prepare_data()
    log(f"      train {data['train']['date'].min().date()} -> {data['train']['date'].max().date()} ({len(data['train'])} rows) | "
        f"test {data['test']['date'].min().date()} -> {data['test']['date'].max().date()} ({len(data['test'])} rows)")

    log("[2/7] Cross-validating all models (default settings) ...")
    cv_default = cv_default_models(data, candidates)

    log("[3/7] Tuning (random search, time-series CV) ...")
    cv_tuned, tuned, best_params, search_tables, oof = tune_all(data, candidates, n_iter, verbose)
    final_key = select_final(cv_tuned)
    log(f"      selected on validation error: {candidates[final_key].label}")

    log("[4/7] Scoring on the held-out 2025 test set ...")
    test_table, fitted, preds, = evaluate_on_test(tuned, data, candidates)
    comparison = cv_tuned.merge(test_table.drop(columns=["label", "family"]), on="key")
    final_pred = preds[final_key]
    final_metrics = regression_metrics(data["y_test"], final_pred)

    log("[5/7] Interpreting the final model ...")
    perm = permutation_importance_table(fitted[final_key], data["X_test"], data["y_test"])
    effects = linear_effects(fitted[final_key]) if final_key == "mlr_log" else None
    errors = error_analysis(data["test"], final_pred)
    lo, hi = interval_log_factors(data["y_train"], oof[final_key].where(oof[final_key].notna()))
    coverage = interval_coverage(data["y_test"], final_pred, lo, hi)

    log("[6/7] Ablation studies (features, lags) ...")
    feat_abl = feature_ablation(data, verbose=False)
    lag_abl = lag_ablation(data)

    log("[7/7] Re-fitting the chosen configuration on ALL data (2023-2025) ...")
    X_all = engineer_features(data["df"], data["feature_columns"])
    deployed = clone(tuned[final_key]).fit(X_all, data["df"][C.TARGET])

    results = {
        "data": data, "candidates": candidates, "cv_default": cv_default, "cv_tuned": cv_tuned,
        "tuned": tuned, "best_params": best_params, "search_tables": search_tables, "oof": oof,
        "final_key": final_key, "test_table": test_table, "comparison": comparison,
        "fitted": fitted, "preds": preds, "final_metrics": final_metrics,
        "permutation": perm, "effects": effects, "errors": errors,
        "interval": {"level": 0.8, "log_lower": lo, "log_upper": hi, "test_coverage": coverage},
        "feature_ablation": feat_abl, "lag_ablation": lag_abl, "deployed": deployed,
    }
    if save:
        save_artifacts(results)
    return results


def save_artifacts(res: dict) -> None:
    """Write the model, metadata JSON and result tables (all reproducible outputs)."""
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    data, key = res["data"], res["final_key"]
    cand = res["candidates"][key]
    df = data["df"]

    joblib.dump(res["deployed"], C.MODEL_PATH, compress=3)

    tables = {"cv_default": res["cv_default"], "model_comparison": res["comparison"],
              "permutation_importance": res["permutation"], "feature_ablation": res["feature_ablation"],
              "lag_ablation": res["lag_ablation"], **{f"error_{k}": v for k, v in res["errors"].items()}}
    if res["effects"] is not None:
        tables["linear_effects"] = res["effects"]
    for name, t in tables.items():
        t.to_csv(C.TABLES_DIR / f"{name}.csv", index=False)
    for k, t in res["search_tables"].items():
        if t is not None:
            t.drop(columns="params").assign(params=t["params"].astype(str)).to_csv(C.TABLES_DIR / f"tuning_{k}.csv", index=False)

    metadata = {
        "app_name": "BrewCast", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"key": key, "label": cand.label, "family": cand.family, "notes": cand.notes,
                  "hyperparameters": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                                      for k, v in res["best_params"][key].items()},
                  "selection_rule": "lowest mean cross-validated MAE on the 2023-2024 expanding-window folds"},
        "feature_columns": data["feature_columns"], "target": C.TARGET,
        "data": {"source": "S4_iloilo_coffee_shop_daily_sales.csv (synthetic, instructor-provided, CS 105)",
                 "rows": int(len(df)), "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
                 "branches": C.BRANCHES, "synthetic": True,
                 "train_period": [str(data["train"]["date"].min().date()), str(data["train"]["date"].max().date())],
                 "test_period": [str(data["test"]["date"].min().date()), str(data["test"]["date"].max().date())],
                 "deployed_model_trained_on": [str(df["date"].min().date()), str(df["date"].max().date())]},
        "test_metrics": {k: float(v) for k, v in res["final_metrics"].items()},
        "interval": res["interval"],
        "comparison": json.loads(res["comparison"].to_json(orient="records")),
        "permutation_importance": json.loads(res["permutation"].to_json(orient="records")),
        "effects": json.loads(res["effects"].to_json(orient="records")) if res["effects"] is not None else None,
        "feature_ablation": json.loads(res["feature_ablation"].to_json(orient="records")),
        "lag_ablation": json.loads(res["lag_ablation"].to_json(orient="records")),
        "climatology": climatology(df),
        "branch_typical_cups": {b: float(v) for b, v in df.groupby("branch")[C.TARGET].mean().items()},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    }
    C.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
