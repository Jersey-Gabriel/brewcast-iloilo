"""Save every figure used in the report, README and the app's About page."""
from __future__ import annotations

from . import config as C
from . import plots as P


def save_eda_figures(df, outdir=C.FIGURES_DIR) -> list:
    outdir.mkdir(parents=True, exist_ok=True)
    P.apply_style()
    figs = {
        "eda_01_target_distribution.png": P.fig_target_distribution,
        "eda_02_sales_over_time.png": P.fig_sales_over_time,
        "eda_03_weekday_by_branch.png": P.fig_weekday_branch,
        "eda_04_event_effects.png": P.fig_event_effects,
        "eda_05_weather.png": P.fig_weather,
        "eda_06_monthly_seasonality.png": P.fig_monthly_seasonality,
        "eda_07_correlation.png": P.fig_correlation,
    }
    return [P.save_fig(fn(df), outdir / name) for name, fn in figs.items()]


def effects_for_plot(effects):
    e = effects.copy()
    e["label"] = [f"{l} ({u})" if u.startswith("per") else l for l, u in zip(e["label"], e["unit"])]
    return e


def save_evaluation_figures(res: dict, outdir=C.FIGURES_DIR) -> list:
    outdir.mkdir(parents=True, exist_ok=True)
    P.apply_style()
    data, key = res["data"], res["final_key"]
    labels = {k: c.label for k, c in res["candidates"].items()}
    paths = [
        P.save_fig(P.fig_model_comparison(res["comparison"]), outdir / "eval_01_model_comparison.png"),
        P.save_fig(P.fig_trend_extrapolation(
            data["test"], {k: res["preds"][k] for k in ["rf", "gb", "hybrid_gb", "mlr_log"]}, labels),
            outdir / "eval_02_trend_extrapolation.png"),
        P.save_fig(P.fig_pred_vs_actual(data["y_test"], res["preds"][key]), outdir / "eval_03_pred_vs_actual.png"),
        P.save_fig(P.fig_test_timeseries(data["test"], res["preds"][key]), outdir / "eval_04_test_timeseries.png"),
        P.save_fig(P.fig_residuals(data["test"], res["preds"][key]), outdir / "eval_05_residuals.png"),
        P.save_fig(P.fig_importance(res["permutation"].assign(feature=res["permutation"]["label"])),
                   outdir / "eval_06_permutation_importance.png"),
    ]
    if res["effects"] is not None:
        paths.append(P.save_fig(P.fig_effects(effects_for_plot(res["effects"])), outdir / "eval_07_linear_effects.png"))
    return paths
