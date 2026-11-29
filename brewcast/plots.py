"""All matplotlib figures (EDA + evaluation). Each function RETURNS a Figure so
the notebook can display it and scripts/train.py can save it to reports/figures."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "ink": "#1F2421", "pine": "#1F6F5C", "amber": "#D99A2B",
    "slate": "#5B6770", "rose": "#B5483E", "mist": "#D9DFDB", "sky": "#4C8BB5",
}
BRANCH_COLORS = {"City Proper": "#1F6F5C", "Jaro": "#D99A2B", "Mandurriao": "#B5483E", "Molo": "#4C8BB5"}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.labelsize": 9.5, "font.size": 9.5,
        "axes.prop_cycle": plt.cycler(color=list(BRANCH_COLORS.values())),
    })


def save_fig(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


# =============================================================== EDA FIGURES
def fig_target_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(df["cups_sold"], bins=40, color=PALETTE["pine"], alpha=0.85)
    ax[0].axvline(df["cups_sold"].mean(), color=PALETTE["amber"], lw=2, label=f"mean = {df['cups_sold'].mean():.0f}")
    ax[0].set(title="Distribution of daily cups sold", xlabel="cups sold per day", ylabel="days")
    ax[0].legend()
    order = df.groupby("branch")["cups_sold"].mean().sort_values().index
    data = [df.loc[df.branch == b, "cups_sold"] for b in order]
    bp = ax[1].boxplot(data, tick_labels=order, patch_artist=True, medianprops={"color": PALETTE["ink"]})
    for patch, b in zip(bp["boxes"], order):
        patch.set_facecolor(BRANCH_COLORS[b]); patch.set_alpha(0.75)
    ax[1].set(title="Daily cups sold by branch", ylabel="cups sold per day")
    return fig


def fig_sales_over_time(df):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for b, g in df.groupby("branch"):
        s = g.set_index("date")["cups_sold"]
        ax.plot(s.index, s.rolling(30, min_periods=10).mean(), color=BRANCH_COLORS[b], lw=1.6, label=b)
    ax.set(title="30-day rolling average of cups sold (all branches)", ylabel="cups per day")
    ax.legend(ncol=4, loc="upper left", frameon=False)
    return fig


def fig_weekday_branch(df):
    pv = df.pivot_table(index="day_of_week", columns="branch", values="cups_sold", aggfunc="mean").reindex(DAY_ORDER)
    ax = pv.plot(kind="bar", figsize=(10, 3.8), color=[BRANCH_COLORS[b] for b in pv.columns], width=0.8)
    ax.set(title="Average cups sold by day of week and branch", xlabel="", ylabel="avg cups per day")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(ncol=4, frameon=False)
    return ax.figure


def fig_event_effects(df):
    flags = {"dinagyang_period": "Dinagyang period", "school_in_session": "School in session",
             "promo_running": "Promotion running", "nearby_event": "Nearby event",
             "is_weekend": "Weekend", "is_holiday": "Holiday"}
    rows = []
    for col, label in flags.items():
        on, off = df.loc[df[col] == 1, "cups_sold"].mean(), df.loc[df[col] == 0, "cups_sold"].mean()
        rows.append((label, 100 * (on / off - 1)))
    s = pd.Series(dict(rows)).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(s.index, s.values, color=[PALETTE["pine"] if v > 0 else PALETTE["rose"] for v in s.values])
    for i, v in enumerate(s.values):
        ax.text(v + 0.8, i, f"{v:+.0f}%", va="center")
    ax.set(title="Raw sales difference when each factor is ON vs OFF", xlabel="% difference in average cups sold")
    ax.set_xlim(min(0, s.min()) - 5, s.max() + 12)
    return fig


def fig_weather(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sc = ax[0].scatter(df["avg_temp_c"], df["cups_sold"], c=np.log1p(df["rainfall_mm"]), cmap="viridis", s=8, alpha=0.6)
    ax[0].set(title="Temperature vs cups sold", xlabel="average temperature (°C)", ylabel="cups sold")
    cb = fig_cb = plt.colorbar(sc, ax=ax[0]); cb.set_label("log(1 + rainfall mm)")
    bins = pd.cut(df["rainfall_mm"], [-0.01, 0.1, 1, 5, 20, 1000], labels=["0-0.1", "0.1-1", "1-5", "5-20", ">20"])
    m = df.groupby(bins, observed=True)["cups_sold"].mean()
    ax[1].bar(m.index.astype(str), m.values, color=PALETTE["sky"])
    ax[1].set(title="Average cups sold by rainfall (mm/day)", xlabel="rainfall bucket (mm)", ylabel="avg cups")
    return fig


def fig_monthly_seasonality(df):
    d = df.assign(year=df["date"].dt.year, month=df["date"].dt.month)
    pv = d.pivot_table(index="month", columns="year", values="cups_sold", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for y, c in zip(pv.columns, [PALETTE["mist"], PALETTE["sky"], PALETTE["pine"]]):
        ax.plot(pv.index, pv[y], marker="o", lw=2, color=c if y != pv.columns[0] else PALETTE["slate"], label=str(y))
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set(title="Average cups sold per month, by year (seasonality + growth)", ylabel="avg cups per day")
    ax.legend(frameon=False, ncol=3)
    return fig


def fig_correlation(df):
    cols = ["cups_sold", "revenue_php", "rainfall_mm", "avg_temp_c", "is_weekend", "is_holiday",
            "dinagyang_period", "school_in_session", "promo_running", "nearby_event"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right"); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else PALETTE["ink"])
    ax.grid(False); plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix (note: cups_sold vs revenue_php = leakage)")
    return fig


# ========================================================= EVALUATION FIGURES
def fig_model_comparison(table: pd.DataFrame):
    """`table` has columns label, cv_MAE, test_MAE."""
    t = table.sort_values("cv_MAE", ascending=False)
    y = np.arange(len(t)); h = 0.38
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(y + h / 2, t["cv_MAE"], h, color=PALETTE["pine"], label="Cross-validation MAE (selection)")
    ax.barh(y - h / 2, t["test_MAE"], h, color=PALETTE["amber"], label="Held-out test MAE (reporting)")
    ax.set_yticks(y); ax.set_yticklabels(t["label"])
    ax.set(title="Model comparison (lower is better)", xlabel="Mean Absolute Error (cups)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    return fig


def fig_trend_extrapolation(test_df, preds: dict, labels: dict):
    """Monthly mean of actual vs predicted on the test year. Shows WHY raw trees fail."""
    d = pd.DataFrame({"month": test_df["date"].dt.month.to_numpy(), "actual": test_df["cups_sold"].to_numpy()})
    for k, p in preds.items():
        d[k] = np.asarray(p)
    m = d.groupby("month").mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m.index, m["actual"], color=PALETTE["ink"], lw=3, label="Actual")
    colors = [PALETTE["rose"], PALETTE["amber"], PALETTE["sky"], PALETTE["pine"]]
    for (k, _), c in zip(preds.items(), colors):
        ax.plot(m.index, m[k], lw=1.8, ls="--", color=c, label=labels[k])
    ax.set_xticks(range(1, 13))
    ax.set(title="2025 test year: monthly average, actual vs predicted", xlabel="month", ylabel="avg cups per day")
    ax.legend(frameon=False, ncol=2)
    return fig


def fig_pred_vs_actual(y_true, y_pred, title="Predicted vs actual cups (held-out test set)"):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(y_true, y_pred, s=9, alpha=0.5, color=PALETTE["pine"])
    lim = [min(np.min(y_true), np.min(y_pred)) - 10, max(np.max(y_true), np.max(y_pred)) + 10]
    ax.plot(lim, lim, color=PALETTE["rose"], lw=1.5, label="perfect prediction")
    ax.set(title=title, xlabel="actual cups sold", ylabel="predicted cups sold", xlim=lim, ylim=lim)
    ax.legend(frameon=False)
    return fig


def fig_test_timeseries(test_df, y_pred):
    d = test_df[["date", "branch", "cups_sold"]].copy(); d["pred"] = np.asarray(y_pred)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for ax, (b, g) in zip(axes.ravel(), d.groupby("branch")):
        ax.plot(g["date"], g["cups_sold"], color=PALETTE["slate"], lw=0.9, label="actual")
        ax.plot(g["date"], g["pred"], color=BRANCH_COLORS[b], lw=1.2, label="predicted")
        ax.set_title(b, fontsize=10)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("2025 test period: daily actual vs predicted", fontweight="bold")
    fig.autofmt_xdate()
    return fig


def fig_residuals(test_df, y_pred):
    err = np.asarray(y_pred) - test_df["cups_sold"].to_numpy()
    pct = 100 * err / test_df["cups_sold"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(pct, bins=40, color=PALETTE["sky"]); ax[0].axvline(0, color=PALETTE["rose"])
    ax[0].set(title="Percentage error distribution (test)", xlabel="(predicted - actual) / actual, %", ylabel="days")
    order = sorted(test_df["branch"].unique())
    ax[1].boxplot([err[test_df["branch"].to_numpy() == b] for b in order], tick_labels=order)
    ax[1].axhline(0, color=PALETTE["rose"]); ax[1].set(title="Error by branch (test)", ylabel="predicted - actual (cups)")
    return fig


def fig_importance(perm: pd.DataFrame, title="Permutation importance (held-out test set)"):
    """`perm` columns: feature, importance_mean, importance_std (increase in MAE, cups)."""
    p = perm.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(p["feature"], p["importance_mean"], xerr=p["importance_std"], color=PALETTE["pine"], ecolor=PALETTE["slate"])
    ax.set(title=title, xlabel="increase in MAE when the feature is shuffled (cups)")
    return fig


def fig_effects(effects: pd.DataFrame):
    """`effects` columns: label, pct_effect (multiplicative effect in %)."""
    e = effects.sort_values("pct_effect")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(e["label"], e["pct_effect"], color=[PALETTE["pine"] if v >= 0 else PALETTE["rose"] for v in e["pct_effect"]])
    for i, v in enumerate(e["pct_effect"]):
        ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set(title="Final model: effect of each factor on cups sold (holding the others fixed)", xlabel="% change in expected cups")
    ax.set_xlim(e["pct_effect"].min() - 8, e["pct_effect"].max() + 8)
    return fig
