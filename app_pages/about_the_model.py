"""About the model: algorithm, data source, performance, drivers, limits, ethics."""
import pandas as pd
import plotly.express as px
import streamlit as st

from brewcast import config as C
from brewcast import ui

artifacts = ui.load_model_or_stop()
meta = artifacts.metadata
tm, itv = meta["test_metrics"], meta["interval"]

st.title("About the model")
ui.disclaimer()

st.markdown(f"""
**Algorithm:** {meta['model']['label']}  
**Task:** supervised regression — predict `cups_sold` per branch per day  
**Trained on:** {meta['data']['rows']:,} daily records, {meta['data']['date_min']} to {meta['data']['date_max']}
(four Iloilo City branches: {', '.join(meta['data']['branches'])})  
**Dataset:** {meta['data']['source']}
""")

st.markdown("#### Test performance")
st.caption(f"Measured on a held-out test set the model never saw: {meta['data']['test_period'][0]} to "
           f"{meta['data']['test_period'][1]}, using a model trained only on "
           f"{meta['data']['train_period'][0]} to {meta['data']['train_period'][1]}.")
a, b, c, d, e = st.columns(5)
a.metric("MAE", f"{tm['MAE']:.1f} cups", help="Average size of the miss, in cups.")
b.metric("RMSE", f"{tm['RMSE']:.1f} cups", help="Like MAE but penalises big misses more.")
c.metric("R²", f"{tm['R2']:.3f}", help="Share of day-to-day variation explained (1.0 = perfect).")
d.metric("MAPE", f"{tm['MAPE_%']:.1f}%", help="Average miss as a percent of actual sales.")
e.metric("Range hit rate", f"{itv['test_coverage']:.1%}", help="Share of test days that fell inside the likely range (target: 80% for the likely range).")

tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "What drives sales", "How it was built", "Limits & ethics"])

with tab1:
    st.write("Six models were tuned and compared with time-series cross-validation on 2023–2024. "
             "The final model was chosen on **validation** error alone; the 2025 test columns are shown for transparency.")
    comp = pd.DataFrame(meta["comparison"])[["label", "family", "cv_MAE", "cv_R2", "test_MAE", "test_RMSE", "test_R2"]]
    comp.columns = ["Model", "Type", "Validation MAE", "Validation R²", "Test MAE", "Test RMSE", "Test R²"]
    st.dataframe(comp.sort_values("Validation MAE").style.format({c: "{:.2f}" for c in comp.columns[2:]}),
                 hide_index=True, width="stretch")
    if (C.FIGURES_DIR / "eval_01_model_comparison.png").exists():
        st.image(str(C.FIGURES_DIR / "eval_01_model_comparison.png"))
    st.markdown("**Why did a linear model win?** Sales here grow every year and respond to events in proportion "
                "(a promotion adds ~16%, not a fixed number of cups). A log-scale linear model captures both. "
                "Tree models cannot predict values higher than those they saw in training, so they under-forecast a "
                "growing year; the hybrid models fix most of that but still do not beat the simpler model.")
    if (C.FIGURES_DIR / "eval_02_trend_extrapolation.png").exists():
        st.image(str(C.FIGURES_DIR / "eval_02_trend_extrapolation.png"))
    col1, col2 = st.columns(2)
    for col, name in [(col1, "eval_03_pred_vs_actual.png"), (col2, "eval_05_residuals.png")]:
        if (C.FIGURES_DIR / name).exists():
            col.image(str(C.FIGURES_DIR / name))

with tab2:
    if meta.get("effects"):
        eff = pd.DataFrame(meta["effects"])
        st.write("Effect of each factor on expected cups, **holding the others fixed**:")
        view = eff[["label", "pct_effect", "unit"]].rename(columns={"label": "Factor", "pct_effect": "Change in cups (%)", "unit": "Applies"})
        fig = px.bar(view.sort_values("Change in cups (%)"), x="Change in cups (%)", y="Factor", orientation="h",
                     color=(view.sort_values("Change in cups (%)")["Change in cups (%)"] > 0).map({True: "Increases", False: "Decreases"}),
                     color_discrete_map={"Increases": ui.PINE, "Decreases": ui.ROSE}, hover_data=["Applies"])
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, plot_bgcolor="rgba(0,0,0,0)", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("Branch effects are compared with City Proper. Rainfall and temperature are per mm and per °C; "
                   "the growth trend is per year.")
    perm = pd.DataFrame(meta["permutation_importance"])
    st.write("Permutation importance — how much the model's error grows when a factor is scrambled:")
    fig = px.bar(perm.sort_values("importance_mean"), x="importance_mean", y="label", orientation="h",
                 labels={"importance_mean": "increase in MAE (cups)", "label": ""})
    fig.update_traces(marker_color=ui.SLATE)
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with tab3:
    st.markdown(f"""
1. **Data:** daily sales from 4 branches; `revenue_php` is excluded because it is only known after the sales happen (data leakage).
2. **Features:** {', '.join(f'`{f}`' for f in meta['feature_columns'])}. `days_since_start` captures long-term growth.
3. **Validation:** expanding-window time-series cross-validation (5 folds × 60 days) — training data always comes *before* validation data.
4. **Tuning:** random search over the Random Forest and Gradient Boosting settings.
5. **Selection:** lowest cross-validated error → **{meta['model']['label']}**.
6. **Deployment model:** the chosen configuration is re-fitted on all 2023–2025 data so forecasts reflect the latest sales level.
7. **Likely range:** built from the size of the model's errors on validation data (80% interval).
""")
    st.caption(f"Library versions at training time: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()))

with tab4:
    st.markdown("""
**Limits**
- The data is **synthetic** (generated for a class). Findings are not real-world facts about Iloilo coffee shops.
- Only four branches, three years and a fixed holiday list are covered. Moveable holidays (such as Holy Week) are not in the data; switch the holiday box manually if needed.
- The model assumes sales growth continues at the historical pace. Forecasts far beyond 2026 become less reliable.
- Unusual shocks (typhoons, road works, a new competitor) are outside what the model has seen.
- Weather inputs are your own forecasts; wrong weather in means a less accurate forecast out.

**Fairness, privacy and misuse**
- The model uses **no personal data** — only branch-level daily totals, calendar and weather facts — in line with the Data Privacy Act of 2012 (RA 10173).
- Branch effects (for example, Molo's lower volume) describe demand, not branch quality. They should not be used to judge staff or rank employees.
- Do not use forecasts as sales quotas or as the sole basis for cutting hours. Use them as one input alongside a manager's judgement.
""")
