"""Batch forecasting: upload a CSV of planned days, get a CSV of forecasts back."""
import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from brewcast import config as C
from brewcast import ui
from brewcast.inference import BATCH_OPTIONAL, BATCH_REQUIRED, InputValidationError, forecast, validate_batch

logger = logging.getLogger("brewcast")
artifacts = ui.load_model_or_stop()

st.title("Batch forecast")
st.write("Forecast many days and branches at once, for example next week's plan for all four branches.")
ui.disclaimer()

template = pd.DataFrame({
    "date": ["2026-12-12", "2026-12-12", "2026-12-13"],
    "branch": ["Jaro", "Mandurriao", "Molo"],
    "rainfall_mm": [2.0, 2.0, 12.5], "avg_temp_c": [27.0, 27.0, 26.5],
    "promo_running": [0, 1, 0], "nearby_event": [0, 0, 1],
})
with st.expander("What should my file look like?", expanded=True):
    st.markdown(f"""
- **Required columns:** `{'`, `'.join(BATCH_REQUIRED)}`
- **Optional columns:** `{'`, `'.join(BATCH_OPTIONAL)}` — left out or blank, they are detected from the date.
- `date` as YYYY-MM-DD between {C.FORECAST_MIN_DATE} and {C.FORECAST_MAX_DATE}; `branch` is one of {', '.join(C.BRANCHES)};
  `rainfall_mm` {C.INPUT_LIMITS['rainfall_mm'][0]:g}–{C.INPUT_LIMITS['rainfall_mm'][1]:g}; `avg_temp_c` {C.INPUT_LIMITS['avg_temp_c'][0]:g}–{C.INPUT_LIMITS['avg_temp_c'][1]:g};
  yes/no columns accept 1/0, yes/no or true/false. Up to {C.MAX_BATCH_ROWS:,} rows.
""")
    st.dataframe(template, hide_index=True, width="stretch")
    st.download_button("Download this template", template.to_csv(index=False), "brewcast_batch_template.csv", "text/csv")

upload = st.file_uploader("Upload your CSV file", type=["csv"])
if upload is None:
    st.stop()

try:
    raw = pd.read_csv(upload)
except Exception:
    logger.exception("CSV could not be read")
    st.error("That file could not be read as a CSV. Please check that it is a plain comma-separated file.")
    st.stop()

try:
    clean = validate_batch(raw)
    table, _ = forecast(artifacts, clean)
except InputValidationError as exc:
    st.error("Your file needs a few fixes before we can forecast it:\n\n" + "\n".join(f"- {p}" for p in exc.problems))
    st.stop()
except Exception:
    logger.exception("Batch forecast failed")
    st.error("Something went wrong while forecasting this file. Please check it against the template and try again.")
    st.stop()

st.success(f"Forecasted {len(table):,} rows.")
shown = table.assign(date=table["date"].dt.strftime("%Y-%m-%d")).rename(columns={
    "predicted_cups": "Expected cups", "low_80": "Low (80%)", "high_80": "High (80%)",
    "estimated_revenue_php": "Est. revenue (₱)", "date": "Date", "branch": "Branch"})
st.dataframe(shown, hide_index=True, width="stretch")
st.download_button("Download forecasts (CSV)", shown.to_csv(index=False), "brewcast_forecasts.csv", "text/csv", type="primary")

if table["date"].nunique() > 1:
    fig = px.line(table.sort_values("date"), x="date", y="predicted_cups", color="branch", markers=True,
                  color_discrete_map=ui.BRANCH_COLORS, labels={"predicted_cups": "Expected cups", "date": "", "branch": "Branch"})
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)", yaxis_gridcolor="#E4E8E5")
    st.plotly_chart(fig, width="stretch")
