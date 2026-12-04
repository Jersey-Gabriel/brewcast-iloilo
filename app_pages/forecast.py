"""Forecast page: predict one branch for one day (opened by streamlit_app.py)."""
import datetime as dt
import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from brewcast import config as C
from brewcast import ui
from brewcast.features import calendar_flags
from brewcast.inference import InputValidationError, build_single_input, single_forecast

logger = logging.getLogger("brewcast")
artifacts = ui.load_model_or_stop()
meta = artifacts.metadata
climatology = {int(k): v for k, v in meta["climatology"].items()}
MIN_DATE, MAX_DATE = pd.Timestamp(C.FORECAST_MIN_DATE).date(), pd.Timestamp(C.FORECAST_MAX_DATE).date()


def apply_date_defaults() -> None:
    """When the date changes, re-detect calendar flags and suggest typical weather for that month."""
    day = pd.Timestamp(st.session_state["f_date"])
    flags, clim = calendar_flags(day), climatology[day.month]
    st.session_state.update(
        f_holiday=bool(flags["is_holiday"]), f_dinagyang=bool(flags["dinagyang_period"]),
        f_school=bool(flags["school_in_session"]),
        f_rain=float(clim["rainfall_mm"]), f_temp=float(clim["avg_temp_c"]),
    )


if "f_date" not in st.session_state:        # first visit: default to tomorrow
    st.session_state["f_date"] = min(max(dt.date.today() + dt.timedelta(days=1), MIN_DATE), MAX_DATE)
    apply_date_defaults()

st.title("BrewCast")
st.write("Plan tomorrow's coffee demand. Choose a branch and a date, tell us what to expect "
         "(weather, promotions, events), and BrewCast estimates how many cups you will sell.")
ui.disclaimer()

left, right = st.columns([5, 6], gap="large")

# ------------------------------------------------------------------ input form
with left:
    st.subheader("The day you are planning")
    branch = st.selectbox("Branch", C.BRANCHES, key="f_branch")
    date = st.date_input("Date", key="f_date", min_value=MIN_DATE, max_value=MAX_DATE,
                         on_change=apply_date_defaults,
                         help=f"Dates from {MIN_DATE:%b %Y} to {MAX_DATE:%b %Y} are supported.")
    flags = calendar_flags(date)
    st.markdown("**Calendar** — detected from the date. Change a box if your situation is different.")
    holiday_label = "Public holiday" + (f" ({flags['holiday_name']})" if flags["holiday_name"] else "")
    is_holiday = st.checkbox(holiday_label, key="f_holiday")
    dinagyang = st.checkbox("Dinagyang festival period (Jan 15–28)", key="f_dinagyang")
    school = st.checkbox("Schools are in session", key="f_school")

    st.markdown("**Weather** — pre-filled with the typical value for this month. Replace it with your forecast.")
    w1, w2 = st.columns(2)
    rain = w1.number_input("Rainfall (mm)", min_value=C.INPUT_LIMITS["rainfall_mm"][0],
                           max_value=C.INPUT_LIMITS["rainfall_mm"][1], step=0.5, key="f_rain",
                           help="Expected total rainfall for the day. 0 = dry, above 20 mm = heavy rain.")
    temp = w2.number_input("Average temperature (°C)", min_value=C.INPUT_LIMITS["avg_temp_c"][0],
                           max_value=C.INPUT_LIMITS["avg_temp_c"][1], step=0.5, key="f_temp",
                           help="Expected average temperature for the day.")

    st.markdown("**Business activity**")
    promo = st.checkbox("A promotion is running", key="f_promo")
    event = st.checkbox("An event is happening near the branch", key="f_event")

# ---------------------------------------------------------------------- result
with right:
    try:
        raw = build_single_input(branch, date, rain, temp, int(promo), int(event),
                                 is_holiday=is_holiday, dinagyang_period=dinagyang, school_in_session=school)
        result = single_forecast(artifacts, raw)
    except InputValidationError as exc:
        st.error("Please fix the following before we can forecast:\n\n" + "\n".join(f"- {p}" for p in exc.problems))
        st.stop()
    except Exception:  # never show a raw stack trace to users
        logger.exception("Forecast failed")
        st.error("Something went wrong while creating the forecast. Please check your entries and try again.")
        st.stop()

    r, pct = result["row"], result["pct_vs_typical"]
    st.subheader(f"{branch} — {pd.Timestamp(date):%A, %d %B %Y}")
    m1, m2 = st.columns(2)
    m1.metric("Expected cups", f"{r['predicted_cups']:,}")
    m2.metric("Likely range", f"{r['low_80']:,} – {r['high_80']:,}",
              help="About 4 out of 5 days like this one should land inside this range (80% interval).")
    st.caption(f"Estimated revenue: about ₱{r['estimated_revenue_php']:,} "
               f"(cups × ₱{C.AVG_PRICE_PER_CUP_PHP:.0f}, the historical average revenue per cup).")

    compare = ("about the same as" if abs(pct) < 3 else f"{abs(pct):.0f}% {'above' if pct > 0 else 'below'}")
    st.markdown(
        f"**In plain words:** on {pd.Timestamp(date):%A, %B %d}, **{branch}** should sell about "
        f"**{r['predicted_cups']:,} cups**. Four out of five similar days land between "
        f"{r['low_80']:,} and {r['high_80']:,}. That is {compare} a regular weekday at this branch "
        f"(about {result['typical_day']:.0f} cups) with no events, promotions or holidays.")
    for note in result["notes"]:
        st.warning(note, icon="⚠️")

    st.markdown("##### What is driving this forecast")
    factors = result["factors"]
    if factors.empty:
        st.write("Nothing special is active, so this is a regular day for this branch.")
    else:
        f = factors.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=f["cups_effect"], y=f["factor"], orientation="h",
            marker_color=[ui.PINE if v > 0 else ui.ROSE for v in f["cups_effect"]],
            text=[f"{v:+.0f} cups" for v in f["cups_effect"]], textposition="outside", cliponaxis=False,
            hovertext=f["note"], hoverinfo="text+x"))
        fig.update_layout(height=60 + 46 * len(f), margin=dict(l=0, r=40, t=10, b=30), plot_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(title="cups added or removed vs a regular day", zeroline=True, zerolinecolor="#888",
                                     gridcolor="#E4E8E5"), yaxis=dict(automargin=True))
                # Add space for positive and negative bar labels
        min_effect = min(0, f["cups_effect"].min())
        max_effect = max(0, f["cups_effect"].max())
        padding = max(25, (max_effect - min_effect) * 0.45)

        fig.update_xaxes(
            range=[min_effect - padding, max_effect + padding]
        )

        # Improve chart text readability
        fig.update_traces(
            textfont=dict(size=12, color="#5D4037"),
            cliponaxis=True
        )

        fig.update_layout(
            font=dict(color="#5D4037")
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Each bar shows what that factor does on its own. Factors multiply each other, "
                   "so the bars may not add up exactly to the total.")

    st.markdown("##### Planning suggestions")
    if pct >= 25:
        st.markdown(f"- **Busy day.** Schedule extra counter and barista coverage and prepare for the top of the range (~{r['high_80']:,} cups).")
    elif pct <= -10:
        st.markdown("- **Slower day.** Lighter staffing and smaller prep batches can cut waste.")
    else:
        st.markdown("- **Near-normal day.** Usual staffing and prep should be enough.")
    st.markdown(f"- **Supplies.** Prepare for about {r['predicted_cups']:,} cups and keep a buffer up to {r['high_80']:,} "
                "for cups, milk, beans and syrups.")
    if promo and event:
        st.markdown("- A promotion and a nearby event overlap, so consider confirming stock levels the day before.")

with st.expander("How is this forecast made?"):
    st.write(f"BrewCast uses a **{meta['model']['label']}** trained on {meta['data']['rows']:,} daily sales records "
             f"from four Iloilo City branches ({meta['data']['date_min']} to {meta['data']['date_max']}). "
             "See the **About the Model** page for accuracy, data sources and limitations.")
