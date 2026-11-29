"""Interactive look at the historical data the model learned from."""
import pandas as pd
import plotly.express as px
import streamlit as st

from brewcast import config as C
from brewcast import ui
from brewcast.data import load_raw

st.title("Sales dashboard")
st.write("Explore the 2023–2025 daily sales the model was trained on.")
ui.disclaimer()


@st.cache_data
def load() -> pd.DataFrame:
    return load_raw()


df = load()
c1, c2 = st.columns([2, 1])
branches = c1.multiselect("Branches", C.BRANCHES, default=C.BRANCHES)
years = c2.multiselect("Years", sorted(df["date"].dt.year.unique()), default=sorted(df["date"].dt.year.unique()))
view = df[df["branch"].isin(branches) & df["date"].dt.year.isin(years)]
if view.empty:
    st.warning("Select at least one branch and one year to see the charts.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total cups sold", f"{view['cups_sold'].sum():,}")
k2.metric("Average per branch-day", f"{view['cups_sold'].mean():.0f}")
best = view.loc[view["cups_sold"].idxmax()]
k3.metric("Best day", f"{best['cups_sold']:,} cups", f"{best['branch']} · {best['date']:%d %b %Y}", delta_color="off")
yearly = df[df["branch"].isin(branches)].groupby(df["date"].dt.year)["cups_sold"].mean()
k4.metric("Avg growth per year", f"{100 * (yearly.iloc[-1] / yearly.iloc[0]) ** (1 / (len(yearly) - 1)) - 100:+.1f}%" if len(yearly) > 1 else "–")

layout = dict(height=340, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="rgba(0,0,0,0)", yaxis_gridcolor="#E4E8E5")
t1, t2, t3 = st.tabs(["Over time", "Weekly pattern", "What lifts sales"])

with t1:
    monthly = view.groupby([view["date"].dt.to_period("M").dt.to_timestamp(), "branch"])["cups_sold"].mean().reset_index()
    fig = px.line(monthly, x="date", y="cups_sold", color="branch", color_discrete_map=ui.BRANCH_COLORS,
                  title="Average cups per day, by month", labels={"cups_sold": "avg cups", "date": "", "branch": "Branch"})
    st.plotly_chart(fig.update_layout(**layout), width="stretch")
    st.caption("Sales dip in June–July (school break and rainy season), peak in January (Dinagyang) and grow each year.")

with t2:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wk = view.groupby(["day_of_week", "branch"])["cups_sold"].mean().reset_index()
    fig = px.bar(wk, x="day_of_week", y="cups_sold", color="branch", barmode="group", color_discrete_map=ui.BRANCH_COLORS,
                 category_orders={"day_of_week": order}, title="Average cups by day of week",
                 labels={"cups_sold": "avg cups", "day_of_week": "", "branch": "Branch"})
    st.plotly_chart(fig.update_layout(**layout), width="stretch")
    st.caption("Weekdays look alike; Saturday and Sunday are clearly busier.")

with t3:
    rows = []
    for col, label in [("dinagyang_period", "Dinagyang period"), ("school_in_session", "School in session"),
                       ("is_weekend", "Weekend"), ("promo_running", "Promotion"), ("is_holiday", "Holiday"),
                       ("nearby_event", "Nearby event")]:
        on, off = view.loc[view[col] == 1, "cups_sold"].mean(), view.loc[view[col] == 0, "cups_sold"].mean()
        rows.append({"Factor": label, "Difference in avg cups (%)": 100 * (on / off - 1)})
    eff = pd.DataFrame(rows).sort_values("Difference in avg cups (%)")
    fig = px.bar(eff, x="Difference in avg cups (%)", y="Factor", orientation="h", title="Raw difference when a factor is ON vs OFF")
    fig.update_traces(marker_color=ui.PINE)
    st.plotly_chart(fig.update_layout(**layout), width="stretch")
    st.caption("These are raw averages. Factors overlap (for example, the school break coincides with hot weather), "
               "so the model's own effects on the About page are more precise.")
