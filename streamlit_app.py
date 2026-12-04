"""BrewCast - app entry point.

Run locally:                         streamlit run streamlit_app.py
Streamlit Community Cloud setting:   Main file path = streamlit_app.py

This file only sets up the page frame and the sidebar navigation; each page
lives in app_pages/. (Using st.navigation gives clean page names in the sidebar.)
"""
import streamlit as st

from brewcast import ui

st.set_page_config(page_title="BrewCast", page_icon="☕", layout="wide")
ui.inject_css()

navigation = st.navigation([
    st.Page("app_pages/forecast.py", title="Forecast", icon="☕", default=True),
    st.Page("app_pages/batch_forecast.py", title="Batch Forecast", icon="📄"),
    st.Page("app_pages/sales_dashboard.py", title="Sales Dashboard", icon="📊"),
    st.Page("app_pages/about_the_model.py", title="About the Model", icon="🧠"),
])
navigation.run()

# Developer information and application branding
with st.sidebar:
    st.divider()

    st.markdown("### ☕ BrewCast")
    st.caption("Better forecasts. Better brews.")

    st.markdown("**Developed by:**")
    st.caption("Jersey Gabriel E. Alpanghe")
    st.caption("BSIT 4-A")

    st.caption("BS Information Technology")
    st.caption("ISAT-U | CS 105")
    st.caption("Academic Year 2026–2027")
