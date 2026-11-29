"""Small helpers shared by every page of the Streamlit app."""
from __future__ import annotations

import logging

import streamlit as st

from .inference import Artifacts, ModelNotFoundError, load_artifacts

logger = logging.getLogger("brewcast")

# BrewCast cafe-inspired chart colors
PINE = "#795548"   # Mocha
AMBER = "#C49A6C"  # Caramel
ROSE = "#A65D57"   # Terracotta
SLATE = "#74675D"  # Warm gray
SKY = "#526B50"    # Sage green

BRANCH_COLORS = {
    "City Proper": "#795548",
    "Jaro": "#C49A6C",
    "Mandurriao": "#526B50",
    "Molo": "#A65D57",
}

DISCLAIMER = (
    "**Educational use only.** BrewCast is a class project trained on a *synthetic* dataset. "
    "Its predictions are not for real business, financial, academic, agricultural, disaster or medical decisions."
)

_CSS = """
<style>

/* Main page layout */
.block-container {
    padding-top: 2.2rem;
    max-width: 1150px;
}

/* Forecast and dashboard metric cards */
[data-testid="stMetric"] {
    background: #FFFCF7;
    border: 1px solid #D8C8B8;
    border-radius: 12px;
    padding: 14px 16px;
}

/* Metric numbers */
[data-testid="stMetricValue"] {
    font-size: 1.7rem;
    color: #3B241C;
}

/* Educational information notification */
[data-testid="stAlert"] [data-testid="stAlertContentInfo"],
[data-testid="stAlert"] [data-baseweb="notification"][kind="info"] {
    background-color: #E9DFD2;
    color: #3B241C;
}

/* Information notification text */
[data-testid="stAlert"] [data-testid="stAlertContentInfo"] p,
[data-testid="stAlert"] [kind="info"] p {
    color: #3B241C;
}

</style>
"""


def inject_css() -> None:
    """Small visual tweaks (called once from streamlit_app.py)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(
        """
        <div style="
            background-color: #E9DFD2;
            border-left: 4px solid #795548;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 20px;
            color: #3B241C;
            font-size: 14px;
            line-height: 1.6;
        ">
            <strong>ⓘ Educational use only.</strong>
            BrewCast is a class project trained on a
            <em>synthetic dataset.</em>
            Its predictions are not for real business,
            financial, academic, agricultural,
            disaster or medical decisions.
        </div>
        """,
        unsafe_allow_html=True
    )


@st.cache_resource(show_spinner="Loading the forecasting model…")
def _cached_artifacts() -> Artifacts:
    return load_artifacts()


def load_model_or_stop() -> Artifacts:
    """Load the model; on failure show a friendly message instead of a stack trace."""
    try:
        return _cached_artifacts()
    except ModelNotFoundError as exc:
        st.error(str(exc))
    except Exception:  # corrupted file, version mismatch, ...
        logger.exception("Could not load the model")
        st.error("The forecasting model could not be loaded. Re-run `python scripts/train.py` "
                 "with the same package versions as `requirements.txt`, then restart the app.")
    st.stop()
