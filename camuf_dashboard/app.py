
from pathlib import Path

import streamlit as st

from utils.config import (
    CAMUF_TEST_CACHE_DIR,
    IMAGE_DIR,
    PROJECT_ROOT,
    UNCERTAINTY_CACHE_DIR,
)
from utils.theme import apply_style, sidebar_data_status, sidebar_project_card


# ============================================================
# CAMUF DASHBOARD — MAIN NAVIGATION
# ============================================================

st.set_page_config(
    page_title="CAMUF Research Dashboard",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "camuf_icon.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)

apply_style()


DASHBOARD_DIR = Path(__file__).resolve().parent
PAGES_DIR = DASHBOARD_DIR / "pages"


# ============================================================
# PAGE DEFINITIONS
# ============================================================

home_page = st.Page(
    str(DASHBOARD_DIR / "home.py"),
    title="Home",
    icon=":material/home:",
    default=True,
)

results_page = st.Page(
    str(PAGES_DIR / "05_Results_Overview.py"),
    title="Results Overview",
    icon=":material/monitoring:",
)

dataset_page = st.Page(
    str(PAGES_DIR / "01_Dataset_Explorer.py"),
    title="Dataset Explorer",
    icon=":material/neurology:",
)

uncertainty_page = st.Page(
    str(PAGES_DIR / "02_Uncertainty_Comparison.py"),
    title="Uncertainty Comparison",
    icon=":material/layers:",
)

resolution_page = st.Page(
    str(PAGES_DIR / "03_Resolution_Comparison.py"),
    title="Resolution Comparison",
    icon=":material/compare:",
)

external_page = st.Page(
    str(PAGES_DIR / "04_External_Validation.py"),
    title="BraTS-Africa Validation",
    icon=":material/public:",
)


# ============================================================
# SIDEBAR
# ============================================================

st.logo(
    str(DASHBOARD_DIR / "assets" / "camuf_logo_light.svg"),
    size="large",
    icon_image=str(DASHBOARD_DIR / "assets" / "camuf_icon.svg"),
)


navigation = st.navigation(
    {
        "Overview": [
            home_page,
            results_page,
        ],
        "Case explorer": [
            dataset_page,
            uncertainty_page,
            resolution_page,
            external_page,
        ],
    },
    position="sidebar",
    expanded=True,
)

with st.sidebar:
    sidebar_project_card()
    with st.expander("Local data status", expanded=False):
        sidebar_data_status(
            [
                ("MRI slices", IMAGE_DIR),
                ("Uncertainty caches", UNCERTAINTY_CACHE_DIR),
                ("CAMUF test cache", CAMUF_TEST_CACHE_DIR),
                ("240 × 240 caches", PROJECT_ROOT / "resolution_240_experiment"),
                (
                    "BraTS-Africa caches",
                    PROJECT_ROOT / "external_validation/brats_africa/results/camuf_frozen/probabilities",
                ),
            ]
        )
        st.caption(
            "The case explorer pages need these git-ignored files. "
            "Results Overview works without them."
        )


# ============================================================
# RUN SELECTED PAGE
# ============================================================

navigation.run()
